"""Index PGVector d'un PDF importé : texte, tableaux et légendes (E5), images (CLIP)."""

import json
import os
import re
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import psycopg

from src.documents.extraction import LecteurPDFMultimodal

RACINE = Path(__file__).resolve().parents[2]
CACHE_PROJET = RACINE / ".cache" / "huggingface" / "hub"
DOSSIER_FIGURES = RACINE / "data" / "processed" / "figures"
MODELE_E5 = "intfloat/multilingual-e5-small"
MODELE_CLIP = "sentence-transformers/clip-ViT-B-32"
REFERENCE = re.compile(r"\b(tableau|table|figure|fig\.?|schéma|image)\s*(?:n[°o]\s*)?(\d+)", re.I)


@lru_cache(maxsize=2)
def charger_modele(nom_modele):
    from sentence_transformers import SentenceTransformer

    # Une copie déjà présente dans le projet évite un nouveau téléchargement.
    if any((CACHE_PROJET / f"models--{nom_modele.replace('/', '--')}" / "snapshots").glob("*/modules.json")):
        return SentenceTransformer(nom_modele, device="cpu", cache_folder=str(CACHE_PROJET), local_files_only=True)
    return SentenceTransformer(nom_modele, device="cpu")


def connecter_postgresql(mot_de_passe):
    return psycopg.connect(
        host="127.0.0.1",
        port=int(os.getenv("MAINTIDOC_DB_PORT", "5433")),
        dbname="maintidoc",
        user="maintidoc",
        password=mot_de_passe,
        connect_timeout=5,
    )


def prefixe_document(nom, contenu):
    """Préfixe unique des identifiants d'un PDF importé."""
    return f"upload:{sha256(nom.encode('utf-8') + bytes(1) + contenu).hexdigest()}:"


def _sql(vecteur):
    return json.dumps(vecteur.tolist(), allow_nan=False)


def _creer_tables(connexion):
    connexion.execute("""
        CREATE TABLE IF NOT EXISTS passages (
            id TEXT PRIMARY KEY, document TEXT NOT NULL, page INTEGER NOT NULL, type TEXT NOT NULL,
            texte TEXT NOT NULL, modele TEXT NOT NULL, embedding vector(384) NOT NULL
        )
    """)
    connexion.execute("""
        CREATE TABLE IF NOT EXISTS figures (
            id TEXT PRIMARY KEY, document TEXT NOT NULL, page INTEGER NOT NULL, numero_figure INTEGER NOT NULL,
            chemin_image TEXT NOT NULL, modele TEXT NOT NULL, embedding vector(512) NOT NULL
        )
    """)


def _adapter_tableau(texte, modele):
    """Coupe un tableau trop long pour E5 ; chaque partie garde la légende."""
    legende, *lignes = texte.split("\n")
    nb_tokens = len(modele.tokenizer("passage: " + texte, truncation=False, verbose=False)["input_ids"])
    if nb_tokens <= modele.max_seq_length or len(lignes) < 2:
        return [texte]
    milieu = len(lignes) // 2
    return [
        partie for moitie in (lignes[:milieu], lignes[milieu:])
        for partie in _adapter_tableau("\n".join([legende, *moitie]), modele)
    ]


def indexer_pdf(contenu, nom_document, prefixe, mot_de_passe):
    """Extrait puis indexe un PDF. Retourne le nombre d'éléments par type."""
    dossier = DOSSIER_FIGURES / prefixe.split(":")[1][:16]
    for ancienne in dossier.glob("page_*_image_*.png"):
        ancienne.unlink()
    noeuds = LecteurPDFMultimodal(dossier).load_data(contenu, nom_document)
    e5 = charger_modele(MODELE_E5)

    elements, images = [], []
    for noeud in noeuds:
        genre = noeud.metadata["type"]
        for texte in _adapter_tableau(noeud.text, e5) if genre == "tableau" else [noeud.text]:
            identifiant = f"{prefixe}{len(elements) + 1:04d}"
            elements.append((identifiant, nom_document, noeud.metadata["page"], genre, texte))
            if genre == "figure":
                chemin = Path(noeud.image_path).relative_to(RACINE).as_posix()
                images.append((identifiant, nom_document, noeud.metadata["page"], noeud.metadata["numero"] or 0, chemin))

    vecteurs = e5.encode(["passage: " + e[4] for e in elements], batch_size=8, normalize_embeddings=True)
    lignes_passages = [(*e, MODELE_E5, _sql(v)) for e, v in zip(elements, vecteurs, strict=True)]
    lignes_figures = []
    if images:
        from PIL import Image

        ouvertes = [Image.open(RACINE / i[4]).convert("RGB") for i in images]
        vecteurs = charger_modele(MODELE_CLIP).encode(ouvertes, batch_size=4, normalize_embeddings=True)
        lignes_figures = [(*i, MODELE_CLIP, _sql(v)) for i, v in zip(images, vecteurs, strict=True)]

    with connecter_postgresql(mot_de_passe) as connexion:  # une seule transaction : tout ou rien
        _creer_tables(connexion)
        with connexion.cursor() as curseur:
            # Une nouvelle indexation remplace entièrement la précédente.
            curseur.execute("DELETE FROM passages WHERE starts_with(id, %s)", (prefixe,))
            curseur.execute("DELETE FROM figures WHERE starts_with(id, %s)", (prefixe,))
            curseur.executemany("INSERT INTO passages VALUES (%s, %s, %s, %s, %s, %s, %s::vector)", lignes_passages)
            if lignes_figures:
                curseur.executemany("INSERT INTO figures VALUES (%s, %s, %s, %s, %s, %s, %s::vector)", lignes_figures)

    return {genre: sum(e[3] == genre for e in elements) for genre in ("texte", "tableau", "figure")}


def reference_citee(question):
    """(type, motif SQL) si la question cite « Tableau 2 » ou « Figure 1 », sinon (None, None)."""
    trouve = REFERENCE.search(question)
    if not trouve:
        return None, None
    if trouve[1].lower().startswith("tab"):
        return "tableau", rf"^(table|tableau|tab\.?)\s*{trouve[2]}\M"
    return "figure", rf"^(figure|fig\.?|schéma)\s*{trouve[2]}[a-z]?\M"


def _nom_de_ligne(ligne):
    """Première cellule d'une ligne « - Colonne : valeur ; … », sans les références [32]."""
    premiere = ligne.removeprefix("- ").split(" ; ")[0]
    return " ".join(re.sub(r"\[\d+\]", "", premiere.split(" : ", 1)[-1]).casefold().split())


def cibler_lignes(question, sources):
    """Si la question nomme une ligne de tableau, ne garde que cette ligne : un petit LLM confond les lignes voisines."""
    demande = " ".join(question.casefold().split())
    trouvees = []
    for source in sources:
        for ligne in source[3].split("\n")[1:]:
            nom = _nom_de_ligne(ligne) if ligne.startswith("- ") else ""
            if len(nom) > 2 and re.search(rf"(?<!\w){re.escape(nom)}(?!\w)", demande):
                trouvees.append((len(nom), source, ligne))
    if not trouvees:
        return sources
    precision = max(t[0] for t in trouvees)  # « Transformer (big) » l'emporte sur « big »
    return [(*s[:3], f"{s[3].splitlines()[0]}\n{ligne}") for taille, s, ligne in trouvees if taille == precision]


def chercher_figures(question, description, prefixe, mot_de_passe, limite=1):
    """Figures d'un PDF importé. Le numéro cité passe en premier ; sinon les rangs E5 (légende) et CLIP (image) sont combinés."""
    genre, motif = reference_citee(question)
    motif = motif if genre == "figure" else None
    vecteur_e5 = _sql(charger_modele(MODELE_E5).encode("query: " + question, normalize_embeddings=True))
    vecteur_clip = _sql(charger_modele(MODELE_CLIP).encode(description, normalize_embeddings=True))
    with connecter_postgresql(mot_de_passe) as connexion:
        return connexion.execute(
            """
            WITH candidates AS (
                SELECT f.id, f.document, f.page, f.chemin_image, p.texte,
                       COALESCE(p.texte ~* %s::text, FALSE) AS citee,
                       RANK() OVER (ORDER BY p.embedding <=> %s::vector) AS rang_legende,
                       RANK() OVER (ORDER BY f.embedding <=> %s::vector) AS rang_image
                FROM figures f JOIN passages p ON p.id = f.id
                WHERE starts_with(f.id, %s::text)
            )
            SELECT id, document, page, chemin_image, texte
            FROM candidates
            WHERE citee OR NOT EXISTS (SELECT 1 FROM candidates WHERE citee)
            ORDER BY 1.0 / (60 + rang_legende) + 1.0 / (60 + rang_image) DESC, id
            LIMIT %s
            """,
            (motif, vecteur_e5, vecteur_clip, prefixe, limite),
        ).fetchall()


def images_des_sources(identifiants, mot_de_passe):
    """Chemin de l'image pour chaque source qui est une figure."""
    with connecter_postgresql(mot_de_passe) as connexion:
        return dict(connexion.execute("SELECT id, chemin_image FROM figures WHERE id = ANY(%s)", (list(identifiants),)).fetchall())
