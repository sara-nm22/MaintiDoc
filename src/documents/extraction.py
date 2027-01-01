"""Extraction du texte, des tableaux et des images de n'importe quel PDF, sous forme de nœuds LlamaIndex.

    .\\.venv\\Scripts\\python.exe -m src.documents.extraction .\\data\\attention.pdf

- texte    : pages découpées par SentenceSplitter, sans le contenu des tableaux ;
- tableaux : zone repérée par PyMuPDF, puis lignes et colonnes reconstruites avec la position des mots ;
- images   : images intégrées et schémas vectoriels légendés, enregistrés en PNG avec leur légende.

Limites : un tableau sans aucun trait et un PDF scanné sans texte ne sont pas reconnus.
"""

import re
import sys
from collections import Counter
from pathlib import Path

import pymupdf
from llama_index.core import Document
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.readers.base import BaseReader
from llama_index.core.schema import ImageNode, TextNode

LEGENDE = re.compile(r"^(Figure|Fig\.?|Schéma|Table|Tableau|Tab\.)\s*(\d+)\s*[a-z]?\s*[.:)\-–—]", re.I)
ECART_COLONNES = 5  # largeur minimale, en points, du vide entre deux colonnes
TAILLE_MIN = 50  # points : ignore les icônes, puces et filets
LIGNES_PAR_MORCEAU = 8  # un grand tableau est coupé, avec son en-tête répété


# ---------------------------------------------------------------- légendes
def lire_legendes(page):
    """Légendes de la page : genre (figure ou tableau), numéro, texte et zone."""
    legendes = []
    for bloc in page.get_text("dict")["blocks"]:
        courante = None
        for ligne in bloc.get("lines", []):
            texte = "".join(s["text"] for s in ligne["spans"]).strip()
            zone = pymupdf.Rect(ligne["bbox"])
            debut = LEGENDE.match(texte)
            if debut:
                genre = "tableau" if debut[1].lower().startswith("tab") else "figure"
                courante = {"genre": genre, "numero": int(debut[2]), "texte": texte, "zone": zone}
                legendes.append(courante)
            elif courante and texte and zone.y1 > courante["zone"].y1:
                courante["texte"] += " " + texte
                courante["zone"] |= zone
    return legendes


def associer_legende(zone, legendes, genre, distance_max=60):
    """Légende la plus proche, au-dessus ou au-dessous, qui recouvre la zone en largeur."""
    proches = []
    for legende in legendes:
        z = legende["zone"]
        ecart = max(z.y0 - zone.y1, zone.y0 - z.y1, 0)
        if legende["genre"] == genre and ecart <= distance_max and min(z.x1, zone.x1) > max(z.x0, zone.x0):
            proches.append((ecart, abs(z.x0 - zone.x0), legende))
    return min(proches, key=lambda p: p[:2])[2] if proches else None


# ---------------------------------------------------------------- tableaux
def _mots(page, zone):
    """Mots de la zone ; un exposant chiffré est noté avec ^ (10^18 et non 1018)."""
    exposants = [
        (pymupdf.Rect(s["bbox"]), s["text"].strip())
        for bloc in page.get_text("dict", clip=zone)["blocks"] for ligne in bloc.get("lines", []) for s in ligne["spans"]
        if s["flags"] & pymupdf.TEXT_FONT_SUPERSCRIPT and re.fullmatch(r"[-−+]?\d+", s["text"].strip())
    ]
    mots = []
    for x0, y0, x1, y1, texte, *_ in page.get_text("words", clip=zone):
        for cadre, exposant in exposants:
            morceaux = re.fullmatch(rf"(.*\w){re.escape(exposant)}(\W*)", texte)
            if morceaux and x0 < cadre.x0 and cadre.x1 <= x1 + 1 and y0 - 1 <= cadre.y0 <= y1:
                texte = f"{morceaux[1]}^{exposant}{morceaux[2]}"
                break
        mots.append((x0, y0, x1, y1, texte))
    return mots


def _lignes_de_mots(page, zone):
    """Mots regroupés par ligne selon leur recouvrement vertical."""
    lignes = []
    for mot in sorted(_mots(page, zone), key=lambda m: (-(m[3] - m[1]), m[1])):  # les grands mots fixent les lignes
        _, y0, _, y1, _ = mot
        recouvrements = [(min(y1, ligne["y1"]) - max(y0, ligne["y0"]), i) for i, ligne in enumerate(lignes)]
        meilleur, rang = max(recouvrements, default=(0, 0))
        if meilleur > 0.5 * (y1 - y0):
            lignes[rang]["mots"].append(mot)
        else:
            lignes.append({"y0": y0, "y1": y1, "mots": [mot]})
    return [sorted((m[0], m[2], m[4]) for m in ligne["mots"]) for ligne in sorted(lignes, key=lambda e: e["y0"])]


def _trouver_colonnes(lignes):
    """Colonnes séparées par des bandes verticales presque vides sur toute la hauteur du tableau."""
    debut, fin = int(min(m[0] for li in lignes for m in li)), int(max(m[1] for li in lignes for m in li)) + 1
    occupation = [0] * (fin - debut)
    for ligne in lignes:
        for x in {x for x0, x1, _ in ligne for x in range(int(x0), int(x1) + 1) if x < fin}:
            occupation[x - debut] += 1
    seuil = max(1, len(lignes) // 10)  # tolère les rares titres qui couvrent plusieurs colonnes
    colonnes, depart, vide = [], None, 0
    for i, n in enumerate([*occupation, *[0] * ECART_COLONNES]):
        if n > seuil:
            depart = i if depart is None else depart
            vide = 0
        elif depart is not None:
            vide += 1
            if vide >= ECART_COLONNES:
                colonnes.append((debut + depart, debut + i - vide + 1))
                depart, vide = None, 0
    return colonnes


def reconstruire_tableau(page, zone):
    """Retourne (en-têtes, lignes) à partir de la position des mots."""
    lignes = _lignes_de_mots(page, zone)
    if len(lignes) < 2:
        return [], []
    colonnes = _trouver_colonnes(lignes)
    if len(colonnes) < 2:
        return [], []

    def plus_proche(x0, x1):
        centre = (x0 + x1) / 2
        return min(range(len(colonnes)), key=lambda i: max(colonnes[i][0] - centre, centre - colonnes[i][1], 0))

    def placer(ligne, entete=False):
        valeurs = [[] for _ in colonnes]
        if entete:  # un titre de plusieurs mots peut couvrir plusieurs colonnes
            groupes = []
            for x0, x1, texte in ligne:
                if groupes and x0 - groupes[-1][1] < 4:
                    groupes[-1] = (groupes[-1][0], x1, f"{groupes[-1][2]} {texte}")
                else:
                    groupes.append((x0, x1, texte))
            for x0, x1, texte in groupes:
                couvertes = [i for i, (a, b) in enumerate(colonnes) if min(x1, b) - max(x0, a) > 2]
                for i in couvertes or [plus_proche(x0, x1)]:
                    valeurs[i].append(texte)
        else:
            for x0, x1, texte in ligne:
                valeurs[plus_proche(x0, x1)].append(texte)
        return [" ".join(v) if re.search(r"\w", "".join(v)) else "" for v in valeurs]

    # En-tête : lignes du haut, jusqu'à la première ligne qui contient une valeur chiffrée.
    debut = next(
        (i for i, li in enumerate(lignes) if i and any(re.match(r"[-−+]?\d", t) for x0, _, t in li if x0 > colonnes[0][1])), 1
    )
    # Suite d'un titre de colonne sur deux lignes : une seule cellule remplie, hors première colonne.
    while debut < len(lignes) - 1 and sum(map(bool, placer(lignes[debut]))) == 1 and not placer(lignes[debut])[0]:
        debut += 1
    entetes = [" ".join(filter(None, parties)) for parties in zip(*(placer(li, True) for li in lignes[:debut]), strict=True)]
    corps = [placer(li) for li in lignes[debut:]]
    return entetes, [valeurs for valeurs in corps if sum(map(bool, valeurs)) > 1]


def _tableau_net(tableau):
    """Cellules lues par PyMuPDF si chaque ligne du tableau est bien séparée par des traits."""
    lignes = [[(c or "").strip() for c in ligne] for ligne in tableau.extract()]
    cellules = [c for ligne in lignes for c in ligne if c]
    if len(lignes) < 2 or not cellules or sum("\n" in c for c in cellules) > 0.2 * len(cellules):
        return None
    lignes = [[" ".join(c.split()) for c in ligne] for ligne in lignes]
    return lignes[0], lignes[1:]


def extraire_tableaux(page, legendes):
    tableaux = []
    for trouve in page.find_tables(strategy="lines_strict").tables:
        zone = pymupdf.Rect(trouve.bbox)
        if zone.height < 20 or zone.width < TAILLE_MIN:
            continue
        entetes, lignes = _tableau_net(trouve) or reconstruire_tableau(page, zone + (-2, -1, 2, 1))
        if not lignes:
            continue
        legende = associer_legende(zone, legendes, "tableau")
        tableaux.append({
            "zone": zone,
            "numero": legende["numero"] if legende else None,
            "legende": legende["texte"] if legende else "",
            "entetes": entetes,
            "lignes": lignes,
        })
    return tableaux


def texte_tableau(tableau, lignes):
    """Une phrase par ligne : chaque valeur garde le nom de sa colonne, plus sûr pour un petit LLM."""
    sortie = [tableau["legende"] or "Tableau sans légende"]
    for ligne in lignes:
        paires = [f"{e} : {v}" if e else v for e, v in zip(tableau["entetes"], ligne, strict=False) if v]
        sortie.append("- " + " ; ".join(paires))
    return "\n".join(sortie)


# ---------------------------------------------------------------- images
def zones_images(page, legendes, tableaux, xrefs_repetes):
    surface_page = abs(page.rect)
    zones = []
    for info in page.get_image_info(xrefs=True):
        zone = pymupdf.Rect(info["bbox"]) & page.rect
        if info["xref"] in xrefs_repetes or min(zone.width, zone.height) < TAILLE_MIN or abs(zone) > 0.9 * surface_page:
            continue
        zones.append(zone)
    # Schémas vectoriels : gardés seulement avec une légende, pour écarter cadres et filets.
    for zone in page.cluster_drawings(x_tolerance=15, y_tolerance=15):
        zone = zone & page.rect
        if min(zone.width, zone.height) < TAILLE_MIN or abs(zone) > 0.9 * surface_page:
            continue
        if any(zone.intersects(z) for z in zones) or any(zone.intersects(t["zone"]) for t in tableaux):
            continue
        if associer_legende(zone, legendes, "figure"):
            zones.append(zone)
    return zones


# ---------------------------------------------------------------- lecteur LlamaIndex
class LecteurPDFMultimodal(BaseReader):
    """Lecteur LlamaIndex : retourne des TextNode (texte, tableau) et des ImageNode (figure)."""

    def __init__(self, dossier_images, taille=250, recouvrement=40):
        self.dossier_images = Path(dossier_images)
        self.decoupeur = SentenceSplitter(chunk_size=taille, chunk_overlap=recouvrement)

    def load_data(self, contenu, nom_document):
        """contenu : octets du PDF."""
        pages, noeuds = [], []
        with pymupdf.open(stream=contenu, filetype="pdf") as pdf:
            if pdf.needs_pass:
                raise ValueError("Choisis un PDF qui s’ouvre sans mot de passe.")
            presences = Counter(x for page in pdf for x in {i[0] for i in page.get_images()})
            repetes = {x for x, n in presences.items() if n > 2}  # logos et en-têtes

            for numero, page in enumerate(pdf, start=1):
                base = {"document": nom_document, "page": numero}
                legendes = lire_legendes(page)
                tableaux = extraire_tableaux(page, legendes)
                for rang, tableau in enumerate(tableaux, start=1):
                    for debut in range(0, len(tableau["lignes"]), LIGNES_PAR_MORCEAU):
                        noeuds.append(TextNode(
                            text=texte_tableau(tableau, tableau["lignes"][debut : debut + LIGNES_PAR_MORCEAU]),
                            metadata={**base, "type": "tableau", "numero": tableau["numero"], "rang": rang},
                        ))
                for rang, zone in enumerate(zones_images(page, legendes, tableaux, repetes), start=1):
                    legende = associer_legende(zone, legendes, "figure")
                    self.dossier_images.mkdir(parents=True, exist_ok=True)
                    chemin = self.dossier_images / f"page_{numero}_image_{rang}.png"
                    page.get_pixmap(clip=zone, dpi=150).save(chemin)
                    noeuds.append(ImageNode(
                        text=legende["texte"] if legende else f"Image sans légende, page {numero}",
                        image_path=str(chemin),
                        metadata={**base, "type": "figure", "numero": legende["numero"] if legende else None, "rang": rang},
                    ))

                blocs = [
                    b[4].strip() for b in page.get_text("blocks")
                    if b[6] == 0 and not any(abs(pymupdf.Rect(b[:4]) & t["zone"]) > 0.5 * abs(pymupdf.Rect(b[:4])) for t in tableaux)
                ]
                if texte := "\n".join(filter(None, blocs)):
                    pages.append(Document(text=texte, metadata={**base, "type": "texte"}))

        textes = self.decoupeur.get_nodes_from_documents(pages)
        self._ajouter_contexte(noeuds, pages)
        if not textes and not noeuds:
            raise ValueError("Aucun contenu extractible. Choisis un PDF avec du texte sélectionnable.")
        return textes + noeuds

    @staticmethod
    def _ajouter_contexte(noeuds, pages):
        """Ajoute à chaque figure numérotée une phrase du document qui la cite, pour faciliter sa recherche."""
        for noeud in noeuds:
            numero = noeud.metadata["numero"]
            # Pour une sous-figure (3a, 3b…), la phrase commune brouillerait la recherche.
            if noeud.metadata["type"] != "figure" or numero is None or re.match(r"\D+\d+\s?[a-z]\b", noeud.text):
                continue
            motif = re.compile(rf"[^.]*\b(?:figure|fig\.?)\s*{numero}\b(?!\s*[a-z]?\s*:)[^.]*\.", re.I)
            for page in pages:
                citation = next((c for c in motif.findall(page.text) if " ".join(c.split()) not in noeud.text), None)
                if citation:
                    noeud.text += "\nContexte : " + " ".join(citation.split())[:400]
                    break


if __name__ == "__main__":
    chemin = Path(sys.argv[1])
    sortie = Path(__file__).resolve().parents[2] / "data" / "processed" / "figures" / chemin.stem
    resultats = LecteurPDFMultimodal(sortie).load_data(chemin.read_bytes(), chemin.name)
    print(dict(Counter(n.metadata["type"] for n in resultats)))
    for n in resultats:
        if n.metadata["type"] != "texte":
            print(f"\n[{n.metadata['type']} {n.metadata['numero']}, page {n.metadata['page']}]\n{n.text}")
