"""Agent RAG multimodal placé derrière l'outil MCP rag_multimodal.

- Les manuels (data/sav/manuels/*.md) sont découpés par section « ## Page N — titre ».
- Les figures (data/sav/figures.json) sont indexées par leur légende et leur description.
- La photo du client (data/sav/photos/photos.json) est résolue par sa référence ; sa
  description textuelle joue le rôle de la sortie d'un modèle de vision.
- Un agent LangChain dispose de deux tools (passages, figures) et produit une réponse
  sourcée : [manuel, page N] ou [figure id, page N].
"""

import json
import re
from functools import lru_cache
from pathlib import Path

from langchain.agents import create_agent
from langchain.messages import HumanMessage, ToolMessage
from langchain.tools import tool
from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore

from src.agents import sources
from src.agents.llm import creer_llm
from src.agents.index_documents import EmbeddingsE5

DONNEES = Path(__file__).resolve().parents[2] / "data" / "sav"


@lru_cache(maxsize=1)
def embeddings():
    return EmbeddingsE5()


@lru_cache(maxsize=1)
def index_passages():
    documents = []
    for manuel in sorted((DONNEES / "sources").glob("*.md")):
        texte = manuel.read_text(encoding="utf-8")
        for page, titre, corps in re.findall(r"^## Page (\d+) — (.+?)\n(.*?)(?=^## |\Z)", texte, flags=re.M | re.S):
            documents.append(Document(
                page_content=f"{titre}\n{corps.strip()}",
                metadata={"manuel": manuel.name, "page": int(page), "titre": titre},
            ))
    index = InMemoryVectorStore(embeddings())
    index.add_documents(documents)
    return index


@lru_cache(maxsize=1)
def index_figures():
    figures = json.loads((DONNEES / "figures.json").read_text(encoding="utf-8"))
    index = InMemoryVectorStore(embeddings())
    index.add_documents([
        Document(page_content=f"{f['legende']}. {f['description']}", metadata={k: f[k] for k in ("id", "manuel", "page", "legende")})
        for f in figures
    ])
    return index


def decrire_photo(reference):
    photos = json.loads((DONNEES / "photos" / "photos.json").read_text(encoding="utf-8"))
    photo = photos.get(reference)
    return None if photo is None else f"Photo {reference} ({photo['appareil']}) : {photo['description']}"


def manuel_cite(texte):
    """Manuel de l'appareil nommé dans la demande ; None si aucun ou plusieurs."""
    compact = re.sub(r"[\s_-]+", "", texte.lower())
    cites = [m.name for m in sorted((DONNEES / "sources").glob("*.md")) if m.name.split("_")[0] in compact]
    return cites[0] if len(cites) == 1 else None


def texte_manuels(manuel=None):
    fichiers = [DONNEES / "sources" / manuel] if manuel else sorted((DONNEES / "sources").glob("*.md"))
    return "\n".join(f.read_text(encoding="utf-8") for f in fichiers)


def creer_outils(manuel=None):
    """Outils de recherche, limités à un manuel pour ne pas mélanger deux appareils."""
    filtre = (lambda d: d.metadata["manuel"] == manuel) if manuel else None

    @tool
    def rechercher_passages(requete: str) -> str:
        """Recherche des passages dans les manuels des appareils (voyants, procédures, pannes)."""
        docs = index_passages().similarity_search(requete, k=3, filter=filtre)
        return "\n\n".join(f"[{d.metadata['manuel']}, page {d.metadata['page']}] {d.page_content}" for d in docs)

    @tool
    def rechercher_figures(requete: str) -> str:
        """Recherche des figures des manuels (pictogrammes, schémas) à partir d'une description visuelle."""
        docs = index_figures().similarity_search(requete, k=2, filter=filtre)
        return "\n\n".join(f"[figure {d.metadata['id']}, {d.metadata['manuel']}, page {d.metadata['page']}] {d.page_content}" for d in docs)

    return [rechercher_passages, rechercher_figures]


PROMPT = """Tu es l'agent documentaire du service après-vente.
1. Appelle rechercher_passages avec les mots-clés de la question.
2. Si une photo ou un pictogramme est mentionné, appelle aussi rechercher_figures avec la description de la photo.
3. Réponds en français uniquement à partir des éléments trouvés, en trois phrases au maximum, sauf si le client demande une procédure.
4. Ne parle que du voyant, du pictogramme ou du problème demandé : ignore les autres cas du manuel.
5. N'ajoute aucune cause, conséquence ou recommandation qui n'est pas écrite. Garde les verbes du manuel : « prévoir » ne veut pas dire « remplacer ».
Les sources sont ajoutées automatiquement : ne les écris pas.
Si rien ne correspond, dis que l'information n'est pas dans les manuels."""


@lru_cache(maxsize=8)
def agent_rag(manuel=None):
    return create_agent(model=creer_llm(), tools=creer_outils(manuel), system_prompt=PROMPT)


def repondre(question, image_ref=None):
    """Point d'entrée utilisé par le serveur MCP."""
    contexte_photo = decrire_photo(image_ref) if image_ref else None
    if image_ref and contexte_photo is None:
        contexte_photo = f"Photo {image_ref} introuvable."
    message = question if not contexte_photo else f"{question}\n\nDescription de la photo jointe : {contexte_photo}"
    manuel = manuel_cite(message)
    resultat = agent_rag(manuel).invoke({"messages": [HumanMessage(message)]})
    trouves = [m.content for m in resultat["messages"] if isinstance(m, ToolMessage)]
    reponse = resultat["messages"][-1].content
    if inconnus := sources.absents(question, reponse, texte_manuels(manuel)):
        # Le modèle a pu plaquer une autre procédure sur cette pièce : sa réponse n'est pas montrée.
        return f"Les manuels ne mentionnent pas : {', '.join(inconnus)}. Je ne peux donc pas répondre de façon fiable. Reformulez la demande ou contactez le service après-vente."
    return sources.ajouter(reponse, message, trouves)


if __name__ == "__main__":
    print(repondre("Mon imprimante PX-200 affiche un voyant clignotant. Que signifie le pictogramme sur la photo jointe ?", "img_px200_01"))
