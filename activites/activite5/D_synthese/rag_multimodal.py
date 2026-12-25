"""Agent RAG multimodal placé derrière l'outil MCP rag_multimodal.

- Les manuels (donnees/manuels/*.md) sont découpés par section « ## Page N — titre ».
- Les figures (donnees/figures.json) sont indexées par leur légende et leur description.
- La photo du client (donnees/photos/photos.json) est résolue par sa référence ; sa
  description textuelle joue le rôle de la sortie d'un modèle de vision.
- Un agent LangChain dispose de deux tools (passages, figures) et produit une réponse
  sourcée : [manuel, page N] ou [figure id, page N].
"""

import json
import re
import sys
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langchain.agents import create_agent
from langchain.messages import HumanMessage
from langchain.tools import tool
from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore

from commun import creer_llm
from rag_commun import EmbeddingsE5

DONNEES = Path(__file__).resolve().parent / "donnees"


@lru_cache(maxsize=1)
def embeddings():
    return EmbeddingsE5()


@lru_cache(maxsize=1)
def index_passages():
    documents = []
    for manuel in sorted((DONNEES / "manuels").glob("*.md")):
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


@tool
def rechercher_passages(requete: str) -> str:
    """Recherche des passages dans les manuels des appareils (voyants, procédures, pannes)."""
    docs = index_passages().similarity_search(requete, k=3)
    return "\n\n".join(f"[{d.metadata['manuel']}, page {d.metadata['page']}] {d.page_content}" for d in docs)


@tool
def rechercher_figures(requete: str) -> str:
    """Recherche des figures des manuels (pictogrammes, schémas) à partir d'une description visuelle."""
    docs = index_figures().similarity_search(requete, k=2)
    return "\n\n".join(f"[figure {d.metadata['id']}, {d.metadata['manuel']}, page {d.metadata['page']}] {d.page_content}" for d in docs)


PROMPT = """Tu es l'agent documentaire du service après-vente.
1. Appelle rechercher_passages avec les mots-clés de la question.
2. Si une photo ou un pictogramme est mentionné, appelle aussi rechercher_figures avec la description de la photo.
3. Réponds en français uniquement à partir des éléments trouvés.
4. Termine par une ligne « Sources : » listant chaque élément utilisé, au format [manuel, page N] ou [figure id, page N].
Si rien ne correspond, dis que l'information n'est pas dans les manuels."""


@lru_cache(maxsize=1)
def agent_rag():
    return create_agent(model=creer_llm(), tools=[rechercher_passages, rechercher_figures], system_prompt=PROMPT)


def repondre(question, image_ref=None):
    """Point d'entrée utilisé par le serveur MCP."""
    contexte_photo = decrire_photo(image_ref) if image_ref else None
    if image_ref and contexte_photo is None:
        contexte_photo = f"Photo {image_ref} introuvable."
    message = question if not contexte_photo else f"{question}\n\nDescription de la photo jointe : {contexte_photo}"
    resultat = agent_rag().invoke({"messages": [HumanMessage(message)]})
    return resultat["messages"][-1].content


if __name__ == "__main__":
    print(repondre("Mon imprimante PX-200 affiche un voyant clignotant. Que signifie le pictogramme sur la photo jointe ?", "img_px200_01"))
