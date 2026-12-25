"""Index vectoriel partagé par les chatbots RAG de l'Activité 5.

Le PDF de démonstration de MaintiDoc (data/attention.pdf) est découpé en passages,
encodé avec E5 multilingue (le même encodeur que le prototype) et stocké dans un
InMemoryVectorStore de LangChain.
"""

from functools import lru_cache
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter

RACINE_PROJET = Path(__file__).resolve().parents[2]
PDF_DEMO = RACINE_PROJET / "data" / "attention.pdf"
MODELE_E5 = "intfloat/multilingual-e5-small"


class EmbeddingsE5(Embeddings):
    """E5 attend les préfixes « passage: » et « query: »."""

    def __init__(self, nom_modele=MODELE_E5):
        from sentence_transformers import SentenceTransformer

        self.modele = SentenceTransformer(nom_modele, device="cpu")

    def embed_documents(self, textes):
        return self.modele.encode([f"passage: {t}" for t in textes], normalize_embeddings=True).tolist()

    def embed_query(self, texte):
        return self.modele.encode(f"query: {texte}", normalize_embeddings=True).tolist()


def lire_pdf(chemin):
    import pymupdf

    with pymupdf.open(chemin) as pdf:
        return [
            Document(page_content=page.get_text(), metadata={"source": Path(chemin).name, "page": numero})
            for numero, page in enumerate(pdf, start=1)
            if page.get_text().strip()
        ]


@lru_cache(maxsize=4)
def construire_index(chemin_pdf=str(PDF_DEMO)):
    decoupeur = RecursiveCharacterTextSplitter(chunk_size=900, chunk_overlap=150)
    passages = decoupeur.split_documents(lire_pdf(chemin_pdf))
    index = InMemoryVectorStore(EmbeddingsE5())
    index.add_documents(passages)
    return index


def rechercher(question, k=4, chemin_pdf=str(PDF_DEMO)):
    """Retourne les passages les plus proches, formatés avec leur source et leur page."""
    documents = construire_index(chemin_pdf).similarity_search(question, k=k)
    return "\n\n".join(
        f"[{d.metadata['source']}, page {d.metadata['page']}]\n{d.page_content.strip()}" for d in documents
    )
