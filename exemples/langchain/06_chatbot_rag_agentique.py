"""A.6 — Chatbot basé sur un RAG agentique avec LangChain.

L'agent décide lui-même d'appeler l'outil de recherche documentaire (retriever exposé
comme tool), peut reformuler et relancer une recherche, puis répond en citant les pages.
La mémoire (InMemorySaver) permet les questions de suivi.

    python -m exemples.langchain.06_chatbot_rag_agentique            (chatbot interactif, « exit » pour quitter)
    python -m exemples.langchain.06_chatbot_rag_agentique "question"  (une seule question)
"""

import sys

from langchain.agents import create_agent
from langchain.messages import HumanMessage
from langchain.tools import tool
from langgraph.checkpoint.memory import InMemorySaver

from src.agents.llm import creer_llm, derniere_reponse
from src.agents.index_documents import rechercher


@tool
def recherche_documentaire(requete: str) -> str:
    """Recherche des passages dans l\'article Attention Is All You Need (Transformer). Retourne les passages et leur page."""
    print(f"  -> recherche_documentaire({requete!r})")
    return rechercher(requete)


PROMPT = """Tu es MaintiDoc, un assistant documentaire. Commence toujours par appeler l'outil
recherche_documentaire, puis réponds en français à partir des passages, en citant les pages (page N).
Si les passages ne suffisent pas, relance une recherche avec d'autres mots-clés.
Si l'information reste absente, dis que tu ne la trouves pas dans le document."""

agent = create_agent(
    model=creer_llm(),
    tools=[recherche_documentaire],
    system_prompt=PROMPT,
    checkpointer=InMemorySaver(),
)


def repondre(question, thread_id="chat"):
    resultat = agent.invoke({"messages": [HumanMessage(question)]}, config={"configurable": {"thread_id": thread_id}})
    return derniere_reponse(resultat)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        print(repondre(" ".join(sys.argv[1:])))
    else:
        while (question := input("\nVous : ").strip()) not in ("exit", "quit", ""):
            print("MaintiDoc :", repondre(question))
