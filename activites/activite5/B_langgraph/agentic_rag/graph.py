"""B.2 — Chatbot Agentic RAG construit avec LangGraph.

Graphe :
    START -> agent --(tool_calls)----------> outils --[pertinent]--> agent --(réponse)--> END
               \\--(pas de recherche)--> forcer_recherche -> outils
                                          outils --[non pertinent]--> reformuler -> agent

- agent            : LLM avec l'outil de recherche ; décide quoi chercher et rédige la réponse.
- outils           : ToolNode qui exécute la recherche vectorielle.
- evaluer          : arête conditionnelle où le LLM juge la pertinence des passages trouvés.
- reformuler       : réécrit la question si les passages ne conviennent pas (1 fois maximum).
- forcer_recherche : garde-fou, aucune réponse n'est donnée sans recherche préalable.

La variable `graph` est exportée pour LangGraph Studio (voir langgraph.json).
"""

import sys
from pathlib import Path
from typing import Annotated, Literal, TypedDict
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from langchain.messages import AIMessage, AnyMessage, HumanMessage, RemoveMessage, SystemMessage, ToolMessage
from langchain.tools import tool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from pydantic import BaseModel, Field

from commun import creer_llm
from rag_commun import rechercher

MAX_REFORMULATIONS = 1


@tool
def recherche_documentaire(requete: str) -> str:
    """Recherche des passages dans l\'article Attention Is All You Need (Transformer). Retourne les passages et leur page."""
    return rechercher(requete)


class EtatRAG(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    reformulations: int


class Pertinence(BaseModel):
    pertinent: bool = Field(description="True si les passages permettent de répondre à la question")


PROMPT_AGENT = """Tu es MaintiDoc, un assistant documentaire. Commence toujours par appeler l'outil
recherche_documentaire, puis réponds en français à partir des passages, en citant les pages (page N).
Si l'information est absente des passages, dis que tu ne la trouves pas dans le document."""

llm = creer_llm()
llm_outils = llm.bind_tools([recherche_documentaire])


def derniere_question(etat):
    return next(m.content for m in reversed(etat["messages"]) if isinstance(m, HumanMessage))


def agent(etat: EtatRAG):
    return {"messages": [llm_outils.invoke([SystemMessage(PROMPT_AGENT)] + etat["messages"])]}


def a_deja_cherche(etat):
    """Vrai si un ToolMessage suit la dernière question de l'utilisateur."""
    for message in reversed(etat["messages"]):
        if isinstance(message, ToolMessage):
            return True
        if isinstance(message, HumanMessage):
            return False
    return False


def router_agent(etat: EtatRAG) -> Literal["outils", "forcer_recherche", "__end__"]:
    if etat["messages"][-1].tool_calls:
        return "outils"
    # Garde-fou : un petit modèle répond parfois sans chercher ; on impose une recherche.
    return END if a_deja_cherche(etat) else "forcer_recherche"


def forcer_recherche(etat: EtatRAG):
    appel = {"name": "recherche_documentaire", "args": {"requete": derniere_question(etat)}, "id": f"force-{uuid4().hex[:8]}"}
    return {"messages": [RemoveMessage(id=etat["messages"][-1].id), AIMessage(content="", tool_calls=[appel])]}


def evaluer(etat: EtatRAG) -> Literal["agent", "reformuler"]:
    if etat.get("reformulations", 0) >= MAX_REFORMULATIONS:
        return "agent"
    passages = etat["messages"][-1].content
    try:
        verdict = llm.with_structured_output(Pertinence).invoke(
            f"Question : {derniere_question(etat)}\n\nPassages :\n{passages[:3000]}\n\n"
            "Ces passages permettent-ils de répondre à la question ?"
        )
        return "agent" if verdict.pertinent else "reformuler"
    except Exception:
        return "agent"


def reformuler(etat: EtatRAG):
    question = derniere_question(etat)
    nouvelle = llm.invoke(
        "Réécris cette question en une requête de recherche plus précise, en anglais technique, "
        f"sans autre texte :\n{question}"
    ).content.strip()
    return {
        "messages": [HumanMessage(f"{question}\n(Recherche reformulée suggérée : {nouvelle})")],
        "reformulations": etat.get("reformulations", 0) + 1,
    }


constructeur = StateGraph(EtatRAG)
constructeur.add_node("agent", agent)
constructeur.add_node("outils", ToolNode([recherche_documentaire]))
constructeur.add_node("reformuler", reformuler)
constructeur.add_node("forcer_recherche", forcer_recherche)
constructeur.add_edge(START, "agent")
constructeur.add_conditional_edges("agent", router_agent, ["outils", "forcer_recherche", END])
constructeur.add_edge("forcer_recherche", "outils")
constructeur.add_conditional_edges("outils", evaluer, ["agent", "reformuler"])
constructeur.add_edge("reformuler", "agent")

# Studio fournit sa propre persistance : le graphe exporté n'a pas de checkpointer.
graph = constructeur.compile()


def compiler_avec_memoire():
    from langgraph.checkpoint.memory import InMemorySaver

    return constructeur.compile(checkpointer=InMemorySaver())


if __name__ == "__main__":
    print(graph.get_graph().draw_mermaid())
    question = " ".join(sys.argv[1:]) or "Combien de têtes d'attention utilise le Transformer de base ?"
    for etape in graph.stream({"messages": [HumanMessage(question)], "reformulations": 0}, stream_mode="updates"):
        for noeud, maj in etape.items():
            print(f"\n--- {noeud} ---")
            for m in (maj or {}).get("messages", []):
                print(m.content[:600] if m.content else m.tool_calls)
