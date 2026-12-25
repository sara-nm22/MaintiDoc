"""B.1 — Concepts de base de LangGraph.

1. État, nœud, arêtes START/END et compilation d'un graphe simple.
2. Routage conditionnel (add_conditional_edges).
3. Boucle : un nœud renvoie vers un nœud précédent jusqu'à une condition d'arrêt.
4. Agent ReAct construit à la main : nœud LLM + ToolNode + reducer add_messages.
5. Mémoire avec checkpointer (thread_id) et lecture de l'état.
6. Streaming des étapes.

Les exemples 1 à 3 n'utilisent pas de LLM. Usage : python 01_bases_langgraph.py [--sans-llm]
"""

import sys
from pathlib import Path
from typing import Annotated, Literal, Sequence, TypedDict

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langchain.messages import AIMessage, AnyMessage, HumanMessage
from langchain.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode


# 1) Graphe minimal ---------------------------------------------------------------
class EtatSimple(TypedDict):
    messages: Sequence[AnyMessage]
    compteur: int


def noeud_inverse(etat: EtatSimple) -> EtatSimple:
    texte = etat["messages"][-1].content
    reponse = AIMessage(f"Entrée : [{texte}] -> {texte.upper()[::-1]}")
    return {"messages": list(etat["messages"]) + [reponse], "compteur": etat.get("compteur", 0) + 1}


graphe_simple = StateGraph(EtatSimple)
graphe_simple.add_node("inverse", noeud_inverse)
graphe_simple.add_edge(START, "inverse")
graphe_simple.add_edge("inverse", END)
graphe_simple = graphe_simple.compile()


# 2) Routage conditionnel ---------------------------------------------------------
class EtatTicket(TypedDict, total=False):
    equipement: str
    severite: int
    decision: Literal["standard", "urgent"]
    resultat: str


def analyser_ticket(etat: EtatTicket) -> EtatTicket:
    return {"decision": "urgent" if etat["severite"] >= 4 else "standard"}


def traitement_standard(etat: EtatTicket) -> EtatTicket:
    return {"resultat": f"Ticket {etat['equipement']} placé dans la file standard"}


def traitement_urgent(etat: EtatTicket) -> EtatTicket:
    return {"resultat": f"Ticket {etat['equipement']} transmis au technicien d'astreinte"}


g = StateGraph(EtatTicket)
g.add_node("analyser", analyser_ticket)
g.add_node("standard", traitement_standard)
g.add_node("urgent", traitement_urgent)
g.add_edge(START, "analyser")
g.add_conditional_edges("analyser", lambda e: e["decision"], {"standard": "standard", "urgent": "urgent"})
g.add_edge("standard", END)
g.add_edge("urgent", END)
graphe_ticket = g.compile()


# 3) Boucle -----------------------------------------------------------------------
class EtatControle(TypedDict, total=False):
    equipement: str
    points_restants: int
    controles: int
    statut: Literal["en_cours", "conforme"]


def verifier(etat: EtatControle) -> EtatControle:
    statut = "en_cours" if etat["points_restants"] > 0 else "conforme"
    print(f"  vérification {etat['equipement']} : {etat['points_restants']} point(s) restant(s)")
    return {"statut": statut}


def controler_point(etat: EtatControle) -> EtatControle:
    return {"points_restants": etat["points_restants"] - 1, "controles": etat.get("controles", 0) + 1}


def valider(etat: EtatControle) -> EtatControle:
    print(f"  {etat['equipement']} validé après {etat.get('controles', 0)} contrôle(s)")
    return {}


g = StateGraph(EtatControle)
g.add_node("verifier", verifier)
g.add_node("controler", controler_point)
g.add_node("valider", valider)
g.add_edge(START, "verifier")
g.add_conditional_edges("verifier", lambda e: "controler" if e["statut"] == "en_cours" else "valider")
g.add_edge("controler", "verifier")
g.add_edge("valider", END)
graphe_boucle = g.compile()


# 4) Agent ReAct manuel -------------------------------------------------------------
@tool
def additionner(a: float, b: float) -> float:
    """Additionne a et b."""
    return a + b


@tool
def multiplier(a: float, b: float) -> float:
    """Multiplie a par b."""
    return a * b


OUTILS = [additionner, multiplier]


class EtatAgent(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]


def construire_agent(checkpointer=None):
    from commun import creer_llm

    llm_outils = creer_llm().bind_tools(OUTILS)

    def assistant(etat: EtatAgent):
        return {"messages": [llm_outils.invoke(etat["messages"])]}

    def continuer(etat: EtatAgent):
        return "outils" if etat["messages"][-1].tool_calls else END

    g = StateGraph(EtatAgent)
    g.add_node("assistant", assistant)
    g.add_node("outils", ToolNode(OUTILS))
    g.add_edge(START, "assistant")
    g.add_conditional_edges("assistant", continuer, ["outils", END])
    g.add_edge("outils", "assistant")
    return g.compile(checkpointer=checkpointer)


if __name__ == "__main__":
    print("== 1) Graphe minimal")
    print(graphe_simple.get_graph().draw_mermaid())
    print(graphe_simple.invoke({"messages": [HumanMessage("MaintiDoc")]})["messages"][-1].content)

    print("\n== 2) Routage conditionnel")
    print(graphe_ticket.invoke({"equipement": "PX-200", "severite": 2})["resultat"])
    print(graphe_ticket.invoke({"equipement": "CMP-7", "severite": 5})["resultat"])

    print("\n== 3) Boucle")
    graphe_boucle.invoke({"equipement": "PX-200", "points_restants": 3})

    if "--sans-llm" in sys.argv:
        raise SystemExit

    print("\n== 4) Agent ReAct avec ToolNode")
    agent = construire_agent()
    for etape in agent.stream({"messages": [HumanMessage("Ajoute 5 à 80 puis multiplie le résultat par 23.")]}, stream_mode="values"):
        etape["messages"][-1].pretty_print()

    print("\n== 5) Mémoire (checkpointer)")
    agent_memoire = construire_agent(InMemorySaver())
    config = {"configurable": {"thread_id": "1"}}
    agent_memoire.invoke({"messages": [HumanMessage("Je m'appelle Sara.")]}, config)
    r = agent_memoire.invoke({"messages": [HumanMessage("Quel est mon prénom ?")]}, config)
    print(r["messages"][-1].content)
    print("Messages conservés dans l'état :", len(agent_memoire.get_state(config).values["messages"]))
