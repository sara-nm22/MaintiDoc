"""C.2 — Agent LangGraph qui utilise le serveur MCP via streamable-http.

Démarrer d'abord src.serveurs_mcp.equipements, puis :
    .\\.venv\\Scripts\\python.exe -m src.agents.agent_equipements
    .\\.venv\\Scripts\\python.exe -m src.agents.agent_equipements "Le PX-200 est-il en retard d'entretien ?"
"""

import asyncio
import os
import sys
from typing import Annotated, TypedDict

from langchain.messages import AnyMessage, HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from src.agents.client_mcp import outils_mcp
from src.agents.llm import creer_llm

URL_MCP = os.getenv("MCP_URL", "http://127.0.0.1:24000/mcp")


class Etat(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]


def construire_graphe(outils):
    print("Tools MCP disponibles :", [o.name for o in outils])
    llm = creer_llm().bind_tools(outils)
    systeme = SystemMessage("Tu es l'assistant de maintenance MaintiDoc. Utilise les outils MCP pour répondre, en français.")

    async def assistant(etat: Etat):
        return {"messages": [await llm.ainvoke([systeme] + etat["messages"])]}

    g = StateGraph(Etat)
    g.add_node("assistant", assistant)
    g.add_node("outils", ToolNode(outils))
    g.add_edge(START, "assistant")
    g.add_conditional_edges("assistant", lambda e: "outils" if e["messages"][-1].tool_calls else END, ["outils", END])
    g.add_edge("outils", "assistant")
    return g.compile()


async def repondre(question):
    async with outils_mcp(URL_MCP) as outils:  # session streamable-http ouverte pendant l'échange
        resultat = await construire_graphe(outils).ainvoke({"messages": [HumanMessage(question)]})
    return resultat["messages"][-1].content


async def main():
    if len(sys.argv) > 1:
        print("Réponse :", await repondre(" ".join(sys.argv[1:])))
        return
    while (question := input("\nQuestion (exit) : ").strip()) not in ("", "exit"):
        print("Réponse :", await repondre(question))


if __name__ == "__main__":
    asyncio.run(main())
