"""A.2 — Ajout d'une mémoire conversationnelle (checkpointer + thread_id).

InMemorySaver garde l'historique tant que le processus tourne. Pour une mémoire
persistante, PostgresSaver (langgraph-checkpoint-postgres) peut réutiliser la base
PostgreSQL de MaintiDoc.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langchain.agents import create_agent
from langchain.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from commun import creer_llm, derniere_reponse

agent = create_agent(
    model=creer_llm(),
    tools=[],
    system_prompt="Tu es l'assistant de maintenance MaintiDoc. Réponds en français, brièvement.",
    checkpointer=InMemorySaver(),
)


def discuter(message, thread_id):
    config = {"configurable": {"thread_id": thread_id}}
    resultat = agent.invoke({"messages": [HumanMessage(message)]}, config=config)
    return derniere_reponse(resultat)


if __name__ == "__main__":
    print("[thread 1]", discuter("Je m'appelle Sara et je travaille sur l'imprimante PX-200.", "1"))
    print("[thread 1]", discuter("Comment je m'appelle et sur quel appareil je travaille ?", "1"))
    # Un autre fil de conversation n'a pas accès à cet historique.
    print("[thread 2]", discuter("Comment je m'appelle ?", "2"))
