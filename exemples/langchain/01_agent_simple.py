"""A.1 — Agent simple avec LangChain (create_agent, sans outil ni mémoire).

Lancer depuis la racine du projet :
    .\\.venv\\Scripts\\python.exe -m exemples.langchain.01_agent_simple
"""


from langchain.agents import create_agent
from langchain.messages import HumanMessage

from src.agents.llm import creer_llm, derniere_reponse

agent = create_agent(
    model=creer_llm(),
    tools=[],
    system_prompt="Tu es l'assistant de maintenance MaintiDoc. Réponds en français, brièvement.",
)

if __name__ == "__main__":
    r1 = agent.invoke({"messages": [HumanMessage("Je m'appelle Sara.")]})
    print("Agent :", derniere_reponse(r1))

    # Sans mémoire, le second appel ne connaît pas le premier.
    r2 = agent.invoke({"messages": [HumanMessage("Comment je m'appelle ?")]})
    print("Agent :", derniere_reponse(r2))
