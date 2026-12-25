"""A.4 — Tools prédéfinis : DuckDuckGo, Tavily et PythonREPLTool.

Usage :
    python 04_tools_predefinis.py duckduckgo
    python 04_tools_predefinis.py tavily        (TAVILY_API_KEY requise dans .env)
    python 04_tools_predefinis.py python

Attention : PythonREPLTool exécute du code Python arbitraire sur la machine.
À n'utiliser qu'en local, pour la démonstration.
"""

import os
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langchain.agents import create_agent
from langchain.messages import HumanMessage
from langchain.tools import tool

from commun import creer_llm, derniere_reponse


@tool
def recherche_duckduckgo(requete: str, nb_resultats: int = 5) -> str:
    """Recherche sur le web avec DuckDuckGo et retourne titres, extraits et URL."""
    from ddgs import DDGS

    print(f"  -> DuckDuckGo : {requete!r}")
    try:
        resultats = DDGS().text(requete, region="fr-fr", max_results=nb_resultats)
    except Exception as erreur:  # réseau indisponible, limitation de débit...
        return f"Recherche impossible : {erreur}"
    if not resultats:
        return f"Aucun résultat pour {requete}"
    return "\n\n".join(f"{r['title']}\n{r['body']}\n{r['href']}" for r in resultats)


def agent_duckduckgo():
    return create_agent(
        model=creer_llm(),
        tools=[recherche_duckduckgo],
        system_prompt=f"Tu cherches sur le web avant de répondre. Nous sommes le {date.today()}. Cite les URL.",
    )


def agent_tavily():
    from langchain_tavily import TavilySearch

    if not os.getenv("TAVILY_API_KEY"):
        raise SystemExit("Définir TAVILY_API_KEY dans activites/activite5/.env")
    return create_agent(
        model=creer_llm(),
        tools=[TavilySearch(max_results=5, search_depth="advanced")],
        system_prompt=f"Tu cherches sur le web avec Tavily avant de répondre. Nous sommes le {date.today()}.",
    )


def agent_python():
    from langchain_experimental.tools import PythonREPLTool

    repl = PythonREPLTool()

    @tool
    def executer_python(code: str) -> str:
        """Exécute du code Python et retourne ce qu'il affiche avec print()."""
        print(f"  -> PythonREPLTool :\n{code}")
        sortie = repl.invoke(code)
        return sortie or "Aucune sortie : ajoute print() autour du résultat et relance."

    # Le schéma d'entrée de PythonREPLTool s'appelle « query » ; les petits modèles envoient
    # souvent « code ». L'enveloppe @tool expose un paramètre explicite.
    return create_agent(
        model=creer_llm(),
        tools=[executer_python],
        system_prompt=(
            "Tu es un assistant qui résout les calculs en exécutant du code Python avec l'outil "
            "executer_python. Utilise print() pour afficher le résultat, puis donne-le en français."
        ),
    )


DEMOS = {
    "duckduckgo": (agent_duckduckgo, "Quelles sont les causes fréquentes d'un voyant clignotant sur une imprimante laser ?"),
    "tavily": (agent_tavily, "Quel temps fait-il aujourd'hui à Casablanca ?"),
    "python": (agent_python, "Trie les listes [6,5,8,3,2] et [65,15,8,13,2] puis calcule la somme de tous leurs éléments."),
}

if __name__ == "__main__":
    choix = sys.argv[1] if len(sys.argv) > 1 else "python"
    fabrique, question = DEMOS[choix]
    print(f"Question : {question}")
    print("Réponse :", derniere_reponse(fabrique().invoke({"messages": [HumanMessage(question)]})))
