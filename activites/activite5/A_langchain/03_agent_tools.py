"""A.3 — Ajout de tools personnalisés à l'agent (pattern ReAct)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langchain.agents import create_agent
from langchain.messages import HumanMessage
from langchain.tools import tool

from commun import creer_llm, derniere_reponse

EQUIPEMENTS = {
    "PX-200": {"type": "imprimante", "site": "Atelier A", "dernier_entretien": "2026-10-02"},
    "CMP-7": {"type": "compresseur", "site": "Atelier B", "dernier_entretien": "2026-06-18"},
}


@tool
def consulter_equipement(reference: str) -> dict:
    """Retourne la fiche d'un équipement (type, site, date du dernier entretien) à partir de sa référence, par exemple PX-200."""
    print(f"  -> tool consulter_equipement({reference!r})")
    fiche = EQUIPEMENTS.get(reference.strip().upper())
    return fiche or {"erreur": f"Référence inconnue : {reference}"}


@tool
def calculer_prochain_entretien(reference: str, intervalle_jours: int = 90) -> dict:
    """Calcule la date du prochain entretien (AAAA-MM-JJ) d'un équipement à partir de sa référence et d'un intervalle en jours."""
    from datetime import date, timedelta

    print(f"  -> tool calculer_prochain_entretien({reference!r}, {intervalle_jours})")
    fiche = EQUIPEMENTS.get(reference.strip().upper())
    if fiche is None:
        return {"erreur": f"Référence inconnue : {reference}"}
    prochain = date.fromisoformat(fiche["dernier_entretien"]) + timedelta(days=intervalle_jours)
    return {"reference": reference.upper(), "prochain_entretien": prochain.isoformat()}


agent = create_agent(
    model=creer_llm(),
    tools=[consulter_equipement, calculer_prochain_entretien],
    system_prompt=(
        "Tu es l'assistant de maintenance MaintiDoc. Utilise les outils pour obtenir les "
        "informations sur les équipements. Ne calcule jamais une date toi-même : appelle "
        "calculer_prochain_entretien. Réponds en français."
    ),
)

if __name__ == "__main__":
    question = "Quand a eu lieu le dernier entretien du PX-200 et quand faut-il prévoir le prochain (tous les 90 jours) ?"
    resultat = agent.invoke({"messages": [HumanMessage(question)]})
    for message in resultat["messages"]:
        message.pretty_print()
    print("\nRéponse finale :", derniere_reponse(resultat))
