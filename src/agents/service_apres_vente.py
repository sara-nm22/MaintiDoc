"""Synthèse — Service après-vente piloté par un orchestrateur LangGraph.

    START -> orchestrateur --(documentation)--> agent_documentaire --\\
                  ^      \\--(garantie)------> agent_garantie -------+--> orchestrateur
                  |                                                       |
                  +------------------- (réponse finale disponible) --> END

- orchestrateur      : classe la demande (documentation / garantie) et choisit l'agent ;
                       termine dès que reponse_finale est disponible.
- agent_documentaire : agent ReAct dont l'unique outil, rag_multimodal, est distant :
                       publié par src.serveurs_mcp.rag_sav et appelé via un client MCP (streamable-http).
- agent_garantie     : agent ReAct avec l'outil local consulter_garantie (registre en lecture seule).

Démarrer d'abord le serveur MCP, puis :
    .\\.venv\\Scripts\\python.exe -m src.agents.service_apres_vente
"""

import asyncio
import json
import os
import re
import sys
from datetime import date
from pathlib import Path
from types import MappingProxyType
from typing import Annotated, Literal, Optional, TypedDict

from langchain.agents import create_agent
from langchain.messages import AIMessage, AnyMessage, HumanMessage, ToolMessage
from langchain.tools import tool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field

from src.agents import sources
from src.agents.client_mcp import outils_mcp
from src.agents.llm import creer_llm

URL_MCP_RAG = os.getenv("MCP_RAG_URL", "http://127.0.0.1:24001/mcp")
REGISTRE = Path(__file__).resolve().parents[2] / "data" / "sav" / "registre_garantie.json"
Categorie = Literal["documentation", "garantie"]
AGENT_PAR_CATEGORIE = {"documentation": "agent_documentaire", "garantie": "agent_garantie"}


# ------------------------------------------------------------------ état partagé
class EtatSAV(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    question: str
    image_ref: Optional[str]
    categorie: Optional[Categorie]
    agent: Optional[str]
    reponse_finale: Optional[str]


# ------------------------------------------------------------ outil local garantie
def _charger_registre():
    """Le registre est exposé en lecture seule (MappingProxyType) : aucun tool ne peut le modifier."""
    with REGISTRE.open(encoding="utf-8") as f:
        return MappingProxyType(json.load(f))


REGISTRE_GARANTIE = _charger_registre()


def _ajouter_mois(jour: date, mois: int) -> date:
    total = jour.month - 1 + mois
    annee, mois_final = jour.year + total // 12, total % 12 + 1
    return jour.replace(year=annee, month=mois_final, day=min(jour.day, 28))


@tool
def consulter_garantie(numero_serie: str) -> dict:
    """Consulte le registre des garanties (lecture seule) pour un numéro de série, par ex. PX200-0042.
    Retourne le modèle, la date d'achat, la date de fin de garantie et si l'appareil est encore couvert."""
    fiche = REGISTRE_GARANTIE.get(numero_serie.strip().upper())
    if fiche is None:
        return {"numero_serie": numero_serie, "trouve": False}
    duree = fiche["duree_mois"] + (fiche.get("duree_extension_mois", 0) if fiche.get("extension") else 0)
    fin = _ajouter_mois(date.fromisoformat(fiche["date_achat"]), duree)
    return {
        "numero_serie": numero_serie.upper(),
        "trouve": True,
        "modele": fiche["modele"],
        "date_achat": fiche["date_achat"],
        "duree_mois": duree,
        "fin_garantie": fin.isoformat(),
        "sous_garantie": date.today() <= fin,
        "date_verification": date.today().isoformat(),
    }


# ------------------------------------------------------------------ orchestrateur
class Decision(BaseModel):
    categorie: Categorie = Field(description="documentation : dépannage, voyant, photo, manuel. garantie : vérification de garantie, numéro de série.")


PROMPT_CLASSIFICATION = """Tu es l'orchestrateur du service après-vente d'un distributeur d'appareils électroniques.
Classe la demande dans UNE seule catégorie :
- documentation : dépannage, signification d'un voyant ou d'un pictogramme, photo de l'écran, procédure du manuel ;
- garantie : vérifier si un appareil est encore sous garantie à partir d'un numéro de série.
Demande : {question}"""

MOTS_GARANTIE = re.compile(r"garantie|n(?:um[ée]ro)?\s*de\s*s[ée]rie|\b[A-Z]{2,}\d*-\d{3,}\b", re.I)


def classer(question: str) -> Categorie:
    try:
        return creer_llm().with_structured_output(Decision).invoke(PROMPT_CLASSIFICATION.format(question=question)).categorie
    except Exception:
        # Routage de secours déterministe, comme dans le prototype MaintiDoc.
        return "garantie" if MOTS_GARANTIE.search(question) else "documentation"


def orchestrateur(etat: EtatSAV):
    if etat.get("reponse_finale"):
        return {}  # une réponse finale est disponible : l'exécution se termine
    question = etat.get("question") or next(m.content for m in reversed(etat["messages"]) if isinstance(m, HumanMessage))
    image_ref = etat.get("image_ref")
    if not image_ref and (trouve := re.search(r"\bimg_[a-z0-9_]+\b", question, re.I)):
        image_ref = trouve.group(0)
    categorie = classer(question)
    agent = AGENT_PAR_CATEGORIE[categorie]
    print(f"[orchestrateur] catégorie={categorie} -> {agent}")
    return {"question": question, "image_ref": image_ref, "categorie": categorie, "agent": agent}


def router(etat: EtatSAV):
    return END if etat.get("reponse_finale") else etat["agent"]


# -------------------------------------------------------------- agents spécialisés
async def agent_documentaire(etat: EtatSAV):
    # Client MCP : la session streamable-http reste ouverte le temps de l'exécution de l'agent.
    async with outils_mcp(URL_MCP_RAG) as outils:  # contient rag_multimodal, publié par le serveur MCP
        agent = create_agent(
            model=creer_llm(),
            tools=outils,
            system_prompt=(
                "Tu es l'agent documentaire du SAV. Appelle toujours l'outil rag_multimodal avec la question du client "
                "et, si elle existe, la référence de la photo (image_ref). Restitue ensuite sa réponse sans rien ajouter."
            ),
        )
        consigne = f"Question du client : {etat['question']}\nimage_ref : {etat.get('image_ref') or 'aucune'}"
        resultat = await agent.ainvoke({"messages": [HumanMessage(consigne)]})
        retours = [m.content for m in resultat["messages"] if isinstance(m, ToolMessage) and m.status != "error"]
        if retours:
            reponse, _ = sources.separer(resultat["messages"][-1].content)
        else:  # le modèle a répondu sans consulter les manuels : sa réponse n'est pas vérifiable
            outil = next(o for o in outils if o.name == "rag_multimodal")
            retours = [await outil.ainvoke({"question": etat["question"], "image_ref": etat.get("image_ref")})]
            reponse, _ = sources.separer(retours[0])
    # Les références viennent de l'outil, pas du texte réécrit par le modèle.
    references = list(dict.fromkeys(r for retour in retours for r in sources.separer(retour)[1]))
    reponse = sources.ajouter(reponse, references)
    return {"reponse_finale": reponse, "messages": [AIMessage(reponse, name="agent_documentaire")]}


def agent_garantie(etat: EtatSAV):
    agent = create_agent(
        model=creer_llm(),
        tools=[consulter_garantie],
        system_prompt=(
            "Tu es l'agent garantie du SAV. Extrais le numéro de série de la demande, appelle consulter_garantie, "
            "puis indique clairement si l'appareil est sous garantie, avec la date de fin de garantie. "
            "Si le numéro est introuvable ou absent, demande au client de le vérifier."
        ),
    )
    resultat = agent.invoke({"messages": [HumanMessage(etat["question"])]})
    reponse = resultat["messages"][-1].content
    return {"reponse_finale": reponse, "messages": [AIMessage(reponse, name="agent_garantie")]}


# ------------------------------------------------------------------------ graphe
constructeur = StateGraph(EtatSAV)
constructeur.add_node("orchestrateur", orchestrateur)
constructeur.add_node("agent_documentaire", agent_documentaire)
constructeur.add_node("agent_garantie", agent_garantie)
constructeur.add_edge(START, "orchestrateur")
constructeur.add_conditional_edges("orchestrateur", router, ["agent_documentaire", "agent_garantie", END])
constructeur.add_edge("agent_documentaire", "orchestrateur")  # l'agent rend la main
constructeur.add_edge("agent_garantie", "orchestrateur")
graph = constructeur.compile()


async def traiter(question, image_ref=None):
    return await graph.ainvoke({"messages": [HumanMessage(question)], "question": question, "image_ref": image_ref})


EXEMPLES = [
    ("Mon imprimante PX-200 affiche un voyant clignotant. Que signifie le pictogramme sur la photo jointe ?", "img_px200_01", "documentation", "agent_documentaire"),
    ("Est-ce que mon imprimante est encore sous garantie ? Son numéro de série est PX200-0042.", None, "garantie", "agent_garantie"),
]


async def main():
    if len(sys.argv) > 1:
        resultat = await traiter(" ".join(sys.argv[1:]))
        print(resultat["reponse_finale"])
        return
    for numero, (question, image_ref, categorie_attendue, agent_attendu) in enumerate(EXEMPLES, start=1):
        print(f"\n===== Exemple {numero} =====\n{question}" + (f"  (photo {image_ref})" if image_ref else ""))
        resultat = await traiter(question, image_ref)
        ok = resultat["categorie"] == categorie_attendue and resultat["agent"] == agent_attendu
        print(f"Catégorie : {resultat['categorie']} · Agent : {resultat['agent']}  [{'OK' if ok else 'ÉCART'}]")
        print(f"Réponse :\n{resultat['reponse_finale']}")


if __name__ == "__main__":
    asyncio.run(main())
