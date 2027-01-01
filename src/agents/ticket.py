"""Préparation d'un ticket de maintenance, créé seulement après validation humaine.

    START -> diagnostiquer -> consulter -> preparer --(ticket utile)--> validation --(validé)--> creer -> END
                                               \\--(inutile)--> END          \\--(refusé)--> END

- diagnostiquer : si une photo est jointe, l'outil MCP rag_multimodal l'explique avec les sources du manuel.
- consulter  : client MCP qui lit l'historique et le prochain entretien de l'équipement cité.
- preparer   : le LLM formule le problème et la priorité ; les faits (interventions, entretien)
               sont recopiés depuis les données MCP, pour qu'aucune date ne soit inventée.
- validation : interrupt() arrête le graphe ; rien n'est enregistré sans décision humaine.
- creer      : seul nœud qui écrit dans le registre, accessible uniquement après validation.

Démarrer d'abord src.serveurs_mcp.equipements, puis :
    .\\.venv\\Scripts\\python.exe -m src.agents.ticket "La PX-200 fait encore des bourrages papier"
"""

import asyncio
import json
import re
import sys
import textwrap
from pathlib import Path
from typing import Literal, Optional, TypedDict
from uuid import uuid4

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field

from src.agents.agent_equipements import URL_MCP
from src.agents.client_mcp import outils_mcp
from src.agents.llm import creer_llm
from src.agents.service_apres_vente import URL_MCP_RAG
from src.tickets import registre

PHOTOS = json.loads((Path(__file__).resolve().parents[2] / "data" / "sav" / "photos" / "photos.json").read_text(encoding="utf-8"))


class EtatTicket(TypedDict, total=False):
    demande_id: str
    demande: str
    image_ref: Optional[str]
    diagnostic: Optional[str]  # explication sourcée de la photo
    equipement: Optional[str]
    donnees: dict  # résultats des outils MCP, par nom d'outil
    analyse: str
    brouillon: Optional[dict]
    valide_par: str
    ticket: Optional[dict]
    statut: Literal["sans_ticket", "a_valider", "valide", "refuse", "cree"]


class Brouillon(BaseModel):
    ticket_necessaire: bool = Field(description="True si une panne, une anomalie ou un entretien en retard demande une intervention")
    titre: str = Field(description="Symptôme précis en moins de 10 mots, sans le mot ticket, par ex. Fuite d'air au raccord de sortie")
    symptome: str = Field(description="Une ou deux phrases qui décrivent le problème constaté, sans recopier les consignes du technicien")
    priorite: Literal["haute", "moyenne", "basse"] = Field(description="haute : arrêt ou danger ; moyenne : gêne ou panne répétée ; basse : sans urgence")


OUTILS = ("prochain_entretien", "historique_interventions")


def trouver_equipement(texte):
    """Référence citée dans la demande ; None si aucune ou plusieurs."""
    compact = re.sub(r"[\s_-]+", "", texte.upper())
    trouvees = [ref for ref in registre.EQUIPEMENTS if re.search(re.escape(ref.replace("-", "")) + r"(?!\d)", compact)]
    return trouvees[0] if len(trouvees) == 1 else None


def question_photo(demande):
    """Partie de la demande qui concerne la photo, sans les consignes sur l'historique et le ticket."""
    phrases = re.split(r"(?<=[.?!])\s+", demande.strip())
    utiles = [p for p in phrases if not re.search(r"ticket|intervention|historique", p, re.I)]
    return " ".join(utiles) or "Que signifie ce voyant et que dois-je faire ?"


async def diagnostiquer(etat: EtatTicket):
    image_ref = etat.get("image_ref")
    if not image_ref and (trouve := re.search(r"\bimg_[a-z0-9_]+\b", etat["demande"], re.I)):
        image_ref = trouve.group(0).lower()
    if not image_ref:
        return {"image_ref": None, "diagnostic": None}
    if image_ref not in PHOTOS:
        return {"image_ref": image_ref, "diagnostic": None}
    async with outils_mcp(URL_MCP_RAG) as outils:
        outil = next(o for o in outils if o.name == "rag_multimodal")
        diagnostic = await outil.ainvoke({"question": question_photo(etat["demande"]), "image_ref": image_ref})
    return {"image_ref": image_ref, "diagnostic": diagnostic}


async def consulter(etat: EtatTicket):
    equipement, image_ref = trouver_equipement(etat["demande"]), etat.get("image_ref")
    if image_ref and image_ref not in PHOTOS:
        return {"equipement": None, "donnees": {}, "analyse": f"Photo {image_ref} introuvable."}
    if image_ref:
        appareil = PHOTOS[image_ref]["appareil"]
        if equipement and equipement != appareil:
            return {"equipement": None, "donnees": {}, "analyse": f"La photo montre {appareil}, mais la demande cite {equipement}. Précisez l'équipement."}
        equipement = appareil if appareil in registre.EQUIPEMENTS else equipement
    if equipement is None:
        connues = ", ".join(registre.EQUIPEMENTS)
        return {"equipement": None, "donnees": {}, "analyse": f"Indiquez un seul équipement connu dans votre demande : {connues}."}
    async with outils_mcp(URL_MCP) as outils:
        par_nom = {outil.name: outil for outil in outils}
        donnees = {nom: json.loads(await par_nom[nom].ainvoke({"reference": equipement})) for nom in OUTILS}
    return {"equipement": equipement, "donnees": donnees, "analyse": "\n\n".join(filter(None, [diagnostic_photo(etat), resumer_faits(donnees)]))}


def diagnostic_photo(etat):
    return f"D'après la photo :\n\n{etat['diagnostic']}" if etat.get("diagnostic") else ""


def resumer_faits(donnees):
    """Faits recopiés des outils MCP, sans passer par le LLM."""
    lignes = ["Dernières interventions :"]
    for i in donnees["historique_interventions"]["interventions"][:3]:
        lignes.append(f"- {i['date']} ({i['id']}, {i['type']}) : {i['description']}")
    if len(lignes) == 1:
        lignes.append("- aucune")
    entretien = donnees["prochain_entretien"]
    lignes.append(f"\nProchain entretien : {entretien['prochain_entretien']}" + (" (en retard)" if entretien["en_retard"] else ""))
    return "\n".join(lignes)


def raccourcir(titre):
    """Titre court : sans parenthèse, coupé entre deux mots."""
    return textwrap.shorten(re.sub(r"\s*\([^)]*\)?", "", titre), 80, placeholder="…") or titre[:80]


def preparer(etat: EtatTicket):
    if etat["equipement"] is None:
        return {"brouillon": None, "statut": "sans_ticket"}
    brouillon = creer_llm().with_structured_output(Brouillon).invoke(
        "Prépare en français un brouillon de ticket de maintenance, uniquement à partir de ces éléments.\n"
        f"Équipement : {etat['equipement']}\nDemande du technicien : {etat['demande']}\n"
        f"Données :\n{etat['analyse']}"
    )
    if not brouillon.ticket_necessaire:
        return {"brouillon": None, "statut": "sans_ticket"}
    titre, symptome = brouillon.titre.strip(), brouillon.symptome.strip()
    if not symptome:  # aucune panne décrite : seul un entretien en retard justifie un ticket
        if not etat["donnees"]["prochain_entretien"]["en_retard"]:
            return {"brouillon": None, "statut": "sans_ticket"}
        titre, symptome = "Entretien préventif en retard", "Aucune panne signalée. La date d'entretien prévue est dépassée."
    elif not titre or re.search(r"ticket|maintenance", titre, re.I):
        titre = symptome  # un petit modèle propose parfois un titre vide de sens
    return {
        "brouillon": {
            "equipement": etat["equipement"],
            "titre": raccourcir(titre),
            "description": f"{symptome}\n\n{etat['analyse']}",
            "priorite": brouillon.priorite,
        },
        "statut": "a_valider",
    }


def validation(etat: EtatTicket):
    """Pause du graphe. Reprise avec {"decision": "valider" | "refuser", "ticket": {...}, "valide_par": "..."}."""
    decision = interrupt({"action": "creer_ticket", "ticket": etat["brouillon"]})
    if not isinstance(decision, dict) or decision.get("decision") != "valider":
        return {"statut": "refuse"}  # toute réponse autre qu'une validation explicite vaut refus
    ticket = registre.verifier(decision.get("ticket") or etat["brouillon"], decision.get("valide_par"))
    return {"brouillon": ticket, "valide_par": decision["valide_par"], "statut": "valide"}


def creer(etat: EtatTicket):
    return {"ticket": registre.creer(etat["demande_id"], etat["brouillon"], etat["valide_par"]), "statut": "cree"}


constructeur = StateGraph(EtatTicket)
for nom, noeud in (("diagnostiquer", diagnostiquer), ("consulter", consulter), ("preparer", preparer), ("validation", validation), ("creer", creer)):
    constructeur.add_node(nom, noeud)
constructeur.add_edge(START, "diagnostiquer")
constructeur.add_edge("diagnostiquer", "consulter")
constructeur.add_edge("consulter", "preparer")
constructeur.add_conditional_edges("preparer", lambda e: "validation" if e["statut"] == "a_valider" else END, ["validation", END])
constructeur.add_conditional_edges("validation", lambda e: "creer" if e["statut"] == "valide" else END, ["creer", END])
constructeur.add_edge("creer", END)

# Studio fournit sa propre persistance, nécessaire à interrupt().
graph = constructeur.compile()


def compiler_avec_memoire():
    return constructeur.compile(checkpointer=InMemorySaver())


def _config(demande_id):
    return {"configurable": {"thread_id": demande_id}}


async def demander(graphe, demande, image_ref=None):
    """Lance la consultation et le brouillon ; s'arrête avant toute création."""
    demande_id = uuid4().hex
    return await graphe.ainvoke({"demande_id": demande_id, "demande": demande, "image_ref": image_ref}, _config(demande_id))


async def decider(graphe, demande_id, decision, ticket=None, valide_par=""):
    """Reprend le graphe avec la décision humaine."""
    if not (await graphe.aget_state(_config(demande_id))).next:
        raise ValueError("Cette demande n'attend plus de décision.")
    if decision == "valider":
        registre.verifier(ticket or {}, valide_par)  # erreur de saisie signalée sans reprendre le graphe
    return await graphe.ainvoke(
        Command(resume={"decision": decision, "ticket": ticket, "valide_par": valide_par}), _config(demande_id)
    )


async def main():
    graphe = compiler_avec_memoire()
    etat = await demander(graphe, " ".join(sys.argv[1:]) or "La PX-200 fait encore des bourrages papier, prépare un ticket.")
    print(etat["analyse"])
    if etat["statut"] != "a_valider":
        print("Aucun ticket proposé.")
        return
    print(json.dumps(etat["brouillon"], ensure_ascii=False, indent=2))
    nom = input("Ton nom pour valider (vide pour refuser) : ").strip()
    etat = await decider(graphe, etat["demande_id"], "valider" if nom else "refuser", etat["brouillon"], nom)
    print(f"Ticket n° {etat['ticket']['numero']} créé." if etat["statut"] == "cree" else "Ticket refusé, rien n'a été créé.")


if __name__ == "__main__":
    asyncio.run(main())
