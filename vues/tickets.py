"""Page Tickets : consultation de l'historique par MCP et ticket créé après validation humaine (src/agents/ticket.py)."""

import asyncio
from pathlib import Path

import streamlit as st

from src.agents.agent_equipements import URL_MCP
from src.agents.service_apres_vente import URL_MCP_RAG
from src.agents.ticket import PHOTOS, compiler_avec_memoire, decider, demander
from src.tickets import registre


@st.cache_resource
def charger_graphe_tickets():
    return compiler_avec_memoire()


graphe = charger_graphe_tickets()

st.title("Interventions et tickets")
st.caption("L'assistant explique la photo jointe, consulte l'historique et prépare un ticket. Rien n'est créé sans votre validation.")

DOSSIER_PHOTOS = Path(__file__).resolve().parents[1] / "data" / "sav" / "photos"
image_ref = st.selectbox("Photo jointe", [None, *PHOTOS], format_func=lambda ref: ref or "Aucune")
if image_ref:
    st.image(str(DOSSIER_PHOTOS / PHOTOS[image_ref]["fichier"]), caption=PHOTOS[image_ref]["appareil"], width=320)

with st.form("demande_ticket"):
    demande = st.text_area("Demande", placeholder="La PX-200 fait encore des bourrages papier. Prépare un ticket si nécessaire.")
    envoyer = st.form_submit_button("Consulter et préparer", type="primary")

if envoyer and demande.strip():
    st.session_state.pop("demande_ticket_en_cours", None)
    try:
        with st.spinner("Analyse de la demande et préparation…"):
            st.session_state["demande_ticket_en_cours"] = asyncio.run(demander(graphe, demande.strip(), image_ref))
    except Exception as erreur:
        st.error(f"Demande impossible. Vérifiez qu'Ollama et les serveurs MCP ({URL_MCP}, {URL_MCP_RAG}) sont démarrés.")
        st.caption(f"Détail : {erreur}")

etat = st.session_state.get("demande_ticket_en_cours")
if etat:
    st.subheader(etat["equipement"] or "Équipement à préciser")
    st.markdown(etat["analyse"])

    if etat["statut"] == "sans_ticket" and etat["equipement"]:
        st.info("Aucun ticket ne semble nécessaire.")
    elif etat["statut"] == "refuse":
        st.info("Ticket refusé. Rien n'a été créé.")
    elif etat["statut"] == "cree":
        st.success(f"Ticket n° {etat['ticket']['numero']} créé, validé par {etat['ticket']['valide_par']}.")
    elif etat["statut"] == "a_valider":
        brouillon, cle = etat["brouillon"], etat["demande_id"]
        st.warning("Brouillon à vérifier : le ticket n'est pas encore créé.")
        with st.form("validation_ticket"):
            titre = st.text_input("Titre", brouillon["titre"], key=f"titre_{cle}")
            description = st.text_area("Description", brouillon["description"], height=220, key=f"description_{cle}")
            priorite = st.selectbox("Priorité", registre.PRIORITES, registre.PRIORITES.index(brouillon["priorite"]), key=f"priorite_{cle}")
            st.caption(f"Validé par : {st.session_state['utilisateur']}")
            with st.container(horizontal=True):
                valider = st.form_submit_button("Valider et créer le ticket", type="primary", icon=":material/check:")
                refuser = st.form_submit_button("Refuser", icon=":material/close:")
        if valider or refuser:
            ticket = {"equipement": brouillon["equipement"], "titre": titre, "description": description, "priorite": priorite}
            try:
                st.session_state["demande_ticket_en_cours"] = asyncio.run(
                    decider(graphe, cle, "valider" if valider else "refuser", ticket, st.session_state["utilisateur"])
                )
                st.rerun()
            except ValueError as erreur:
                st.error(str(erreur))

tickets = registre.lister()
st.subheader("Tickets créés")
if tickets:
    st.dataframe(
        tickets,
        hide_index=True,
        column_order=["numero", "equipement", "titre", "priorite", "valide_par", "cree_le", "description"],
        column_config={
            "numero": st.column_config.NumberColumn("N°", width="small"),
            "equipement": "Équipement",
            "titre": "Titre",
            "priorite": "Priorité",
            "valide_par": "Validé par",
            "cree_le": st.column_config.DatetimeColumn("Créé le", format="DD/MM/YYYY HH:mm"),
            "description": "Description",
        },
    )
else:
    st.caption("Aucun ticket pour le moment.")
