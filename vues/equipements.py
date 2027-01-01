"""Page Équipements : agent LangGraph client du serveur MCP src/serveurs_mcp/equipements.py."""

import asyncio
import json
from datetime import date, timedelta
from pathlib import Path

import streamlit as st

from src.agents.agent_equipements import URL_MCP, repondre

FICHES = Path(__file__).resolve().parents[1] / "data" / "equipements.json"

st.title("Équipements et entretiens")
st.caption("Suivi des machines et de leurs entretiens préventifs.")

equipements = json.loads(FICHES.read_text(encoding="utf-8"))
lignes = []
for reference, fiche in equipements.items():
    dernier = date.fromisoformat(fiche["dernier_entretien"])
    prochain = dernier + timedelta(days=fiche["intervalle_jours"])
    lignes.append({
        "Référence": reference,
        "Type": fiche["type"].capitalize(),
        "Site": fiche["site"],
        "Dernier entretien": dernier,
        "Prochain entretien": prochain,
        "État": "En retard" if prochain < date.today() else "À jour",
    })
retards = sum(ligne["État"] == "En retard" for ligne in lignes)

with st.container(horizontal=True):
    st.metric("Équipements suivis", len(lignes), border=True)
    st.metric("Entretiens en retard", retards, border=True)
    st.metric("Entretiens à jour", len(lignes) - retards, border=True)

dates = {nom: st.column_config.DateColumn(format="DD/MM/YYYY") for nom in ("Dernier entretien", "Prochain entretien")}
st.dataframe(lignes, hide_index=True, column_config=dates)

st.subheader("Interroger les fiches")

with st.form("question_equipement"):
    question = st.text_input("Votre question", placeholder="Le PX-200 est-il en retard d'entretien ?")
    envoyer = st.form_submit_button("Envoyer", type="primary")

if envoyer and question.strip():
    try:
        with st.spinner("Consultation des fiches…"):
            reponse = asyncio.run(repondre(question.strip()))
        with st.container(border=True):
            st.markdown(reponse)
    except Exception as erreur:
        st.error(f"Demande impossible. Vérifiez qu'Ollama et le serveur MCP ({URL_MCP}) sont démarrés.")
        st.caption(f"Détail : {erreur}")
