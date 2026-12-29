"""Page Équipements : agent LangGraph client du serveur MCP src/serveurs_mcp/equipements.py."""

import asyncio
import json
from pathlib import Path

import streamlit as st

from src.agents.agent_equipements import URL_MCP, repondre

FICHES = Path(__file__).resolve().parents[1] / "data" / "equipements.json"

st.title("Équipements et entretiens")
st.caption("L'agent interroge les fiches d'équipement par le serveur MCP.")

equipements = json.loads(FICHES.read_text(encoding="utf-8"))
st.dataframe([{"référence": reference, **fiche} for reference, fiche in equipements.items()], hide_index=True)

with st.form("question_equipement"):
    question = st.text_input("Ta question", placeholder="Le PX-200 est-il en retard d'entretien ?")
    envoyer = st.form_submit_button("Demander à l'agent")

if envoyer and question.strip():
    try:
        with st.spinner("L'agent interroge le serveur MCP…"):
            reponse = asyncio.run(repondre(question.strip()))
        st.markdown(reponse)
    except Exception as erreur:
        st.error(f"Demande impossible. Vérifie qu'Ollama et le serveur MCP ({URL_MCP}) sont démarrés.")
        st.caption(f"Détail : {erreur}")
