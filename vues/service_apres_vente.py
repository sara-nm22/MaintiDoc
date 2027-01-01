"""Page SAV : orchestrateur multi-agents de src/agents/service_apres_vente.py."""

import asyncio
import json
from pathlib import Path

import streamlit as st

from src.agents.service_apres_vente import URL_MCP_RAG, traiter

PHOTOS = Path(__file__).resolve().parents[1] / "data" / "sav" / "photos"

st.title("Service après-vente")
st.caption("Chaque demande est confiée à l'agent documentaire (manuels et figures) ou à l'agent garantie.")

photos = json.loads((PHOTOS / "photos.json").read_text(encoding="utf-8"))
image_ref = st.selectbox("Photo jointe", [None, *photos], format_func=lambda ref: ref or "Aucune")
if image_ref:
    st.image(str(PHOTOS / photos[image_ref]["fichier"]), caption=photos[image_ref]["appareil"], width=320)

with st.form("demande_sav"):
    question = st.text_area("Demande du client", placeholder="Mon appareil PX200-0042 est-il encore sous garantie ?")
    envoyer = st.form_submit_button("Envoyer la demande", type="primary")

if envoyer and question.strip():
    try:
        with st.spinner("Traitement de la demande…"):
            resultat = asyncio.run(traiter(question.strip(), image_ref))
        with st.container(border=True):
            st.caption(f"Catégorie : {resultat['categorie']} · Agent : {resultat['agent']}")
            st.markdown(resultat["reponse_finale"])
    except Exception as erreur:
        st.error(f"Demande impossible. Vérifiez qu'Ollama et le serveur MCP ({URL_MCP_RAG}) sont démarrés.")
        st.caption(f"Détail : {erreur}")
