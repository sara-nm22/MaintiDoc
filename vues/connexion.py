"""Page Connexion : seule page accessible tant que personne n'est connecté."""

import streamlit as st

from src.securite import comptes

st.title("Connexion à MaintiDoc")
st.caption("Assistant documentaire pour les techniciens de maintenance.")

if not comptes.existe_un_compte():
    st.info("Aucun compte pour le moment. Créez le premier dans un terminal, puis rechargez cette page :")
    st.code(r".\.venv\Scripts\python.exe -m src.securite.comptes", language="powershell")
    st.stop()

with st.form("connexion"):
    nom = st.text_input("Nom")
    mot_de_passe = st.text_input("Mot de passe", type="password")
    envoyer = st.form_submit_button("Se connecter", type="primary", width="stretch")

if envoyer:
    try:
        st.session_state["utilisateur"] = comptes.authentifier(nom, mot_de_passe)
    except ValueError as erreur:
        st.error(str(erreur))
    else:
        st.rerun()
