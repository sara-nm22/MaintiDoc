"""MaintiDoc : point d'entrée unique de l'application.

    .\\.venv\\Scripts\\python.exe -m streamlit run .\\app.py
"""

import streamlit as st

st.set_page_config(page_title="MaintiDoc", page_icon=":material/build:")

if "utilisateur" not in st.session_state:
    st.logo("vues/ressources/logo_clair.svg", size="large")
    st.navigation([st.Page("vues/connexion.py", title="Connexion", icon=":material/lock:")], position="hidden").run()
    st.stop()

# Le second logo s'affiche quand le menu est replié, sur fond clair.
st.logo("vues/ressources/logo.svg", size="large", icon_image="vues/ressources/logo_clair.svg")

page = st.navigation(
    {
        "Documents": [
            st.Page("vues/documents.py", title="Questions sur un PDF", icon=":material/description:", default=True),
            st.Page("vues/conversation.py", title="Conversation", icon=":material/forum:"),
        ],
        "Maintenance": [
            st.Page("vues/equipements.py", title="Équipements", icon=":material/precision_manufacturing:"),
            st.Page("vues/tickets.py", title="Tickets", icon=":material/assignment:"),
            st.Page("vues/service_apres_vente.py", title="Service après-vente", icon=":material/support_agent:"),
            st.Page("vues/taches.py", title="Tâches", icon=":material/checklist:"),
        ],
    }
)

with st.sidebar:
    st.markdown(f":material/person: {st.session_state['utilisateur']}")
    if st.button("Se déconnecter", icon=":material/logout:", width="stretch"):
        st.session_state.clear()
        st.rerun()

page.run()
