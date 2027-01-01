"""MaintiDoc : point d'entrée unique de l'application.

    .\\.venv\\Scripts\\python.exe -m streamlit run .\\app.py
"""

import streamlit as st

st.set_page_config(page_title="MaintiDoc", page_icon="🔧")

st.navigation(
    {
        "Documents": [
            st.Page("vues/documents.py", title="Questions sur un PDF", icon="📄", default=True),
            st.Page("vues/conversation.py", title="Conversation", icon="💬"),
        ],
        "Maintenance": [
            st.Page("vues/equipements.py", title="Équipements", icon="🏭"),
            st.Page("vues/tickets.py", title="Interventions et tickets", icon="🎫"),
            st.Page("vues/service_apres_vente.py", title="Service après-vente", icon="🛠️"),
            st.Page("vues/taches.py", title="Tâches", icon="✅"),
        ],
    }
).run()
