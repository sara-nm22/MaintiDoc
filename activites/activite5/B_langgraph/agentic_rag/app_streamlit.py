"""Interface web Streamlit pour le chatbot Agentic RAG LangGraph.

    .\\.venv\\Scripts\\python.exe -m streamlit run .\\activites\\activite5\\B_langgraph\\agentic_rag\\app_streamlit.py
"""

import uuid

import streamlit as st
from langchain.messages import AIMessage, HumanMessage, ToolMessage

from graph import compiler_avec_memoire

st.set_page_config(page_title="MaintiDoc — Agentic RAG", page_icon="🔧")
st.title("MaintiDoc — Chatbot Agentic RAG (LangGraph)")
st.caption("Le graphe décide de chercher, évalue les passages et reformule si nécessaire.")


@st.cache_resource
def charger_graphe():
    return compiler_avec_memoire()


graphe = charger_graphe()

if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
    st.session_state.historique = []

with st.sidebar:
    afficher_etapes = st.toggle("Afficher les étapes du graphe", value=True)
    if st.button("Nouvelle conversation"):
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.historique = []
        st.rerun()

for role, texte in st.session_state.historique:
    st.chat_message(role).markdown(texte)

if question := st.chat_input("Pose une question sur le document…"):
    st.chat_message("user").markdown(question)
    st.session_state.historique.append(("user", question))
    config = {"configurable": {"thread_id": st.session_state.thread_id}}
    reponse = ""

    with st.chat_message("assistant"):
        etapes = st.status("Exécution du graphe…", expanded=afficher_etapes)
        for maj in graphe.stream({"messages": [HumanMessage(question)], "reformulations": 0}, config, stream_mode="updates"):
            for noeud, contenu in maj.items():
                for message in (contenu or {}).get("messages", []):
                    if isinstance(message, AIMessage) and message.tool_calls:
                        etapes.write(f"**{noeud}** → recherche : `{message.tool_calls[0]['args']}`")
                    elif isinstance(message, ToolMessage):
                        etapes.write(f"**{noeud}** → passages trouvés")
                        etapes.code(message.content[:800])
                    elif noeud == "reformuler":
                        etapes.write(f"**{noeud}** → {message.content}")
                    elif isinstance(message, AIMessage):
                        reponse = message.content
        etapes.update(label="Terminé", state="complete", expanded=False)
        st.markdown(reponse or "_Pas de réponse._")
    st.session_state.historique.append(("assistant", reponse))
