"""Page Conversation : chatbot Agentic RAG (src/agents/rag_agentique.py) sur le PDF de démonstration."""

import uuid

import streamlit as st
from langchain.messages import AIMessage, HumanMessage, ToolMessage

from src.agents.rag_agentique import compiler_avec_memoire

st.title("Conversation documentaire")
st.caption("Document : attention.pdf. L’assistant recherche les passages utiles, les évalue et reformule la demande si nécessaire.")


@st.cache_resource
def charger_graphe_conversation():
    return compiler_avec_memoire()


graphe = charger_graphe_conversation()

if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
    st.session_state.historique = []

with st.sidebar:
    afficher_etapes = st.toggle("Afficher les étapes de recherche", value=True)
    if st.button("Nouvelle conversation", icon=":material/add_comment:", width="stretch"):
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.historique = []
        st.rerun()

AVATARS = {"user": ":material/person:", "assistant": ":material/build:"}

for role, texte in st.session_state.historique:
    st.chat_message(role, avatar=AVATARS[role]).markdown(texte)

if question := st.chat_input("Posez une question sur le document…"):
    st.chat_message("user", avatar=AVATARS["user"]).markdown(question)
    st.session_state.historique.append(("user", question))
    config = {"configurable": {"thread_id": st.session_state.thread_id}}
    reponse = ""

    with st.chat_message("assistant", avatar=AVATARS["assistant"]):
        etapes = st.status("Recherche en cours…", expanded=afficher_etapes)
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
        etapes.update(label="Étapes de recherche", state="complete", expanded=False)
        st.markdown(reponse or "_Pas de réponse._")
    st.session_state.historique.append(("assistant", reponse))
