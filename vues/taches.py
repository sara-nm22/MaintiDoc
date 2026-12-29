"""Page Tâches : classification par le modèle Qwen affiné avec LoRA (src/taches)."""

import json

import streamlit as st

from src.taches.modele import METRIQUES, RESULTATS, charger_affine, classer_tache

NOMS = {"base": "Modèle de base", "lora": "Adaptateur LoRA", "fusionne": "Modèle fusionné"}


@st.cache_resource(show_spinner="Chargement du modèle affiné (environ 2 minutes la première fois)…")
def charger():
    return charger_affine()


st.title("Classification des tâches")
st.caption("Qwen2.5-1.5B-Instruct affiné avec LoRA donne la catégorie, la priorité et le caractère bloquant.")

with st.form("tache"):
    description = st.text_input("Description de la tâche", placeholder="Remplacer le toner de l'imprimante PX-200")
    envoyer = st.form_submit_button("Classer la tâche")

if envoyer and description.strip():
    try:
        tokenizer, modele = charger()
        with st.spinner("Classification…"):
            resultat, brut = classer_tache(modele, tokenizer, description.strip())
        if resultat is None:
            st.warning(f"Le modèle n'a pas produit un JSON valide : {brut}")
        else:
            st.json(resultat)
    except FileNotFoundError as erreur:
        st.error(str(erreur))

with st.expander("Résultats avant et après le fine-tuning"):
    scores = {}
    for nom, titre in NOMS.items():
        fichier = RESULTATS / f"{nom}.json"
        if fichier.exists():
            scores[titre] = json.loads(fichier.read_text(encoding="utf-8"))["scores"]
    st.table([{"Métrique": m, **{titre: f"{s[m]:.0%}" for titre, s in scores.items()}} for m in METRIQUES])
    st.caption("Évaluation sur les 7 exemples de data/taches/validation.jsonl.")
