"""Fonctions partagées par les scripts de l'Activité 5.

Le modèle par défaut est Qwen 2.5 3B servi par Ollama, comme dans le prototype MaintiDoc.
Pour utiliser un autre fournisseur, définir MODELE_LLM, par exemple :
    MODELE_LLM=openai:gpt-4o-mini   (avec OPENAI_API_KEY dans .env)
"""

import os
from pathlib import Path

from dotenv import load_dotenv

RACINE_ACTIVITE = Path(__file__).resolve().parent
load_dotenv(RACINE_ACTIVITE / ".env", override=False)

MODELE_PAR_DEFAUT = "ollama:qwen2.5:3b"
MODELE_AVANCE_PAR_DEFAUT = "ollama:qwen3:4b"


def creer_llm(nom=None, temperature=0.0):
    """Crée un modèle de chat LangChain à partir d'un identifiant « fournisseur:modèle »."""
    from langchain.chat_models import init_chat_model

    identifiant = nom or os.getenv("MODELE_LLM", MODELE_PAR_DEFAUT)
    fournisseur, _, modele = identifiant.partition(":")
    options = {"temperature": temperature}
    if fournisseur == "ollama":
        options["base_url"] = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")
    return init_chat_model(model=modele, model_provider=fournisseur, **options)


def derniere_reponse(resultat):
    """Retourne le texte du dernier message produit par un agent ou un graphe."""
    return resultat["messages"][-1].content
