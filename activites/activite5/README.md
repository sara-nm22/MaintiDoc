# Activité 5 — Agentic AI : LangChain, LangGraph et MCP

Tous les scripts utilisent par défaut **Qwen 2.5 3B via Ollama** (comme le prototype MaintiDoc, sans clé payante). Un autre modèle se choisit avec `MODELE_LLM` dans `activites/activite5/.env` (voir `.env.example`), par exemple `openai:gpt-4o-mini`.

Le dossier `ressources/` contient les notebooks du cours (clé d'API retirée), le support PDF et la photo de l'architecture de la synthèse.

## Installation

Depuis la racine du projet, avec le `.venv` de MaintiDoc :

```powershell
.\.venv\Scripts\python.exe -m pip install -r .\activites\activite5\requirements.txt
ollama pull qwen2.5:3b
ollama pull qwen2.5:1.5b
```

`qwen2.5:1.5b` sert de « modèle léger » dans la démo `dynamic_model`.

## A — LangChain (`A_langchain/`)

| Script | Travail demandé |
|---|---|
| `01_agent_simple.py` | Agent simple avec `create_agent` (sans mémoire : il oublie le prénom). |
| `02_agent_memoire.py` | Mémoire via `InMemorySaver` et `thread_id` (deux fils isolés). |
| `03_agent_tools.py` | Tools personnalisés `@tool` (fiche équipement, prochain entretien). |
| `04_tools_predefinis.py` | Tools prédéfinis : `duckduckgo`, `tavily` (clé requise), `python` (PythonREPLTool). |
| `05_middlewares.py` | `dynamic_model`, `dynamic_prompt`, `tool_errors`, `guardrails` (filtre + PII), `hitl`. |
| `06_chatbot_rag_agentique.py` | Chatbot RAG agentique sur `data/attention.pdf` (E5 + mémoire). |

```powershell
.\.venv\Scripts\python.exe .\activites\activite5\A_langchain\05_middlewares.py guardrails
```

## B — LangGraph (`B_langgraph/`)

- `01_bases_langgraph.py` : état, nœuds, arêtes, routage conditionnel, boucle, agent ReAct avec `ToolNode`, mémoire et streaming (`--sans-llm` pour les trois premiers exemples seulement).
- `agentic_rag/graph.py` : chatbot Agentic RAG (agent → recherche → évaluation de la pertinence → reformulation éventuelle → réponse sourcée).
- **LangGraph Studio** :
  ```powershell
  cd .\activites\activite5\B_langgraph\agentic_rag
  ..\..\..\..\.venv\Scripts\langgraph.exe dev
  ```
  Studio s'ouvre sur `https://smith.langchain.com/studio/?baseUrl=http://127.0.0.1:2024` avec le graphe `agentic_rag`.
- **Interface Streamlit** :
  ```powershell
  .\.venv\Scripts\python.exe -m streamlit run .\activites\activite5\B_langgraph\agentic_rag\app_streamlit.py
  ```

## C — MCP (`C_mcp/`)

1. Serveur MCP avec deux tools (`consulter_equipement`, `prochain_entretien`), transport streamable-http :
   ```powershell
   .\.venv\Scripts\python.exe .\activites\activite5\C_mcp\mcp_server.py
   ```
2. Test avec l'inspecteur : `npx @modelcontextprotocol/inspector`, transport **Streamable HTTP**, URL `http://127.0.0.1:24000/mcp`, puis *List Tools* et *Run Tool*. Le script `tester_inspecteur.ps1` fait les mêmes appels en mode CLI.
3. Agent LangGraph client MCP en streamable-http. `client_mcp.py` utilise le `Client` du SDK MCP v2 et convertit chaque tool distant en tool LangChain, comme le dépôt de référence v2 (`langchain-mcp-adapters` exige encore `mcp<2`, incompatible avec LangGraph Studio) :
   ```powershell
   .\.venv\Scripts\python.exe .\activites\activite5\C_mcp\agent_mcp.py "Le PX-200 est-il en retard d'entretien ?"
   ```
4. Agent **n8n** : importer `n8n_agent_mcp.json` (Chat Trigger → AI Agent + Ollama Chat Model + Simple Memory + MCP Client Tool en `HTTP Streamable`). Si n8n tourne dans Docker, lancer le serveur avec `$env:MCP_HOTE="0.0.0.0"` : l'URL `http://host.docker.internal:24000/mcp` est déjà configurée. Créer la credential Ollama avec l'URL `http://host.docker.internal:11434`.

## D — Synthèse : service après-vente (`D_synthese/`)

Architecture (voir `ressources/architecture_synthese_tableau.jpg`) :

```
START → orchestrateur ─(documentation)→ agent_documentaire ──MCP streamable-http──→ serveur_mcp_rag.py
             ▲   │                              │                                   └ rag_multimodal → agent RAG
             │   └──(garantie)→ agent_garantie ─┤                                       (passages + figures des manuels)
             │                   └ consulter_garantie (registre en lecture seule)
             └──────────── l'agent rend la main ─┘     orchestrateur → END dès que reponse_finale existe
```

- `donnees/manuels/` : manuels PX-200 et TX-50 découpés par page ; `donnees/figures.json` : figures (légende + description) ; `donnees/photos/` : photo `img_px200_01` et sa description (sortie d'un modèle de vision simulée).
- `donnees/registre_garantie.json` : registre ouvert en lecture seule (`MappingProxyType`).
- L'orchestrateur classe la demande avec une sortie structurée du LLM ; un routage par mots-clés prend le relais si le modèle échoue.

```powershell
.\.venv\Scripts\python.exe .\activites\activite5\D_synthese\serveur_mcp_rag.py
# dans un second terminal
.\.venv\Scripts\python.exe .\activites\activite5\D_synthese\orchestrateur.py
```

Le second script exécute les deux exemples de l'énoncé et vérifie la catégorie et l'agent attendus. Le graphe `service_apres_vente` est aussi ouvrable dans LangGraph Studio depuis `D_synthese/` (`langgraph dev`).
