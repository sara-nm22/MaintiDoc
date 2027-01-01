# Agents de MaintiDoc : LangChain, LangGraph et MCP (activité 5)

Toutes les commandes se lancent depuis la racine du projet. Les agents utilisent par défaut **Qwen 2.5 3B via Ollama** (sans clé payante). Un autre modèle se choisit avec `MODELE_LLM` dans `.env` à la racine (voir `.env.example`), par exemple `openai:gpt-4o-mini`.

Le dossier `docs/ressources/agents/` contient les notebooks du cours (clé d'API retirée), le support PDF et la photo de l'architecture de la synthèse.

L'installation est décrite dans le [README](../README.md). `qwen2.5:1.5b` sert de « modèle léger » dans la démo `dynamic_model`.

## A — LangChain (`exemples/langchain/`)

| Script | Travail demandé |
|---|---|
| `01_agent_simple.py` | Agent simple avec `create_agent` (sans mémoire : il oublie le prénom). |
| `02_agent_memoire.py` | Mémoire via `InMemorySaver` et `thread_id` (deux fils isolés). |
| `03_agent_tools.py` | Tools personnalisés `@tool` (fiche équipement, prochain entretien). |
| `04_tools_predefinis.py` | Tools prédéfinis : `duckduckgo`, `tavily` (clé requise), `python` (PythonREPLTool). |
| `05_middlewares.py` | `dynamic_model`, `dynamic_prompt`, `tool_errors`, `guardrails` (filtre + PII), `hitl`. |
| `06_chatbot_rag_agentique.py` | Chatbot RAG agentique sur `data/attention.pdf` (E5 + mémoire). |

```powershell
.\.venv\Scripts\python.exe -m exemples.langchain.05_middlewares guardrails
```

## B — LangGraph

- `exemples/langgraph/01_bases_langgraph.py` : état, nœuds, arêtes, routage conditionnel, boucle, agent ReAct avec `ToolNode`, mémoire et streaming (`--sans-llm` pour les trois premiers exemples seulement).
- `src/agents/rag_agentique.py` : chatbot Agentic RAG (agent → recherche → évaluation de la pertinence → reformulation éventuelle → réponse sourcée).
- **LangGraph Studio** :
  ```powershell
  .\.venv\Scripts\langgraph.exe dev
  ```
  Studio s'ouvre sur `https://smith.langchain.com/studio/?baseUrl=http://127.0.0.1:2024` avec les graphes `agentic_rag`, `service_apres_vente` et `ticket_maintenance` (voir `langgraph.json`).
- **Interface** : page **Conversation** de l'application (`vues/conversation.py`).

## C — MCP (`src/serveurs_mcp/`)

1. Serveur MCP avec les tools `consulter_equipement`, `prochain_entretien` et `historique_interventions` (données fictives de `data/interventions.json`), transport streamable-http :
   ```powershell
   .\.venv\Scripts\python.exe -m src.serveurs_mcp.equipements
   ```
2. Test avec l'inspecteur : `npx @modelcontextprotocol/inspector`, transport **Streamable HTTP**, URL `http://127.0.0.1:24000/mcp`, puis *List Tools* et *Run Tool*. Le script `tester_inspecteur.ps1` fait les mêmes appels en mode CLI.
3. Agent LangGraph client MCP en streamable-http, aussi disponible dans la page **Équipements**. `src/agents/client_mcp.py` utilise le `Client` du SDK MCP v2 et convertit chaque tool distant en tool LangChain, comme le dépôt de référence v2 (`langchain-mcp-adapters` exige encore `mcp<2`, incompatible avec LangGraph Studio) :
   ```powershell
   .\.venv\Scripts\python.exe -m src.agents.agent_equipements "Le PX-200 est-il en retard d'entretien ?"
   ```
4. Agent **n8n** : importer `n8n_agent_mcp.json` (Chat Trigger → AI Agent + Ollama Chat Model + Simple Memory + MCP Client Tool en `HTTP Streamable`). Si n8n tourne dans Docker, lancer le serveur avec `$env:MCP_HOTE="0.0.0.0"` : l'URL `http://host.docker.internal:24000/mcp` est déjà configurée. Créer la credential Ollama avec l'URL `http://host.docker.internal:11434`.

## D — Synthèse : service après-vente

Architecture (voir `docs/ressources/agents/architecture_synthese_tableau.jpg`) :

```
START → orchestrateur ─(documentation)→ agent_documentaire ──MCP streamable-http──→ src.serveurs_mcp.rag_sav
             ▲   │                              │                                   └ rag_multimodal → agent RAG
             │   └──(garantie)→ agent_garantie ─┤                                       (passages + figures des manuels)
             │                   └ consulter_garantie (registre en lecture seule)
             └──────────── l'agent rend la main ─┘     orchestrateur → END dès que reponse_finale existe
```

- `data/sav/manuels/` : manuels PX-200 et TX-50 découpés par page ; `data/sav/figures.json` : figures (légende + description) ; `data/sav/photos/` : photo `img_px200_01` et sa description (sortie d'un modèle de vision simulée).
- Les sources et l'extrait exact du manuel sont ajoutés par le programme (`src/agents/sources.py`), pas par le LLM : le technicien peut comparer la réponse au texte d'origine. Si la demande cite un appareil, seul son manuel est consulté.
- Si la réponse reprend une pièce citée par le client mais absente du manuel (« batterie » de la PX-200), le programme la remplace par un refus. Ce contrôle porte sur les mots : il ne détecte pas toutes les erreurs du modèle.
- `data/sav/registre_garantie.json` : registre ouvert en lecture seule (`MappingProxyType`).
- L'orchestrateur classe la demande avec une sortie structurée du LLM ; un routage par mots-clés prend le relais si le modèle échoue.

```powershell
.\.venv\Scripts\python.exe -m src.serveurs_mcp.rag_sav
# dans un second terminal
.\.venv\Scripts\python.exe -m src.agents.service_apres_vente
```

Le second script exécute les deux exemples de l'énoncé et vérifie la catégorie et l'agent attendus. La page **Service après-vente** de l'application utilise le même graphe.

## E — Historique et ticket avec validation humaine

```
START → diagnostiquer ──MCP──→ consulter ──MCP──→ preparer ─(ticket utile)→ validation ─(validé)→ creer → END
                                                      └(inutile)→ END          └(refusé)→ END
```

- `diagnostiquer` explique la photo jointe avec l'outil distant `rag_multimodal` et ses sources (rien à faire sans photo). Il couvre l'exemple de l'énoncé : « Voici une photo du panneau de commande. Que signifie ce voyant orange ? Consulte les dernières interventions et prépare un ticket si nécessaire. »
- `consulter` lit l'historique et le prochain entretien par le serveur MCP. Ces faits sont recopiés tels quels dans le ticket : le LLM ne formule que le problème, le titre et la priorité.
- `validation` utilise `interrupt()` de LangGraph : le graphe s'arrête jusqu'à la décision d'une personne, qui peut corriger le brouillon. Le ticket est signé avec le compte connecté.
- `creer` est le seul nœud qui écrit dans le registre (`data/processed/tickets.db`, non versionné). Une demande ne peut créer qu'un seul ticket.
- Les demandes en attente sont gardées en mémoire : un brouillon non validé est perdu si l'application redémarre.
- En ligne de commande (`python -m src.agents.ticket`), le nom du valideur est saisi librement ; dans l'application, il vient de la connexion.

```powershell
.\.venv\Scripts\python.exe -m src.agents.ticket "La PX-200 fait encore des bourrages papier"
.\.venv\Scripts\python.exe -m src.agents.ticket "Que signifie ce voyant sur img_px200_01 ? Prépare un ticket si nécessaire."
```
