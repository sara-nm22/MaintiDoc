# MaintiDoc

Application d’aide à la maintenance réalisée par Sara Naim à l’EMSI. MaintiDoc réunit dans une seule interface Streamlit la recherche dans des documents, des agents de maintenance et la classification des tâches.

| Page | Rôle | Code |
|---|---|---|
| Questions sur un PDF | Indexer le texte, les tableaux et les images d’un PDF, poser une question et voir les sources | `vues/documents.py`, `src/documents/` |
| Conversation | Chatbot Agentic RAG (LangGraph) sur le document de démonstration | `src/agents/rag_agentique.py` |
| Équipements | Agent qui consulte les fiches et les entretiens par un serveur MCP | `src/agents/agent_equipements.py` |
| Tickets | Photo expliquée avec ses sources, historique des interventions par MCP et ticket créé après validation humaine, en une seule demande | `src/agents/ticket.py` |
| Service après-vente | Orchestrateur, agent documentaire multimodal et agent garantie | `src/agents/service_apres_vente.py` |
| Tâches | Catégorie, priorité et caractère bloquant d’une tâche, avec Qwen affiné par LoRA | `src/taches/` |

## Aperçu

### Vidéo de démonstration

[![Aperçu animé de la démonstration](docs/demonstration/apercu.gif)](docs/demonstration/demonstration_finale.mp4)

**[▶ Voir la vidéo complète (2 min 18)](docs/demonstration/demonstration_finale.mp4)**. L’aperçu ci-dessus est accéléré deux fois. Les attentes sont raccourcies et signalées à l’écran.

![Bilan des 12 tests filmés](docs/captures/bilan_tests.png)

### Captures

**Photo, historique et ticket en une seule demande.** Le voyant est expliqué avec l’extrait exact du manuel. Le ticket n’est créé qu’après validation humaine. La description de la photo d’exemple est préparée à l’avance.

![Photo expliquée avec l’extrait du manuel et l’historique](docs/captures/ticket_photo.png)

![Ticket créé après validation, signé par la personne connectée](docs/captures/ticket_valide.png)

| Questions sur un PDF | Conversation (Agentic RAG) |
|---|---|
| ![Réponse sur un PDF](docs/captures/pdf.png) | ![Conversation documentaire](docs/captures/conversation.png) |

| Équipements (MCP) | Tâches (LoRA) |
|---|---|
| ![Prochain entretien d’un équipement](docs/captures/equipements.png) | ![Classement d’une tâche et scores](docs/captures/taches.png) |

| Service après-vente : garantie | Service après-vente : refus d’inventer |
|---|---|
| ![Vérification de garantie](docs/captures/sav_garantie.png) | ![Pièce absente du manuel](docs/captures/sav_refus.png) |

| Telegram : questions | Telegram : brouillon de ticket |
|---|---|
| ![Questions posées au bot](docs/captures/telegram_questions.png) | ![Brouillon refusé avec les boutons](docs/captures/telegram_ticket.png) |

## Organisation

```
app.py                 point d’entrée unique (navigation)
demarrer.ps1           démarre les serveurs MCP et l’application
vues/                  une page Streamlit par fonction, logos dans ressources/
.streamlit/            thème et réglages de l’interface
src/                   extraction, indexation et recherche dans les PDF
src/documents/         extraction et index PGVector de tout PDF importé
src/agents/            agents LangChain et LangGraph, client MCP
src/serveurs_mcp/      serveurs MCP des équipements et du SAV, agent n8n
src/securite/          comptes locaux et vérification des mots de passe
src/messagerie/        bot Telegram
src/tickets/           registre SQLite des tickets validés
src/taches/            fine-tuning LoRA, évaluation et classification
data/                  documents, fiches d’équipement, données SAV et tâches
exemples/              démonstrations pas à pas de LangChain et LangGraph
docs/                  documentation des agents et du fine-tuning, supports de cours
modeles/               poids entraînés (non versionnés)
```

## Recherche documentaire

- PyMuPDF extrait le texte des pages. LlamaIndex le découpe en passages.
- Pour un PDF importé, un lecteur LlamaIndex (`src/documents/extraction.py`) extrait aussi les tableaux, dont les lignes et colonnes sont reconstruites avec la position des mots, et les images avec leur légende.
- E5 multilingue encode les textes, les lignes du tableau de démonstration et une description de figure en vecteurs de 384 valeurs.
- PostgreSQL avec pgvector stocke les passages et leurs métadonnées. CLIP utilise une table distincte pour les vecteurs de figures de 512 valeurs.
- Streamlit permet de charger un PDF, de l’indexer et de consulter les sources. Qwen 2.5 1.5B, exécuté avec Ollama, génère une réponse à partir des extraits. LangChain expose les outils documentaires et visuels, avec un routage de secours en Python.

## Installation sous Windows

Prérequis : Python 3.11, Docker Desktop avec moteur démarré et Ollama. Ouvrir PowerShell à la racine du projet.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### PostgreSQL et pgvector

Pour une première installation, choisir un mot de passe PostgreSQL quand PowerShell le demande. Exécuter ces commandes dans le même terminal.

```powershell
$env:POSTGRES_PASSWORD = Read-Host "Mot de passe PostgreSQL"
docker run -d --name maintidoc-db -e POSTGRES_DB=maintidoc -e POSTGRES_USER=maintidoc -e POSTGRES_PASSWORD -p 127.0.0.1:5433:5432 -v maintidoc_pgdata:/var/lib/postgresql/data pgvector/pgvector:pg17
Remove-Item Env:POSTGRES_PASSWORD
```

Si le conteneur existe déjà et est arrêté, utiliser `docker start maintidoc-db`. Attendre le message `accepting connections` avant d’activer l’extension.

```powershell
docker exec maintidoc-db pg_isready -U maintidoc -d maintidoc
docker exec maintidoc-db psql -U maintidoc -d maintidoc -v ON_ERROR_STOP=1 -c "CREATE EXTENSION IF NOT EXISTS vector;"
```

### Ollama

Démarrer Ollama depuis le menu Démarrer ou lancer `ollama serve` dans un terminal si le serveur est arrêté. Le laisser disponible sur le port 11434 et télécharger les modèles dans un autre terminal.

`qwen2.5:1.5b` sert à la page Questions sur un PDF, `qwen2.5:3b` aux agents.

```powershell
ollama pull qwen2.5:1.5b
ollama pull qwen2.5:3b
```

Pour utiliser un autre modèle avec les agents, copier `.env.example` en `.env` et modifier `MODELE_LLM`.

### Construire l’index du document de démonstration

Si le port 5433 est déjà utilisé, créer le conteneur sur un autre port et définir `$env:MAINTIDOC_DB_PORT` avant de lancer l’application.

Placer le PDF de démonstration [Attention Is All You Need](https://arxiv.org/pdf/1706.03762) dans `data/attention.pdf`. Les scripts d’extraction ciblent la mise en page de l’exemplaire utilisé en cours.

```powershell
.\.venv\Scripts\python.exe .\src\enregistrer_pages.py
.\.venv\Scripts\python.exe .\src\decouper_textes.py
.\.venv\Scripts\python.exe .\src\extraire_tableau.py
.\.venv\Scripts\python.exe .\src\generer_embeddings.py
.\.venv\Scripts\python.exe .\src\importer_embeddings.py
.\.venv\Scripts\python.exe .\src\extraire_schema.py
.\.venv\Scripts\python.exe .\src\indexer_figure.py
```

### Entraîner le modèle de classification

La page Tâches a besoin de l’adaptateur LoRA, à entraîner une fois (environ 40 minutes sur CPU).

```powershell
.\.venv\Scripts\python.exe -m src.taches.entrainer_lora
```

### Créer un compte

L’application demande une connexion. Créer au moins un compte ; la même commande change le mot de passe d’un compte existant.

```powershell
.\.venv\Scripts\python.exe -m src.securite.comptes
```

## Lancer l’application

```powershell
powershell -ExecutionPolicy Bypass -File .\demarrer.ps1
```

Le script démarre les deux serveurs MCP et l’application, puis arrête les serveurs quand on quitte avec Ctrl+C. PostgreSQL n’est nécessaire que pour la page Questions sur un PDF.

Le premier lancement des encodeurs télécharge les modèles. Les scripts d’import demandent le mot de passe PostgreSQL choisi à la création du conteneur. Dans la page Questions sur un PDF, saisir le même mot de passe.

## Bot Telegram

Le bot donne accès aux mêmes agents depuis un téléphone, tant que le PC et l’application sont allumés.

1. Dans Telegram, ouvrir **@BotFather**, envoyer `/newbot` et suivre les étapes.
2. Copier `.env.example` en `.env` et y coller la clé dans `TELEGRAM_TOKEN`. Ne jamais partager cette clé.
3. Relancer `demarrer.ps1`, puis écrire au bot : il répond avec l’identifiant Telegram de la personne.
4. Mettre cet identifiant dans `.env`, par exemple `TELEGRAM_UTILISATEURS=123456789:Sara`, puis relancer.

| Message | Effet |
|---|---|
| Une question | Service après-vente : manuels ou garantie |
| `/equipement` + question | Fiches, entretiens et historique |
| `/ticket` + problème | Brouillon avec les boutons **Valider** et **Refuser** |

Seules les personnes listées sont acceptées, en conversation privée. Les messages passent par les serveurs de Telegram. Le bot ne lit pas encore les photos.

## Sécurité

- Aucune page n’est accessible sans connexion, et chaque ticket est signé avec le compte connecté.
- Les mots de passe ne sont pas enregistrés : `data/processed/comptes.db` (non versionné) contient seulement leur empreinte scrypt avec un sel par compte.
- Cinq erreurs de suite bloquent le compte cinq minutes.
- L’application et les serveurs MCP n’écoutent que sur ce PC (`127.0.0.1`).
- Limites : tous les comptes ont les mêmes droits, recharger la page demande une nouvelle connexion, et les serveurs MCP n’ont pas leur propre authentification.

## Démonstration et résultats

| Demande | Résultat observé |
|---|---|
| Affiche-moi le schéma de l’architecture du Transformer. | Figure 1, page 3, retrouvée avec CLIP via le routage Python. |
| Combien de têtes d’attention le Transformer de base utilise-t-il ? | 8 têtes, document de démo, page 5. |
| Selon le Tableau 2, quel est le score BLEU anglais-français du modèle de base ? | 38,1, document de démo, page 8. |
| Dans un PDF importé, poser une question sur un libellé précis entre guillemets. | Sur le rapport PlantScan, le libellé « Stockage local » a permis de retrouver AsyncStorage à la 18e page du PDF. |

Pour tester un autre document, sélectionner un PDF autorisé, cliquer sur **Indexer le PDF**, puis poser une question sur son contenu. Retirer le PDF sélectionné pour revenir à la démo.

## Limites observées

L’import prend en charge le texte sélectionnable, les tableaux délimités par des traits et les images. Un tableau sans aucun trait, un PDF scanné et un schéma vectoriel sans légende ne sont pas reconnus. Les images sont décrites par leur légende et le texte qui les cite, pas encore par un modèle de vision. Des colonnes très serrées peuvent être réunies, comme le coût d’entraînement du Tableau 2. Dans le mode démonstration (sans PDF importé), la figure, sa description et les deux lignes du Tableau 2 ont été préparées spécialement. La question sur le nombre de têtes utilise une règle propre à cette démo. Le seuil de similarité de 0,78 est provisoire. Le routage de secours a fonctionné lors de la démo, tandis que le choix autonome par Qwen reste à valider. Les extraits affichés permettent de vérifier les réponses générées.

## Documentation détaillée

- [Agents : LangChain, LangGraph et MCP](docs/agents.md) (activité 5)
- [Classification des tâches : fine-tuning LoRA](docs/finetuning.md) (activité 6)
