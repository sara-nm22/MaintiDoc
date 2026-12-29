# Classification des tâches : fine-tuning LoRA de Qwen2.5-1.5B-Instruct (activité 6)

Objectif : à partir d'une description de tâche en texte libre, produire un objet JSON `{"categorie", "priorite", "bloquant"}`.

- `data/taches/train.jsonl` (24 exemples) : entraînement.
- `data/taches/validation.jsonl` (7 exemples) : évaluation avant et après le fine-tuning. Ce fichier n'est jamais utilisé pendant l'entraînement.
- `docs/ressources/finetuning/` : notebooks du cours et présentation.

## Exécution

L'installation est décrite dans le [README](../README.md). La page **Tâches** de l'application charge le modèle de base avec l'adaptateur LoRA, ou le modèle fusionné si l'adaptateur est absent. Le premier chargement prend environ 2 minutes sur CPU.

Les scripts fonctionnent sur GPU (bf16) ou sur CPU (float32, plus lent). Pour une petite carte graphique, `$env:MODELE_BASE="Qwen/Qwen2.5-0.5B-Instruct"`.

## Étapes

| Script | Étape |
|---|---|
| `src/taches/evaluer_base.py` | Étape 1 : évaluation du modèle de base → `data/taches/resultats/base.json` |
| `src/taches/entrainer_lora.py` | Étape 2 : SFT + LoRA (r=16, alpha=32, toutes les couches linéaires, 5 epochs, lr 2e-4) → `modeles/taches/adaptateur/` |
| `src/taches/evaluer_adaptateur.py` | Rechargement de l'adaptateur sur le modèle de base, évaluation → `data/taches/resultats/lora.json` et comparaison |
| `src/taches/fusionner.py` | Fusion (`merge_and_unload`), sauvegarde dans `modeles/taches/modele_fusionne/`, réévaluation → `data/taches/resultats/fusionne.json` |

```powershell
.\.venv\Scripts\python.exe -m src.taches.evaluer_base
.\.venv\Scripts\python.exe -m src.taches.entrainer_lora
.\.venv\Scripts\python.exe -m src.taches.evaluer_adaptateur
.\.venv\Scripts\python.exe -m src.taches.fusionner
```

Critères identiques pour tous les modèles : JSON valide, exactitude de chaque champ et correspondance exacte des trois champs. Le format prompt / completion limite la perte d'entraînement à la réponse JSON. Les poids (`modeles/taches/`) ne sont pas versionnés ; les scores sont dans `data/taches/resultats/`.

## Résultats obtenus (CPU, 5 epochs, 15 pas, environ 40 min)

Perte d'entraînement : 0,61 → 0,04. Évaluation sur les 7 exemples de `validation.jsonl` :

| Métrique | Base | LoRA | Fusionné |
|---|---|---|---|
| JSON valide | 71 % | 100 % | 100 % |
| Catégorie | 43 % | 86 % | 86 % |
| Priorité | 29 % | 71 % | 71 % |
| Bloquant | 57 % | 86 % | 86 % |
| Correspondance exacte | 14 % | 57 % | 57 % |

Le modèle de base entoure souvent sa réponse de ```` ```json ```` et ajoute des champs (`description`). Après fine-tuning, il produit toujours le format attendu. Les erreurs restantes portent surtout sur la priorité. La question hors sujet sur le restaurant est classée `reunion` au lieu de `autre`. Le modèle fusionné obtient les mêmes scores que l'adaptateur. Avec 7 exemples de validation, chaque exemple pèse environ 14 points.

Le modèle fusionné est enregistré en fichiers de 2 Go maximum (`max_shard_size`), car un fichier unique de 6 Go dépasse la limite de 4 Go des disques FAT32.
