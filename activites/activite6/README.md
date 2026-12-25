# Activité 6 — Fine-tuning LoRA de Qwen2.5-1.5B-Instruct

Objectif : à partir d'une description de tâche en texte libre, produire un objet JSON `{"categorie", "priorite", "bloquant"}`.

- `data/train.jsonl` (24 exemples) : entraînement.
- `data/validation.jsonl` (7 exemples) : évaluation avant et après le fine-tuning. Ce fichier n'est jamais utilisé pendant l'entraînement.
- `ressources/` : notebooks du cours et présentation.

## Installation

```powershell
.\.venv\Scripts\python.exe -m pip install -r .\activites\activite6\requirements.txt
```

Les scripts fonctionnent sur GPU (bf16) ou sur CPU (float32, plus lent). Pour une petite carte graphique, `$env:MODELE_BASE="Qwen/Qwen2.5-0.5B-Instruct"`.

## Étapes

| Script | Étape |
|---|---|
| `01_evaluer_base.py` | Étape 1 : évaluation du modèle de base → `resultats/base.json` |
| `02_finetuning_lora.py` | Étape 2 : SFT + LoRA (r=16, alpha=32, toutes les couches linéaires, 5 epochs, lr 2e-4) → `sorties/adaptateur/` |
| `03_evaluer_adaptateur.py` | Rechargement de l'adaptateur sur le modèle de base, évaluation → `resultats/lora.json` et comparaison |
| `04_fusionner.py` | Fusion (`merge_and_unload`), sauvegarde dans `sorties/modele_fusionne/`, réévaluation → `resultats/fusionne.json` |

```powershell
cd .\activites\activite6
..\..\.venv\Scripts\python.exe .\01_evaluer_base.py
..\..\.venv\Scripts\python.exe .\02_finetuning_lora.py
..\..\.venv\Scripts\python.exe .\03_evaluer_adaptateur.py
..\..\.venv\Scripts\python.exe .\04_fusionner.py
```

Critères identiques pour tous les modèles : JSON valide, exactitude de chaque champ et correspondance exacte des trois champs. Le format prompt / completion limite la perte d'entraînement à la réponse JSON. Les poids (`sorties/`) ne sont pas versionnés ; les scores sont dans `resultats/`.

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
