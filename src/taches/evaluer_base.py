"""Étape 1 — Évaluation du modèle de base Qwen2.5-1.5B-Instruct sur validation.jsonl.

    .\\.venv\\Scripts\\python.exe -m src.taches.evaluer_base
Résultat de référence enregistré dans data/taches/resultats/base.json.
"""

from src.taches.modele import BASE, VAL_FILE, charger_base, device, evaluer, lire_jsonl

if __name__ == "__main__":
    print(f"Modèle : {BASE} | device : {device}")
    tokenizer, modele = charger_base()
    evaluer(modele, tokenizer, lire_jsonl(VAL_FILE), "base")
