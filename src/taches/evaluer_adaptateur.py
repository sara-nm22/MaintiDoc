"""Étape 2b — Rechargement de l'adaptateur LoRA sur le modèle de base, évaluation et comparaison.

    .\\.venv\\Scripts\\python.exe -m src.taches.evaluer_adaptateur
"""

from peft import PeftModel

from src.taches.modele import ADAPTATEUR, VAL_FILE, charger_base, comparer, evaluer, lire_jsonl

if __name__ == "__main__":
    tokenizer, base = charger_base()
    modele = PeftModel.from_pretrained(base, str(ADAPTATEUR))
    modele.eval()
    print(f"Adaptateur rechargé depuis {ADAPTATEUR}")

    evaluer(modele, tokenizer, lire_jsonl(VAL_FILE), "lora")
    comparer(["base", "lora"])
