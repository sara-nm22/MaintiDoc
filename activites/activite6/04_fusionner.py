"""Étape 2c — Fusion de l'adaptateur LoRA avec le modèle de base et sauvegarde du modèle fusionné.

    .\\.venv\\Scripts\\python.exe .\\activites\\activite6\\04_fusionner.py

Le modèle fusionné se recharge ensuite sans PEFT ; il est réévalué pour vérifier que la
fusion conserve les performances de l'adaptateur.
"""

import gc

from peft import PeftModel

from commun import ADAPTATEUR, FUSIONNE, VAL_FILE, analyser_json, charger_base, comparer, evaluer, lire_jsonl, predire

if __name__ == "__main__":
    tokenizer, base = charger_base()
    fusionne = PeftModel.from_pretrained(base, str(ADAPTATEUR)).merge_and_unload()
    fusionne.save_pretrained(str(FUSIONNE), max_shard_size="2GB")  # fichiers < 4 Go (compatibles FAT32)
    tokenizer.save_pretrained(str(FUSIONNE))
    print(f"Modèle fusionné sauvegardé dans {FUSIONNE}")
    del base, fusionne
    gc.collect()

    tokenizer, modele = charger_base(str(FUSIONNE))
    exemples = lire_jsonl(VAL_FILE)
    evaluer(modele, tokenizer, exemples, "fusionne")
    comparer(["base", "lora", "fusionne"])

    systeme = exemples[0]["messages"][0]["content"]
    tache = "Remplacer la cartouche de toner de l'imprimante PX-200 de l'accueil"
    brut = predire(modele, tokenizer, [{"role": "system", "content": systeme}, {"role": "user", "content": tache}])
    print(f"\nExemple d'utilisation :\n  {tache}\n  -> {brut}")
    print("  JSON exploitable :", analyser_json(brut))
