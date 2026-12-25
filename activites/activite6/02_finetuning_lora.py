"""Étape 2a — Fine-tuning SFT avec LoRA sur train.jsonl, puis sauvegarde de l'adaptateur.

    .\\.venv\\Scripts\\python.exe .\\activites\\activite6\\02_finetuning_lora.py

Seul train.jsonl sert à l'entraînement : validation.jsonl reste réservé à la comparaison
avant / après, pour ne pas sélectionner le modèle sur les données d'évaluation.
Le format prompt / completion fait porter la perte uniquement sur la réponse JSON.
"""

import json

import torch
from datasets import load_dataset
from peft import LoraConfig
from trl import SFTConfig, SFTTrainer

from commun import ADAPTATEUR, DOSSIER, RESULTATS, TRAIN_FILE, charger_base, device, dtype


def vers_prompt_completion(exemple):
    messages = exemple["messages"]
    return {"prompt": messages[:-1], "completion": messages[-1:]}


if __name__ == "__main__":
    tokenizer, modele = charger_base()
    donnees = load_dataset("json", data_files=str(TRAIN_FILE), split="train")
    donnees = donnees.map(vers_prompt_completion, remove_columns=["messages"])

    peft_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules="all-linear",
        task_type="CAUSAL_LM",
    )
    args = SFTConfig(
        output_dir=str(DOSSIER / "sorties" / "checkpoints"),
        num_train_epochs=5,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=2,
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_steps=0.1,  # < 1 : proportion des pas (remplace warmup_ratio dans transformers 5)
        logging_steps=1,
        save_strategy="no",
        bf16=dtype == torch.bfloat16,
        max_length=512,
        seed=42,
        report_to="none",
        use_cpu=device == "cpu",
    )
    trainer = SFTTrainer(model=modele, args=args, train_dataset=donnees, processing_class=tokenizer, peft_config=peft_config)
    trainer.model.print_trainable_parameters()
    trainer.train()

    trainer.save_model(str(ADAPTATEUR))
    tokenizer.save_pretrained(str(ADAPTATEUR))
    RESULTATS.mkdir(exist_ok=True)
    pertes = [{"epoch": h["epoch"], "loss": h["loss"]} for h in trainer.state.log_history if "loss" in h]
    (RESULTATS / "pertes_entrainement.json").write_text(json.dumps(pertes, indent=2), encoding="utf-8")
    print(f"\nAdaptateur LoRA sauvegardé dans {ADAPTATEUR}")
    for fichier in sorted(ADAPTATEUR.iterdir()):
        print(f"  {fichier.name:<32}{fichier.stat().st_size / 1e6:8.2f} Mo")
