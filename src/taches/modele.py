"""Classification des tâches : chargement du modèle affiné, prédiction et évaluation.

Le modèle doit produire un objet JSON {"categorie", "priorite", "bloquant"} à partir
d'une description de tâche. Les mêmes critères servent avant et après le fine-tuning :
JSON valide, exactitude par champ et correspondance exacte des trois champs.
"""

import json
import os
from pathlib import Path

import torch

RACINE_PROJET = Path(__file__).resolve().parents[2]
DONNEES = RACINE_PROJET / "data" / "taches"
MODELES = RACINE_PROJET / "modeles" / "taches"  # poids non versionnés
BASE = os.getenv("MODELE_BASE", "Qwen/Qwen2.5-1.5B-Instruct")
TRAIN_FILE = DONNEES / "train.jsonl"
VAL_FILE = DONNEES / "validation.jsonl"
ADAPTATEUR = MODELES / "adaptateur"
FUSIONNE = MODELES / "modele_fusionne"
RESULTATS = DONNEES / "resultats"
CLES = ["categorie", "priorite", "bloquant"]
METRIQUES = ["json_valide", *CLES, "exact"]

device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32


def lire_jsonl(chemin):
    with open(chemin, encoding="utf-8") as f:
        return [json.loads(ligne) for ligne in f if ligne.strip()]


def charger_base(source=BASE):
    """Retourne (tokenizer, modèle) depuis le modèle de base ou le modèle fusionné."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(source)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    modele = AutoModelForCausalLM.from_pretrained(source, dtype=dtype).to(device)
    modele.eval()
    return tokenizer, modele


def charger_affine():
    """Retourne (tokenizer, modèle) affiné : base + adaptateur LoRA, sinon modèle fusionné.

    L'adaptateur passe en premier : mêmes scores, mais deux fois moins de données à lire sur le disque.
    """
    if (ADAPTATEUR / "adapter_config.json").exists():
        from peft import PeftModel

        tokenizer, base = charger_base()
        return tokenizer, PeftModel.from_pretrained(base, str(ADAPTATEUR)).eval()
    if (FUSIONNE / "config.json").exists():
        return charger_base(str(FUSIONNE))
    raise FileNotFoundError("Modèle affiné absent. Lance d'abord : python -m src.taches.entrainer_lora")


def classer_tache(modele, tokenizer, description):
    """Classe une tâche avec la consigne d'entraînement ; retourne (objet JSON ou None, texte brut)."""
    consigne = lire_jsonl(TRAIN_FILE)[0]["messages"][0]
    brut = predire(modele, tokenizer, [consigne, {"role": "user", "content": description}])
    return analyser_json(brut), brut


def predire(modele, tokenizer, messages, max_new_tokens=48):
    texte = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    entree = tokenizer(texte, return_tensors="pt", add_special_tokens=False).to(device)
    with torch.no_grad():
        sortie = modele.generate(**entree, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tokenizer.pad_token_id)
    return tokenizer.decode(sortie[0][entree["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def analyser_json(brut):
    """Accepte aussi une réponse entourée de ```json ... ``` ; retourne None si invalide."""
    texte = brut.replace("```json", "").replace("```", "").strip()
    try:
        objet = json.loads(texte)
    except json.JSONDecodeError:
        return None
    return objet if isinstance(objet, dict) else None


def evaluer(modele, tokenizer, exemples, nom):
    totaux = dict.fromkeys(METRIQUES, 0)
    details = []
    for exemple in exemples:
        messages = exemple["messages"]
        attendu = json.loads(messages[-1]["content"])
        brut = predire(modele, tokenizer, messages[:-1])
        prediction = analyser_json(brut)
        bons = {k: prediction is not None and prediction.get(k) == attendu[k] for k in CLES}
        totaux["json_valide"] += prediction is not None
        for k in CLES:
            totaux[k] += bons[k]
        totaux["exact"] += all(bons.values())
        details.append({"tache": messages[1]["content"], "obtenu": brut, "attendu": attendu, "exact": all(bons.values())})

    scores = {k: v / len(exemples) for k, v in totaux.items()}
    print(f"\n=== {nom} ({len(exemples)} exemples) ===")
    for k in METRIQUES:
        print(f"  {k:<12}: {scores[k]:.0%}")
    for d in details:
        if not d["exact"]:
            print(f"  x {d['tache']}\n      obtenu  : {d['obtenu']}\n      attendu : {json.dumps(d['attendu'], ensure_ascii=False)}")

    RESULTATS.mkdir(exist_ok=True)
    fichier = RESULTATS / f"{nom}.json"
    fichier.write_text(json.dumps({"modele": nom, "scores": scores, "details": details}, ensure_ascii=False, indent=2), encoding="utf-8")
    return scores


def comparer(noms):
    """Affiche côte à côte les scores enregistrés dans data/taches/resultats/<nom>.json."""
    scores = {n: json.loads((RESULTATS / f"{n}.json").read_text(encoding="utf-8"))["scores"] for n in noms if (RESULTATS / f"{n}.json").exists()}
    print("\n" + f"{'métrique':<14}" + "".join(f"{n:>16}" for n in scores))
    for k in METRIQUES:
        print(f"{k:<14}" + "".join(f"{s[k]:>16.0%}" for s in scores.values()))
