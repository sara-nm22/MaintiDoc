"""Registre des tickets de maintenance (SQLite, fichier local non versionné)."""

import json
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path

RACINE_PROJET = Path(__file__).resolve().parents[2]
BASE = RACINE_PROJET / "data" / "processed" / "tickets.db"
EQUIPEMENTS = json.loads((RACINE_PROJET / "data" / "equipements.json").read_text(encoding="utf-8"))
PRIORITES = ("haute", "moyenne", "basse")


def _connecter():
    BASE.parent.mkdir(parents=True, exist_ok=True)
    connexion = sqlite3.connect(BASE)
    connexion.row_factory = sqlite3.Row
    connexion.execute("""
        CREATE TABLE IF NOT EXISTS tickets (
            numero INTEGER PRIMARY KEY AUTOINCREMENT,
            demande_id TEXT NOT NULL UNIQUE,
            equipement TEXT NOT NULL,
            titre TEXT NOT NULL,
            description TEXT NOT NULL,
            priorite TEXT NOT NULL,
            valide_par TEXT NOT NULL,
            cree_le TEXT NOT NULL
        )
    """)
    return connexion


def verifier(ticket, valide_par):
    """Retourne le ticket nettoyé, ou lève ValueError si une information manque."""
    propre = {cle: str(ticket.get(cle) or "").strip() for cle in ("equipement", "titre", "description", "priorite")}
    propre["equipement"] = propre["equipement"].upper()
    if propre["equipement"] not in EQUIPEMENTS:
        raise ValueError(f"Équipement inconnu : {propre['equipement'] or 'non renseigné'}")
    if propre["priorite"] not in PRIORITES:
        raise ValueError(f"Priorité invalide : {propre['priorite']}")
    if not propre["titre"] or not propre["description"]:
        raise ValueError("Le titre et la description sont obligatoires.")
    if not (valide_par or "").strip():
        raise ValueError("Le nom de la personne qui valide est obligatoire.")
    return propre


def creer(demande_id, ticket, valide_par):
    """Enregistre un ticket validé. Une même demande ne crée jamais deux tickets."""
    propre = verifier(ticket, valide_par)
    with closing(_connecter()) as connexion, connexion:
        connexion.execute(
            "INSERT OR IGNORE INTO tickets (demande_id, equipement, titre, description, priorite, valide_par, cree_le) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (demande_id, *propre.values(), valide_par.strip(), datetime.now().isoformat(timespec="seconds")),
        )
        ligne = connexion.execute("SELECT * FROM tickets WHERE demande_id = ?", (demande_id,)).fetchone()
    return dict(ligne)


def lister():
    with closing(_connecter()) as connexion:
        lignes = connexion.execute("SELECT * FROM tickets ORDER BY numero DESC").fetchall()
    return [{k: ligne[k] for k in ligne.keys() if k != "demande_id"} for ligne in lignes]
