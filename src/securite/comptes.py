"""Comptes locaux de MaintiDoc (SQLite, fichier non versionné).

Le mot de passe n'est jamais enregistré : seule son empreinte scrypt, avec un sel propre
à chaque compte, est conservée. Cinq échecs de suite bloquent le compte cinq minutes.

Créer un compte ou changer son mot de passe :
    .\\.venv\\Scripts\\python.exe -m src.securite.comptes
"""

import getpass
import hashlib
import hmac
import os
import sqlite3
import time
from contextlib import closing
from pathlib import Path

BASE = Path(__file__).resolve().parents[2] / "data" / "processed" / "comptes.db"
LONGUEUR_MINIMALE = 8
ECHECS_MAX = 5
DUREE_BLOCAGE = 300  # secondes


def _connecter():
    BASE.parent.mkdir(parents=True, exist_ok=True)
    connexion = sqlite3.connect(BASE)
    connexion.row_factory = sqlite3.Row
    connexion.execute("""
        CREATE TABLE IF NOT EXISTS comptes (
            nom TEXT PRIMARY KEY COLLATE NOCASE,
            sel BLOB NOT NULL,
            empreinte BLOB NOT NULL,
            echecs INTEGER NOT NULL DEFAULT 0,
            bloque_jusqua REAL NOT NULL DEFAULT 0
        )
    """)
    return connexion


def _empreinte(mot_de_passe, sel):
    return hashlib.scrypt(mot_de_passe.encode("utf-8"), salt=sel, n=2**14, r=8, p=1)


def existe_un_compte():
    with closing(_connecter()) as connexion:
        return connexion.execute("SELECT 1 FROM comptes LIMIT 1").fetchone() is not None


def enregistrer(nom, mot_de_passe):
    """Crée le compte, ou remplace son mot de passe s'il existe déjà."""
    nom = nom.strip()
    if not nom:
        raise ValueError("Le nom est obligatoire.")
    if len(mot_de_passe) < LONGUEUR_MINIMALE:
        raise ValueError(f"Le mot de passe doit contenir au moins {LONGUEUR_MINIMALE} caractères.")
    sel = os.urandom(16)
    with closing(_connecter()) as connexion, connexion:
        connexion.execute(
            "INSERT INTO comptes (nom, sel, empreinte) VALUES (?, ?, ?) "
            "ON CONFLICT(nom) DO UPDATE SET sel = excluded.sel, empreinte = excluded.empreinte, echecs = 0, bloque_jusqua = 0",
            (nom, sel, _empreinte(mot_de_passe, sel)),
        )


def authentifier(nom, mot_de_passe):
    """Retourne le nom du compte, ou lève ValueError sans dire si le nom existe."""
    with closing(_connecter()) as connexion, connexion:
        compte = connexion.execute("SELECT * FROM comptes WHERE nom = ?", (nom.strip(),)).fetchone()
        calculee = _empreinte(mot_de_passe, compte["sel"] if compte else b"compte-inexistant")
        if compte and compte["bloque_jusqua"] <= time.time():
            if hmac.compare_digest(calculee, compte["empreinte"]):
                connexion.execute("UPDATE comptes SET echecs = 0, bloque_jusqua = 0 WHERE nom = ?", (compte["nom"],))
                return compte["nom"]
            echecs = compte["echecs"] + 1
            bloque = echecs >= ECHECS_MAX
            connexion.execute(
                "UPDATE comptes SET echecs = ?, bloque_jusqua = ? WHERE nom = ?",
                (0 if bloque else echecs, time.time() + DUREE_BLOCAGE if bloque else 0, compte["nom"]),
            )
    raise ValueError("Connexion refusée. Après 5 erreurs, le compte est bloqué 5 minutes.")


def main():
    nom = input("Nom du compte : ")
    mot_de_passe = getpass.getpass(f"Mot de passe ({LONGUEUR_MINIMALE} caractères minimum, rien ne s'affiche) : ")
    if mot_de_passe != getpass.getpass("Même mot de passe : "):
        raise SystemExit("Les deux mots de passe sont différents. Rien n'a été enregistré.")
    try:
        enregistrer(nom, mot_de_passe)
    except ValueError as erreur:
        raise SystemExit(str(erreur))
    print(f"Compte « {nom.strip()} » enregistré.")


if __name__ == "__main__":
    main()
