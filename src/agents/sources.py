"""Sources des réponses documentaires, ajoutées par le programme et non par le LLM.

Un petit modèle oublie parfois ses sources ou en invente. Les références viennent donc
des passages réellement trouvés ; seuls ceux qui ressemblent à la réponse sont gardés.
"""

import re
import unicodedata

ENTETE = re.compile(r"^\W*sources?\b[^\n:]{0,40}:", re.I | re.M)
PASSAGE = re.compile(r"^(\[[^\]\n]+, page \d+\])(.*?)(?=^\[[^\]\n]+, page \d+\]|\Z)", re.M | re.S)
MOTS_COMMUNS_MIN = 3  # en dessous, la réponse ne s'appuie sur aucun passage


def _mots(texte):
    sans_accents = unicodedata.normalize("NFKD", texte.lower()).encode("ascii", "ignore").decode()
    return set(re.findall(r"[a-z0-9]{4,}", sans_accents))


def separer(texte):
    """Retourne (réponse, références) en retirant la liste « Sources : » finale."""
    entetes = list(ENTETE.finditer(texte))
    if not entetes:
        return texte.strip(), []
    debut = entetes[-1].start()
    return texte[:debut].strip(), re.findall(r"\[[^\]\n]+, page \d+\]", texte[debut:])


def choisir(reponse, resultats):
    """Références des passages trouvés qui partagent assez de mots avec la réponse."""
    mots, scores = _mots(reponse), {}
    for reference, contenu in PASSAGE.findall("\n\n".join(resultats)):
        scores[reference] = max(scores.get(reference, 0), len(mots & _mots(contenu)))
    meilleur = max(scores.values(), default=0)
    if meilleur < MOTS_COMMUNS_MIN:
        return []
    return [r for r, s in sorted(scores.items(), key=lambda e: -e[1]) if s >= 0.6 * meilleur]


def ajouter(reponse, references):
    if not references:
        return reponse
    return reponse + "\n\nSources :\n" + "\n".join(f"- {r}" for r in references)
