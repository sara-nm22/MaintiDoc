"""Sources et extraits des réponses documentaires, ajoutés par le programme et non par le LLM.

Un petit modèle oublie parfois ses sources ou déduit des faits absents du manuel. Chaque
réponse est donc suivie des extraits copiés mot pour mot, pour que le technicien compare.
"""

import re
import textwrap
import unicodedata

ENTETE = re.compile(r"^\W*sources?\b[^\n:]{0,40}:", re.I | re.M)
PASSAGE = re.compile(r"^(\[[^\]\n]+, page \d+\]) ?(.*?)(?=^\[[^\]\n]+, page \d+\]|\Z)", re.M | re.S)
MOTS_COMMUNS_MIN = 3  # en dessous, la réponse ne s'appuie sur aucun passage
TAILLE_EXTRAIT = 600
NOM = re.compile(r"\b(?:le|la|les|un|une|des|du|de|mon|ma|mes|ce|cet|cette|ces)\s+([^\W\d_]{4,})|\b[ld]['’]([^\W\d_]{4,})", re.I)
GENERIQUES = {"photo", "image", "appareil", "machine", "etape", "etapes", "procedure", "probleme", "signification", "panne", "manuel"}


def _mots(texte):
    sans_accents = unicodedata.normalize("NFKD", texte.lower()).encode("ascii", "ignore").decode()
    return set(re.findall(r"[a-z0-9]{4,}", sans_accents))


def _proches(mots, textes):
    """Textes qui partagent le plus de mots, avec leur score, dans l'ordre d'origine."""
    scores = [len(mots & _mots(t)) for t in textes]
    meilleur = max(scores, default=0)
    return [(t, s) for t, s in zip(textes, scores) if s and s >= 0.6 * meilleur]


def absents(question, reponse, manuel):
    """Noms de la question repris dans la réponse alors que le manuel n'en parle pas (« batterie » pour une imprimante)."""
    connus, repris = ({m[:5] for m in _mots(t)} for t in (manuel, reponse))
    noms = dict.fromkeys(a or b for a, b in NOM.findall(question))
    racines = {nom: next(iter(_mots(nom)), "")[:5] for nom in noms if not _mots(nom) & GENERIQUES}
    return [nom for nom, racine in racines.items() if racine and racine in repris and racine not in connus]


def sans_sources(reponse):
    """Retire la liste « Sources : » que le LLM aurait écrite lui-même."""
    entetes = list(ENTETE.finditer(reponse))
    return reponse[: entetes[-1].start()].strip() if entetes else reponse.strip()


def choisir(reponse, resultats):
    """Passages trouvés qui partagent assez de mots avec la réponse : {référence: contenu}."""
    passages = dict(PASSAGE.findall("\n\n".join(resultats)))
    retenus = _proches(_mots(reponse), list(passages.values()))
    if max((s for _, s in retenus), default=0) < MOTS_COMMUNS_MIN:
        return {}
    textes = {t for t, _ in retenus}
    return {r: t for r, t in passages.items() if t in textes}


def extrait(demande, contenu):
    """Lignes du manuel les plus proches de la demande (et non de la réponse), sans les modifier."""
    _titre, _, corps = contenu.strip().partition("\n")
    lignes = [ligne.strip() for ligne in (corps or contenu).splitlines() if ligne.strip()]
    gardees = [ligne for ligne, _ in _proches(_mots(demande), lignes)] or lignes
    return textwrap.shorten(" ".join(gardees), TAILLE_EXTRAIT, placeholder=" […]")


def ajouter(reponse, demande, resultats):
    """Réponse suivie de ses sources et de l'extrait exact de chacune."""
    reponse = sans_sources(reponse)
    passages = choisir(reponse, resultats)
    if not passages:
        return reponse
    return reponse + "\n\nSources (extraits exacts) :\n" + "\n".join(f"- {r} « {extrait(demande, t)} »" for r, t in passages.items())
