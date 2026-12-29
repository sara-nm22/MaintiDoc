"""Crée les manuels PDF des appareils à partir des textes de data/sav/sources.

    .\\.venv\\Scripts\\python.exe -m src.sav.creer_manuels

Chaque section « ## Page N — titre » devient une page. Les figures sont insérées comme de
vraies images, avec leur légende juste en dessous : l'indexation les extrait ensuite du PDF.
Le numéro N est imprimé en bas de page et enregistré comme étiquette de page du PDF.
"""

import io
import math
import re
from pathlib import Path

import pymupdf
from PIL import Image, ImageDraw

SAV = Path(__file__).resolve().parents[2] / "data" / "sav"
SOURCES = SAV / "sources"
MANUELS = SAV / "manuels"

ECRAN, ENCRE, GRIS, PEAU = "#cddcc8", "#1a1a1a", "#9aa3ad", "#e0ac86"


def toile(largeur=480, hauteur=360, fond=ECRAN):
    image = Image.new("RGB", (largeur, hauteur), fond)
    return image, ImageDraw.Draw(image)


def cartouche():
    image, d = toile()
    d.rectangle((90, 90, 230, 270), fill=ENCRE)
    d.polygon([(330, 90), (290, 190), (370, 190)], fill=ENCRE)
    d.ellipse((288, 160, 372, 244), fill=ENCRE)
    return image


def bourrage():
    image, d = toile()
    d.rectangle((110, 60, 260, 300), outline=ENCRE, width=12)
    for y in (120, 165, 210):
        d.line((140, y, 230, y), fill=ENCRE, width=8)
    d.arc((250, 100, 400, 260), 200, 90, fill=ENCRE, width=14)
    d.polygon([(330, 225), (330, 285), (285, 255)], fill=ENCRE)
    return image


def bac_vide():
    image, d = toile()
    d.line([(90, 130), (90, 260), (390, 260), (390, 130)], fill=ENCRE, width=16, joint="curve")
    d.line((150, 215, 330, 215), fill=ENCRE, width=6)
    return image


def cle():
    image, d = toile()
    d.line((180, 240, 320, 120), fill=ENCRE, width=40)
    d.ellipse((290, 60, 390, 160), fill=ENCRE)
    d.polygon([(340, 110), (420, 60), (400, 30)], fill=ECRAN)
    d.ellipse((120, 200, 220, 300), fill=ENCRE)
    d.ellipse((150, 230, 190, 270), fill=ECRAN)
    return image


def wifi_barre():
    image, d = toile()
    for rayon in (150, 105, 60):
        d.arc((240 - rayon, 250 - rayon, 240 + rayon, 250 + rayon), 225, 315, fill=ENCRE, width=18)
    d.ellipse((222, 232, 258, 268), fill=ENCRE)
    d.line((120, 80, 360, 300), fill=ENCRE, width=14)
    return image


def feuille_coincee():
    image, d = toile(640, 420, "white")
    d.rounded_rectangle((120, 220, 520, 390), 18, fill="#59626d")
    d.rectangle((190, 215, 450, 240), fill="#20252b")
    d.polygon([(215, 228), (425, 228), (440, 70), (200, 70)], fill="#f7f7f2", outline=ENCRE)
    for x, sens in ((195, 1), (445, -1)):
        d.ellipse((x - 38, 95, x + 38, 165), fill=PEAU, outline=ENCRE)
        d.line((x, 130, x - sens * 120, 200), fill=PEAU, width=40)
        d.line((x, 118, x + sens * 45, 118), fill=PEAU, width=16)
    d.line((320, 60, 320, 20), fill="#c0392b", width=10)
    d.polygon([(300, 28), (340, 28), (320, 2)], fill="#c0392b")
    return image


def nettoyage_vitre():
    image, d = toile(640, 420, "white")
    d.rounded_rectangle((70, 130, 570, 380), 16, fill="#59626d")
    d.rectangle((110, 165, 530, 345), fill="#bfe3f2", outline=ENCRE, width=3)
    points = [(330 + 85 * math.cos(a / 20 * math.tau) * (1 + 0.12 * (a % 2)), 250 + 50 * math.sin(a / 20 * math.tau) * (1 + 0.12 * (a % 2))) for a in range(20)]
    d.polygon(points, fill="#f4d35e", outline=ENCRE)
    d.line((350, 240, 520, 60), fill=PEAU, width=46)
    d.ellipse((315, 205, 395, 275), fill=PEAU, outline=ENCRE)
    d.arc((170, 200, 300, 300), 90, 270, fill="#2e86ab", width=6)
    return image


# (manuel, page) -> images et légendes placées sous le texte de la page
FIGURES = {
    ("px200_manuel", 13): [
        (cartouche, "Figure 3a : cartouche avec goutte, toner bas"),
        (bourrage, "Figure 3b : feuille avec flèche courbée, bourrage papier"),
        (bac_vide, "Figure 3c : bac vide, papier absent"),
        (cle, "Figure 3d : clé, erreur matérielle"),
        (wifi_barre, "Figure 3e : Wi-Fi barré, réseau déconnecté"),
    ],
    ("px200_manuel", 18): [(feuille_coincee, "Figure 5 : retrait d'une feuille coincée")],
    ("tx50_manuel", 9): [(nettoyage_vitre, "Figure 2 : nettoyage de la vitre du TX-50")],
}


def ecrire(page, zone, texte, taille, police="helv"):
    if page.insert_textbox(zone, texte, fontsize=taille, fontname=police, lineheight=1.35) < 0:
        raise ValueError(f"Texte trop long pour sa zone : {texte[:60]}")


def inserer_figures(page, figures, haut):
    colonnes = 1 if len(figures) == 1 else 2
    largeur = 300 if colonnes == 1 else 190
    for i, (dessiner, legende) in enumerate(figures):
        image = dessiner()
        tampon = io.BytesIO()
        image.save(tampon, "PNG")
        hauteur = largeur * image.height / image.width
        x = 60 + (i % colonnes) * 245
        y = haut + (i // colonnes) * (hauteur + 48)
        page.insert_image(pymupdf.Rect(x, y, x + largeur, y + hauteur), stream=tampon.getvalue())
        ecrire(page, pymupdf.Rect(x, y + hauteur + 4, x + 230, y + hauteur + 40), legende, 9, "heit")


def creer_manuel(source):
    texte = source.read_text(encoding="utf-8").replace("’", "'")
    titre = re.match(r"# (.+)", texte)[1].replace("—", "-")
    pdf = pymupdf.open()
    etiquettes = []
    for numero, intitule, corps in re.findall(r"^## Page (\d+) — (.+?)\n(.*?)(?=^## |\Z)", texte, flags=re.M | re.S):
        page = pdf.new_page()  # A4
        ecrire(page, pymupdf.Rect(60, 36, 535, 56), titre, 9)
        ecrire(page, pymupdf.Rect(60, 70, 535, 105), intitule, 17, "hebo")
        ecrire(page, pymupdf.Rect(60, 115, 535, 290), corps.strip(), 11)
        inserer_figures(page, FIGURES.get((source.stem, int(numero)), []), 215)
        ecrire(page, pymupdf.Rect(280, 800, 340, 820), numero, 9)
        etiquettes.append({"startpage": page.number, "prefix": "", "style": "D", "firstpagenum": int(numero)})
    pdf.set_page_labels(etiquettes)
    pdf.set_metadata({"title": titre})
    MANUELS.mkdir(parents=True, exist_ok=True)
    sortie = MANUELS / f"{source.stem}.pdf"
    pdf.save(sortie, garbage=4, deflate=True)
    return sortie, len(pdf)


if __name__ == "__main__":
    for source in sorted(SOURCES.glob("*.md")):
        chemin, pages = creer_manuel(source)
        print(f"{chemin.name} : {pages} pages")
