"""Remplace les cadres « Figure à insérer » du deck par les vrais PNG de reports/figures.
Usage (depuis le dossier project) :  python presentations/insert_figures.py
Prérequis : pip install python-pptx"""
import os
from pptx import Presentation

SRC, OUT, FIG = "presentations/presentation.pptx", "presentations/presentation_final.pptx", "reports/figures"
prs, manquantes = Presentation(SRC), []
for slide in prs.slides:
    for sh in list(slide.shapes):
        if not sh.name.startswith("FIG:"):
            continue
        f = os.path.join(FIG, sh.name[4:])
        if not os.path.exists(f):
            manquantes.append(sh.name[4:])
            continue
        l, t, w, h = sh.left, sh.top, sh.width, sh.height
        pic = slide.shapes.add_picture(f, l, t, height=h)
        if pic.width > w:
            r = w / pic.width
            pic.width, pic.height = w, int(pic.height * r)
        pic.left, pic.top = l + (w - pic.width) // 2, t + (h - pic.height) // 2
        sh._element.getparent().remove(sh._element)
prs.save(OUT)
print("Enregistré :", OUT)
if manquantes:
    print("Figures introuvables (cadre laissé) :", ", ".join(manquantes))
