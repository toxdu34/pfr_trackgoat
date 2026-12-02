"""Planches de référence pour faire correspondre les chèvres annotées (G01..G14) au tableau des chèvres de l'élevage.

Page 1 : consignes + tableau de l'élevage (lot, race, numéro de chèvre, couleur de la sangle du collier, marque de tonte).
Puis une page par chèvre annotée : 12 découpes haute résolution réparties sur l'heure (dans chaque tranche
de 5 minutes, l'image où la boîte de la chèvre est la plus grande), avec des champs vides à remplir. Écrit aussi
un modèle CSV pour la correspondance. Le texte est en français (pour l'équipe).

Utilisation : python make_goat_sheets.py --ann ANN.parquet --frames work/annotated_ch1_18h/frames \
           --xlsx data/Identification-marquages-colliers.xlsx --out results/planches_chevres
"""

from __future__ import annotations

import argparse
from pathlib import Path

import openpyxl
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

PAGE = (2339, 1654)  # A4 paysage à 200 ppp


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    for p in (["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"] if bold else []) + [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", str(Path.home() / ".config/Ultralytics/Arial.ttf")]:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def farm_table(xlsx: Path) -> list[list[str]]:
    ws = openpyxl.load_workbook(xlsx, data_only=True).worksheets[0]
    rows = []
    for r in ws.iter_rows(min_row=2, values_only=True):
        if r[0] is None or r[2] is None:
            continue
        rows.append([str(r[0]), str(r[1]), str(r[2]), str(r[4] or ""), "oui" if r[5] == "Oui" else "non",
                     str(r[7] or ""), str(r[8] or "")])
    return rows


def first_page(rows: list[list[str]]) -> Image.Image:
    im = Image.new("RGB", PAGE, "white")
    d = ImageDraw.Draw(im)
    d.text((80, 60), "Correspondance des chèvres annotées (G01–G14) avec le tableau de l'élevage", font=font(46, True), fill="black")
    lines = [
        "Vidéo : caméra ch1 (fisheye au plafond), 2 juin 2025, 18 h–19 h. Une page par chèvre annotée, 12 vues réparties sur l'heure ;",
        "le cadre jaune indique la chèvre annotée (il peut y avoir des voisines dans l'image).",
        "À faire : pour chaque page, retrouver la chèvre dans le tableau ci-dessous et remplir correspondance_G01-G14.csv",
        "(numéro, lot, et ce qui a permis de la reconnaître : race, couleur du collier, forme de la tonte).",
        "Rappels du tableau : se fier uniquement à la forme de la tonte ; chez les Saanen, la couleur de la forme change parfois (bleu/vert).",
        "Les Saanen sont blanches, les Alpines brunes. Quel lot est dans ce parc ? (la caméra ch2 affiche « lot 1.2 »)",
    ]
    for i, t in enumerate(lines):
        d.text((80, 150 + i * 44), t, font=font(28), fill="black")
    head = ["Lot", "Race", "N° chèvre", "Collier (sangle)", "Accéléro", "Tonte", "Commentaire"]
    xs = [80, 180, 380, 600, 870, 1050, 1300]
    y = 400
    for x, h in zip(xs, head):
        d.text((x, y), h, font=font(26, True), fill="black")
    y += 44
    for i, r in enumerate(rows):
        if i == 14:
            y += 18
        for x, v in zip(xs, r):
            d.text((x, y), v, font=font(25), fill="black")
        y += 38
    return im


def goat_page(goat: str, sel: pd.DataFrame, frames: Path, pad: float) -> Image.Image:
    im = Image.new("RGB", PAGE, "white")
    d = ImageDraw.Draw(im)
    d.text((60, 40), f"{goat}", font=font(64, True), fill="black")
    d.text((300, 52), "N° chèvre : ________   Lot : ___   Race : ________   Collier : ________   Tonte : ________",
           font=font(36), fill="black")
    cols, rows_ = 4, 3
    tw, th = (PAGE[0] - 120) // cols, (PAGE[1] - 170) // rows_
    for i, r in enumerate(sel.itertuples()):
        fr = Image.open(frames / f"f{int(r.frame_index):03d}.jpg")
        W, H = fr.size
        px, py = pad * r.w, pad * r.h
        box = (int(max(0, r.x - px)), int(max(0, r.y - py)), int(min(W, r.x + r.w + px)), int(min(H, r.y + r.h + py)))
        c = fr.crop(box)
        s = min((tw - 16) / c.width, (th - 56) / c.height)
        c = c.resize((int(c.width * s), int(c.height * s)), Image.LANCZOS)
        # entourer la boîte annotée : les découpes avec marge contiennent souvent des chèvres voisines
        dc = ImageDraw.Draw(c)
        bx0, by0 = (r.x - box[0]) * s, (r.y - box[1]) * s
        dc.rectangle([bx0, by0, bx0 + r.w * s, by0 + r.h * s], outline=(255, 210, 0), width=4)
        x0 = 60 + (i % cols) * tw
        y0 = 140 + (i // cols) * th
        im.paste(c, (x0 + (tw - c.width) // 2, y0 + 8))
        t = pd.Timestamp(r.datetime).strftime("%H:%M:%S")
        d.text((x0 + 8, y0 + th - 46), f"{t}  (minute {int(r.frame_index)})", font=font(26), fill="black")
    return im


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ann", required=True)
    ap.add_argument("--frames", required=True)
    ap.add_argument("--xlsx", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pad", type=float, default=0.35)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(args.ann)
    df["area"] = df.w * df.h
    df["bin"] = df.frame_index // 5
    pages = [first_page(farm_table(Path(args.xlsx)))]
    for goat, g in df.groupby("goat_id", sort=True):
        sel = g.loc[g.groupby("bin").area.idxmax()].sort_values("frame_index")
        pages.append(goat_page(goat, sel, Path(args.frames), args.pad))
    for i, p in enumerate(pages):
        p.save(out / f"page_{i:02d}.jpg", quality=88)
    pages[0].save(out / "planches_chevres_G01-G14.pdf", save_all=True, append_images=pages[1:], resolution=200)
    pd.DataFrame({"chevre_annotee": sorted(df.goat_id.unique()), "numero_chevre": "", "lot": "", "race": "",
                  "collier": "", "tonte": "", "certitude (sure/probable/incertaine)": "", "remarque": ""}) \
        .to_csv(out / "correspondance_G01-G14.csv", index=False)
    print(f"{len(pages)} pages -> {out}")


if __name__ == "__main__":
    main()
