"""Mosaïques de gros plans de chaque chèvre annotée (pour lire la couleur du collier, le boîtier d'accéléromètre et la marque tondue).

Pour chaque chèvre, les N images où la boîte est la plus grande (bien visible), découpées au plus près
dans les images annotées en pleine résolution ; deux chèvres par image de sortie.

Utilisation : python goat_closeups.py --ann ANN.parquet --frames work/annotated_ch1_18h/frames --out results/closeups [--n 6]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ann", required=True)
    ap.add_argument("--frames", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--pad", type=float, default=0.08)
    ap.add_argument("--tile", type=int, default=420)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(args.ann)
    df["area"] = df.w * df.h
    goats = sorted(df.goat_id.unique())
    try:
        f = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 26)
    except OSError:
        f = ImageFont.load_default()
    T = args.tile
    for gi in range(0, len(goats), 2):
        pair = goats[gi:gi + 2]
        canvas = Image.new("RGB", (args.n * T, len(pair) * (T + 40)), "white")
        d = ImageDraw.Draw(canvas)
        for row, g in enumerate(pair):
            sel = df[df.goat_id == g].sort_values("area", ascending=False)
            # répartir les choix dans le temps : au plus une image par fenêtre de 4 minutes
            picks, used = [], set()
            for r in sel.itertuples():
                if r.frame_index // 4 in used:
                    continue
                used.add(r.frame_index // 4)
                picks.append(r)
                if len(picks) == args.n:
                    break
            y0 = row * (T + 40)
            d.text((8, y0 + 4), g, font=f, fill="black")
            for i, r in enumerate(sorted(picks, key=lambda r: r.frame_index)):
                fr = Image.open(Path(args.frames) / f"f{int(r.frame_index):03d}.jpg")
                px, py = args.pad * r.w, args.pad * r.h
                c = fr.crop((int(max(0, r.x - px)), int(max(0, r.y - py)),
                             int(min(fr.width, r.x + r.w + px)), int(min(fr.height, r.y + r.h + py))))
                s = min(T / c.width, T / c.height)
                c = c.resize((int(c.width * s), int(c.height * s)), Image.LANCZOS)
                canvas.paste(c, (i * T + (T - c.width) // 2, y0 + 36 + (T - c.height) // 2))
                d.text((i * T + 120, y0 + 6), f"min {int(r.frame_index)}", font=f, fill=(90, 90, 90))
        canvas.save(out / f"closeup_{'_'.join(pair)}.jpg", quality=90)
    print("terminé", out)


if __name__ == "__main__":
    main()
