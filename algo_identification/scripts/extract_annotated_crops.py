"""Découpe les chèvres annotées (G01..G14) dans les images annotées.

Entrée : parquet d'annotations (une ligne par chèvre et par image annotée : video, frame_index,
         video_frame, t_s, datetime, goat_id, x, y, w, h en pixels) et la vidéo associée.
Sortie : <out>/frames/f{frame_index:03d}.jpg      images annotées complètes
         <out>/crops/{goat_id}/f{frame_index:03d}.jpg  découpes avec marge
         <out>/crops.csv                          une ligne par découpe (avec boîte et instant)

Utilisation : python scripts/extract_annotated_crops.py --ann ANN.parquet --video VIDEO.mp4 --out OUT [--pad 0.15]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ann", required=True)
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pad", type=float, default=0.15)
    args = ap.parse_args()

    df = pd.read_parquet(args.ann)
    out = Path(args.out)
    (out / "frames").mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"impossible d'ouvrir {args.video}")
    rows = []
    for (fi, vf), g in df.groupby(["frame_index", "video_frame"], sort=True):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(vf))
        ok, im = cap.read()
        if not ok:
            print(f"image {vf} illisible, ignorée")
            continue
        cv2.imwrite(str(out / "frames" / f"f{fi:03d}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 95])
        H, W = im.shape[:2]
        for r in g.itertuples():
            px, py = args.pad * r.w, args.pad * r.h
            x0, y0 = int(max(0, r.x - px)), int(max(0, r.y - py))
            x1, y1 = int(min(W, r.x + r.w + px)), int(min(H, r.y + r.h + py))
            d = out / "crops" / r.goat_id
            d.mkdir(parents=True, exist_ok=True)
            path = d / f"f{fi:03d}.jpg"
            cv2.imwrite(str(path), im[y0:y1, x0:x1], [cv2.IMWRITE_JPEG_QUALITY, 95])
            rows.append({"goat_id": r.goat_id, "frame_index": fi, "video_frame": vf, "t_s": r.t_s,
                         "datetime": r.datetime, "x": r.x, "y": r.y, "w": r.w, "h": r.h,
                         "crop": str(path.relative_to(out))})
    cap.release()
    pd.DataFrame(rows).to_csv(out / "crops.csv", index=False)
    print(f"{len(rows)} découpes issues de {df.frame_index.nunique()} images -> {out}")


if __name__ == "__main__":
    main()
