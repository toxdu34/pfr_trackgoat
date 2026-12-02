"""Découpe une vidéo en segments JPEG d'une minute pour SAM 3, en ne gardant que le parc.

Région du parc = enveloppe convexe de toutes les boîtes annotées, dilatée de --margin pixels. Les pixels
extérieurs sont mis à noir (masque les chèvres des parcs voisins). Les images sont rognées à la boîte
englobante de la région puis redimensionnées pour que le grand côté vaille --long-side.

Le segment k contient les images vidéo [k*step, (k+1)*step] incluses ; deux segments consécutifs partagent donc
une image (utilisée pour relier les pistes) et, avec la vidéo 5x et step=300, les deux extrémités de chaque
segment sont des images annotées.

Sorties : <out>/chunk_XXX/NNNNN.jpg, <out>/meta.json, <out>/roi_check.jpg

Utilisation : python prepare_chunks.py --video V_5x.mp4 --ann ANN.parquet --out OUT [--step 300]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--ann", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--step", type=int, default=300)
    ap.add_argument("--margin", type=int, default=60)
    ap.add_argument("--long-side", type=int, default=1008)
    ap.add_argument("--max-chunks", type=int, default=0, help="0 = tous")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(args.video)
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    df = pd.read_parquet(args.ann)
    x, y, w, h = (df[c].to_numpy(dtype=float) for c in ("x", "y", "w", "h"))
    pts = np.concatenate([np.stack(p, 1) for p in ((x, y), (x + w, y), (x, y + h), (x + w, y + h))])
    hull = cv2.convexHull(pts.astype(np.float32)).astype(np.int32)
    mask = np.zeros((H, W), np.uint8)
    cv2.fillPoly(mask, [hull], 255)
    if args.margin > 0:
        k = 2 * args.margin + 1
        mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    x0, y0, bw, bh = cv2.boundingRect(mask)
    scale = args.long_side / max(bw, bh)
    out_w, out_h = int(round(bw * scale)), int(round(bh * scale))

    n_chunks = (n - 1 + args.step - 1) // args.step
    if args.max_chunks:
        n_chunks = min(n_chunks, args.max_chunks)
    chunks = [(k, k * args.step, min((k + 1) * args.step, n - 1)) for k in range(n_chunks)]
    meta = {"video": args.video, "frame_size": [W, H], "n_frames": n, "step": args.step,
            "crop_xywh": [int(x0), int(y0), int(bw), int(bh)], "scale": scale, "out_size": [out_w, out_h],
            "roi_hull": hull.reshape(-1, 2).tolist(), "margin": args.margin,
            "chunks": [{"k": k, "first": a, "last": b, "dir": f"chunk_{k:03d}"} for k, a, b in chunks]}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))

    # contrôle visuel de la région sur la première image
    ok, im = cap.read()
    chk = im.copy()
    chk[mask == 0] = (chk[mask == 0] * 0.3).astype(np.uint8)
    cv2.polylines(chk, [hull], True, (0, 255, 255), 4)
    cv2.imwrite(str(out / "roi_check.jpg"), cv2.resize(chk, (W // 2, H // 2)), [cv2.IMWRITE_JPEG_QUALITY, 85])
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    last_needed = chunks[-1][2]
    m3 = mask[y0:y0 + bh, x0:x0 + bw, None] > 0
    t0 = time.time()
    for fi in range(last_needed + 1):
        ok, im = cap.read()
        if not ok:
            print(f"arrêt à l'image {fi}")
            break
        crop = np.where(m3, im[y0:y0 + bh, x0:x0 + bw], 0).astype(np.uint8)
        crop = cv2.resize(crop, (out_w, out_h), interpolation=cv2.INTER_AREA)
        for k, a, b in chunks:
            if a <= fi <= b:
                d = out / f"chunk_{k:03d}"
                d.mkdir(exist_ok=True)
                cv2.imwrite(str(d / f"{fi - a:05d}.jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
        if fi % 1500 == 0:
            print(f"image {fi}/{last_needed}  {time.time() - t0:.0f} s", flush=True)
    print(f"terminé : {len(chunks)} segments, découpe {bw}x{bh} -> {out_w}x{out_h}, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
