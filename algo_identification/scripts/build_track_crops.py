"""Découpe des vignettes de chèvres étiquetées dans la vidéo pleine résolution, le long des pistes SAM 3.

Les étiquettes viennent de sam3_eval_chunks.py (kept_labels.csv : chunk, obj_id, goat) : un objet
SAM qui porte la même chèvre annotée aux deux extrémités d'un segment d'une minute est étiqueté
avec cette chèvre pour toutes les images du segment. Les découpes sont prises toutes les --every
images (5 = une par seconde à 5 i/s), dans la vidéo pleine résolution, la boîte SAM étant
reportée en pixels de l'image complète.

Sorties : <out>/box/{goat}/cKKK_fNNN.jpg    découpe de boîte avec marge (arrière-plan conservé)
          <out>/masked/{goat}/cKKK_fNNN.jpg même découpe, pixels hors du masque SAM mis en gris
          <out>/crops.csv

Utilisation : python build_track_crops.py --video V_5x.mp4 --chunks work/chunks_ch1_18h --sam work/sam3_ch1_18h \
           --labels results/sam3_eval/kept_labels.csv --out work/track_crops_ch1_18h [--every 5]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from goat_id.sam3_io import rle_decode  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--chunks", required=True)
    ap.add_argument("--sam", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--every", type=int, default=5)
    ap.add_argument("--pad", type=float, default=0.15)
    args = ap.parse_args()
    meta = json.loads((Path(args.chunks) / "meta.json").read_text())
    x0, y0, _, _ = meta["crop_xywh"]
    ow, oh = meta["out_size"]
    s = meta["scale"]
    step = meta["step"]
    lab = pd.read_csv(args.labels)
    want = defaultdict(dict)  # chunk -> obj_id -> goat
    for r in lab.itertuples():
        want[int(r.chunk)][int(r.obj_id)] = r.goat
    # (image globale) -> liste de (chunk, local, obj, goat, box, rle)
    todo = defaultdict(list)
    for k, objs in want.items():
        path = Path(args.sam) / f"chunk_{k:03d}.jsonl"
        with path.open() as f:
            for line in f:
                r = json.loads(line)
                if r.get("type") == "header" or r["frame"] % args.every:
                    continue
                if r["frame"] == step:      # dernière image du segment = première image du suivant
                    continue
                for o in r["objects"]:
                    if o["obj_id"] in objs:
                        todo[k * step + r["frame"]].append((k, r["frame"], o["obj_id"], objs[o["obj_id"]],
                                                            o["box_xywh"], o.get("mask_rle")))
    out = Path(args.out)
    rows = []
    cap = cv2.VideoCapture(args.video)
    last = max(todo) if todo else -1
    H = W = None
    for fi in range(last + 1):
        ok, im = cap.read()
        if not ok:
            break
        if fi not in todo:
            continue
        H, W = im.shape[:2]
        for k, loc, obj, goat, box, rle in todo[fi]:
            bx, by, bw, bh = box
            fx, fy, fw, fh = x0 + bx * ow / s, y0 + by * oh / s, bw * ow / s, bh * oh / s
            px, py = args.pad * fw, args.pad * fh
            a0, b0 = int(max(0, fx - px)), int(max(0, fy - py))
            a1, b1 = int(min(W, fx + fw + px)), int(min(H, fy + fh + py))
            if a1 - a0 < 16 or b1 - b0 < 16:
                continue
            crop = im[b0:b1, a0:a1]
            name = f"c{k:03d}_f{loc:03d}.jpg"
            (out / "box" / goat).mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out / "box" / goat / name), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
            if rle is not None:
                m = rle_decode(rle).astype(np.uint8)              # résolution de l'image du segment
                full = np.zeros((H, W), np.uint8)
                ch_w, ch_h = int(round(ow / s)), int(round(oh / s))
                full[y0:y0 + ch_h, x0:x0 + ch_w] = cv2.resize(m, (ch_w, ch_h), interpolation=cv2.INTER_NEAREST)[: H - y0, : W - x0]
                mm = full[b0:b1, a0:a1, None] > 0
                masked = np.where(mm, crop, 127).astype(np.uint8)
                (out / "masked" / goat).mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(out / "masked" / goat / name), masked, [cv2.IMWRITE_JPEG_QUALITY, 92])
            rows.append({"goat_id": goat, "chunk": k, "local_frame": loc, "video_frame": fi,
                         "t_s": fi / 5.0, "box_full": [round(v, 1) for v in (fx, fy, fw, fh)],
                         "crop": f"box/{goat}/{name}", "masked": f"masked/{goat}/{name}" if rle is not None else ""})
        if fi % 3000 == 0:
            print(f"image {fi}/{last}, {len(rows)} découpes", flush=True)
    pd.DataFrame(rows).to_csv(out / "crops.csv", index=False)
    print(f"terminé : {len(rows)} découpes pour {lab.goat.nunique()} chèvres issues de {lab.chunk.nunique()} segments")


if __name__ == "__main__":
    main()
