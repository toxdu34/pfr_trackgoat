"""Construction d'un jeu de données YOLO (détection ou segmentation) à partir des sorties de segments SAM 3 (pseudo-étiquettes).

Seule la partie fiable de chaque segment est utilisée : images locales < --first-frames (début de
la minute, avant la dégradation des masques), échantillonnées toutes les --every images, objets de
score >= --min-score dont le centre de boîte se trouve dans l'enveloppe de l'enclos (et non dans la
marge dilatée, qui montre des chèvres des enclos voisins). Les images sont celles des segments
masquées à l'enclos (liens symboliques) ; une seule classe : goat. Avec --seg, les étiquettes sont
des polygones issus des masques SAM (plus grand contour, simplifié).

Plusieurs heures peuvent être combinées avec --source répété "CHUNKS_DIR,SAM_DIR,TRAIN_RANGE,VAL_RANGE,PREFIX"
(plages du type 0-29 ; utiliser "-" pour aucune).

Utilisation : python build_yolo_dataset.py --out work/yolo_ds --seg \
           --source work/chunks_ch1_18h,work/sam3_ch1_18h,0-29,30-33,h18 \
           --source work/chunks_ch1_19h,work/sam3_ch1_19h,0-60,-,h19
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from goat_id.sam3_io import rle_decode  # noqa: E402


def rng(s: str) -> list[int]:
    if s in ("-", ""):
        return []
    a, b = s.split("-")
    return list(range(int(a), int(b) + 1))


def polygon(rle: dict, ow: int, oh: int, eps: float = 1.5) -> list[float] | None:
    m = rle_decode(rle).astype(np.uint8)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return None
    c = max(cs, key=cv2.contourArea)
    if cv2.contourArea(c) < 30:
        return None
    c = cv2.approxPolyDP(c, eps, True).reshape(-1, 2)
    if len(c) < 3:
        return None
    return [v for x, y in c for v in (x / ow, y / oh)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--source", action="append", required=True)
    ap.add_argument("--seg", action="store_true")
    ap.add_argument("--first-frames", type=int, default=150)
    ap.add_argument("--every", type=int, default=10)
    ap.add_argument("--min-score", type=float, default=0.5)
    args = ap.parse_args()
    out = Path(args.out)
    stats = {}
    for src in args.source:
        chunks, sam, tr, va, prefix = src.split(",")
        root = Path(chunks)
        meta = json.loads((root / "meta.json").read_text())
        x0, y0, _, _ = meta["crop_xywh"]
        s = meta["scale"]
        ow, oh = meta["out_size"]
        hull = ((np.array(meta["roi_hull"], np.float64) - [x0, y0]) * s).astype(np.float32).reshape(-1, 1, 2)
        for split, ks in (("train", rng(tr)), ("val", rng(va))):
            (out / "images" / split).mkdir(parents=True, exist_ok=True)
            (out / "labels" / split).mkdir(parents=True, exist_ok=True)
            n_img = n_obj = n_drop = 0
            for k in ks:
                path = Path(sam) / f"chunk_{k:03d}.jsonl"
                if not path.exists():
                    continue
                with path.open() as f:
                    for line in f:
                        r = json.loads(line)
                        if r.get("type") == "header":
                            continue
                        loc = r["frame"]
                        if loc >= args.first_frames or loc % args.every:
                            continue
                        lines = []
                        for o in r["objects"]:
                            bx, by, bw, bh = o["box_xywh"]
                            cx, cy = bx + bw / 2, by + bh / 2
                            inside = cv2.pointPolygonTest(hull, (float(cx * ow), float(cy * oh)), False) >= 0
                            if o["score"] < args.min_score or not inside:
                                n_drop += 1
                                continue
                            if args.seg:
                                poly = polygon(o["mask_rle"], ow, oh) if o.get("mask_rle") else None
                                if poly is None:
                                    n_drop += 1
                                    continue
                                lines.append("0 " + " ".join(f"{v:.5f}" for v in poly))
                            else:
                                lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
                        name = f"{prefix}_c{k:03d}_f{loc:03d}"
                        img = (root / f"chunk_{k:03d}" / f"{loc:05d}.jpg").resolve()
                        link = out / "images" / split / f"{name}.jpg"
                        if not link.exists():
                            link.symlink_to(img)
                        (out / "labels" / split / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
                        n_img += 1
                        n_obj += len(lines)
            stats[f"{prefix}/{split}"] = {"images": n_img, "objects": n_obj, "dropped": n_drop}
    (out / "data.yaml").write_text(f"path: {out.resolve()}\ntrain: images/train\nval: images/val\nnames:\n  0: goat\n")
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
