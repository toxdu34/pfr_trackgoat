"""Exécute un modèle YOLO entraîné (détection ou segmentation) + BoT-SORT sur des segments consécutifs ; enregistre des fichiers JSONL par segment.

Le suiveur tourne en continu sur les segments choisis (les identifiants de piste sont globaux), et les sorties sont écrites
par segment avec la même disposition que sam3_track_chunks.py (boîtes normalisées à l'image du segment ; masques en RLE
lorsque le modèle est un modèle de segmentation), afin que sam3_eval_chunks.py et e2e_identify.py puissent les utiliser.
Les segments sont reliés par identifiant de piste identique.

Utilisation : python yolo_track_chunks.py --chunks work/chunks_ch1_18h --weights best.pt --out work/yolo_ch1_18h --range 40-59
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from goat_id.sam3_io import rle_encode  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--range", default="40-59")
    ap.add_argument("--tracker", default="botsort.yaml")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=1024)
    args = ap.parse_args()
    from ultralytics import YOLO

    root, out = Path(args.chunks), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((root / "meta.json").read_text())
    a, b = (int(v) for v in args.range.split("-"))
    chunks = [c for c in meta["chunks"] if a <= c["k"] <= b]
    model = YOLO(args.weights)
    save_masks = model.task == "segment"
    per_chunk: dict[int, dict[int, list[dict]]] = {c["k"]: {} for c in chunks}
    n_frames = {c["k"]: len(list((root / c["dir"]).glob("*.jpg"))) for c in chunks}
    t0, n = time.time(), 0
    for ci, c in enumerate(chunks):
        frames = sorted((root / c["dir"]).glob("*.jpg"))
        last_shared = ci + 1 < len(chunks)   # dernière image d'un segment = première image du suivant
        for loc, fp in enumerate(frames):
            if last_shared and loc == len(frames) - 1:
                continue
            im = cv2.imread(str(fp))
            h, w = im.shape[:2]
            r = model.track(im, persist=True, tracker=args.tracker, conf=args.conf, imgsz=args.imgsz, verbose=False)[0]
            n += 1
            objs = []
            if r.boxes is not None and r.boxes.id is not None:
                xyxy = r.boxes.xyxy.cpu().numpy()
                ids = r.boxes.id.cpu().numpy().astype(int)
                conf = r.boxes.conf.cpu().numpy()
                polys = r.masks.xy if (save_masks and r.masks is not None) else None
                for i in range(len(ids)):
                    o = {"obj_id": int(ids[i]), "score": float(conf[i]),
                         "box_xywh": [float(xyxy[i, 0] / w), float(xyxy[i, 1] / h),
                                      float((xyxy[i, 2] - xyxy[i, 0]) / w), float((xyxy[i, 3] - xyxy[i, 1]) / h)]}
                    if save_masks:
                        m = np.zeros((h, w), np.uint8)
                        if polys is not None and len(polys[i]) >= 3:
                            cv2.fillPoly(m, [polys[i].astype(np.int32)], 1)
                        o["mask_area"] = int(m.sum())
                        o["mask_rle"] = rle_encode(m)
                    objs.append(o)
            per_chunk[c["k"]][loc] = objs
            if loc == 0 and ci > 0:
                prev = chunks[ci - 1]["k"]
                per_chunk[prev][n_frames[prev] - 1] = objs
    dt = time.time() - t0
    for c in chunks:
        with (out / f"chunk_{c['k']:03d}.jsonl").open("w") as f:
            f.write(json.dumps({"type": "header", "video_fps": 5.0, "chunk": c["k"], "first": c["first"],
                                "last": c["last"], "tracker": args.tracker, "weights": args.weights}) + "\n")
            for loc in sorted(per_chunk[c["k"]]):
                f.write(json.dumps({"frame": loc, "objects": per_chunk[c["k"]][loc]}) + "\n")
    print(json.dumps({"frames": n, "seconds": round(dt, 1), "fps": round(n / dt, 1), "masks": save_masks}))


if __name__ == "__main__":
    main()
