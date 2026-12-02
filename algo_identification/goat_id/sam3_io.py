"""Lecture des sorties vidéo de SAM 3 et stockage compact.

Le prédicteur vidéo de SAM 3 (facebookresearch/sam3, `propagate_in_video`) produit,
pour chaque indice d'image, un dict contenant :
    out_obj_ids      int   (K,)
    out_probs        float (K,)
    out_boxes_xywh   float (K, 4), normalisées par la largeur/hauteur de la vidéo
    out_binary_masks bool  (K, H, W)
    frame_stats      facultatif
SAM 3 rend les masques sans chevauchement avant de les renvoyer ; le contact
entre deux chèvres doit donc être jugé à partir des boîtes ou de l'adjacence
des masques, pas de l'IoU des masques.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np

from .tracks import TrackTable


def rle_encode(mask: np.ndarray) -> dict:
    """RLE non compressé de style COCO (ordre colonne, les comptes commencent par des zéros)."""
    m = np.asarray(mask, dtype=np.uint8)
    h, w = m.shape
    flat = m.ravel(order="F")
    if flat.size == 0:
        return {"size": [h, w], "counts": []}
    change = np.flatnonzero(np.diff(flat)) + 1
    bounds = np.concatenate([[0], change, [flat.size]])
    counts = np.diff(bounds).tolist()
    if flat[0] == 1:
        counts = [0] + counts
    return {"size": [int(h), int(w)], "counts": [int(c) for c in counts]}


def rle_decode(rle: dict) -> np.ndarray:
    h, w = rle["size"]
    flat = np.zeros(h * w, dtype=bool)
    pos, val = 0, False
    for c in rle["counts"]:
        if val:
            flat[pos:pos + c] = True
        pos += c
        val = not val
    return flat.reshape((h, w), order="F")


def _frame_objects(out: dict, with_masks: bool) -> list[dict]:
    ids = np.asarray(out["out_obj_ids"]).reshape(-1)
    probs = np.asarray(out["out_probs"]).reshape(-1)
    boxes = np.asarray(out["out_boxes_xywh"]).reshape(-1, 4)
    masks = out.get("out_binary_masks")
    objs = []
    for k, obj_id in enumerate(ids.tolist()):
        rec = {"obj_id": int(obj_id), "score": float(probs[k]),
               "box_xywh": [float(v) for v in boxes[k]]}
        if masks is not None:
            m = np.asarray(masks[k])
            rec["mask_area"] = int(m.sum())
            if with_masks:
                rec["mask_rle"] = rle_encode(m)
        objs.append(rec)
    return objs


def save_sam3_jsonl(path: str | Path, outputs_per_frame: dict, video_fps: float,
                    with_masks: bool = True, meta: dict | None = None) -> None:
    """Une ligne JSON par image. La première ligne est un en-tête contenant les métadonnées."""
    path = Path(path)
    with path.open("w", encoding="utf-8") as f:
        header = {"type": "header", "video_fps": video_fps, **(meta or {})}
        f.write(json.dumps(header) + "\n")
        for frame in sorted(outputs_per_frame):
            objs = _frame_objects(outputs_per_frame[frame], with_masks)
            f.write(json.dumps({"frame": int(frame), "objects": objs}) + "\n")


def load_sam3_jsonl(path: str | Path) -> tuple[dict, dict]:
    """Renvoie (en-tête, outputs_per_frame) avec les noms de clés de SAM 3 (sans masques)."""
    header, frames = {}, {}
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            if rec.get("type") == "header":
                header = rec
                continue
            objs = rec["objects"]
            frames[rec["frame"]] = {
                "out_obj_ids": np.array([o["obj_id"] for o in objs], dtype=np.int64),
                "out_probs": np.array([o["score"] for o in objs], dtype=np.float64),
                "out_boxes_xywh": np.array([o["box_xywh"] for o in objs], dtype=np.float64).reshape(-1, 4),
                "mask_area": np.array([o.get("mask_area", -1) for o in objs], dtype=np.int64),
            }
    return header, frames


def table_from_sam3(outputs_per_frame: dict, video_fps: float, step_hz: float,
                    min_score: float = 0.0) -> TrackTable:
    """Sous-échantillonne les sorties image par image de SAM 3 à `step_hz` et construit une TrackTable.

    Les objets dont le masque est vide (quand les masques ou leurs aires sont
    présents) ou dont le score est inférieur à `min_score` sont écartés.
    """
    frames: Iterable[int] = sorted(outputs_per_frame)
    frames = list(frames)
    table = TrackTable(step_hz=step_hz)
    if not frames:
        return table
    stride = max(1, int(round(video_fps / step_hz)))
    first = frames[0]
    for fr in frames:
        if (fr - first) % stride:
            continue
        out = outputs_per_frame[fr]
        ids = np.asarray(out["out_obj_ids"]).reshape(-1)
        probs = np.asarray(out["out_probs"]).reshape(-1)
        boxes = np.asarray(out["out_boxes_xywh"]).reshape(-1, 4)
        keep = probs >= min_score
        if "out_binary_masks" in out and out["out_binary_masks"] is not None and len(ids):
            m = np.asarray(out["out_binary_masks"])
            keep &= m.reshape(len(ids), -1).any(axis=1)
        elif "mask_area" in out:
            area = np.asarray(out["mask_area"])
            keep &= area != 0
        table.append(ids[keep], boxes[keep], probs[keep], frame=fr)
    return table
