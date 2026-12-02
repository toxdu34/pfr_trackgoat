"""Pré-annotation d'images à annoter sur une heure non annotée : boîtes proposées, identités laissées vides.

Pour chaque heure (--hour CHUNKS,PISTES,VIDEO,TAG,DEBUT) :
1. pistes (YOLO-seg de préférence) filtrées selon le préréglage du traqueur, classifieur toutes les --classify-every s,
   HMM avant-arrière : une identité prédite par piste et par pas ;
2. aux images choisies (une toutes les --every-min minutes), les boîtes sont écrites au format de l'annotation
   existante (une ligne par boîte, pixels de l'image 2592×1944 de la vidéo 5×), avec goat_id vide.

Deux dossiers en sortie :
- a_annoter/ : boites_a_completer.csv et les images avec les boîtes numérotées, sans identité. C'est ce que reçoivent
  les annotateurs : s'ils voyaient les identités prédites, le jeu de test risquerait de recopier le système.
- interne/ : predictions.csv (identité prédite et probabilité par boîte) et les images avec les identités prédites,
  pour comparer après coup. À ne pas transmettre aux annotateurs.

Utilisation : python prelabel_frames.py --hour work/chunks_ch1_19h,work/yoloseg_ch1_19h,V19_5x.mp4,19h,2025-06-02T19:00:00 \
           [--hour ...] --weights work/selftrain_r1/miewid_selftrain_masked.pt --ref-ann ANN_18h.parquet --out OUT
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from goat_id import AssignParams, Evidence, classifier_loglr, identify  # noqa: E402
from e2e_identify import add_track_args, classify_all, load_tracks, prepare_tracks, to_full  # noqa: E402

GOATS = [f"G{i:02d}" for i in range(1, 15)]


def time_columns(ref: pd.DataFrame) -> tuple[float, float, pd.Timedelta]:
    """Relations entre colonnes de l'annotation existante : t_s = video_frame / a, video_t_s = video_frame // b,
    datetime = début de l'heure + t_s + décalage (l'horloge incrustée n'est pas exactement alignée)."""
    r = ref[ref.video_frame > 0].drop_duplicates("video_frame")
    a = float(np.median(r.video_frame / r.t_s))
    b = float(np.median(r.video_frame / r.video_t_s))
    start = pd.Timestamp(ref.video.iloc[0].split("_")[3][:14])
    off = pd.to_timedelta(np.median((r.datetime - start - pd.to_timedelta(r.t_s, unit="s")).dt.total_seconds()), unit="s")
    return a, b, off


def draw(im, boxes, texts, color):
    out = im.copy()
    for (x, y, w, h), txt in zip(boxes, texts):
        p0, p1 = (int(x), int(y)), (int(x + w), int(y + h))
        cv2.rectangle(out, p0, p1, color, 4)
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 1.4, 3)
        cv2.rectangle(out, (p0[0], p0[1] - th - 12), (p0[0] + tw + 10, p0[1]), color, -1)
        cv2.putText(out, txt, (p0[0] + 5, p0[1] - 7), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 0), 3, cv2.LINE_AA)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hour", action="append", required=True, help="CHUNKS,PISTES,VIDEO,TAG,DEBUT (ISO)")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--ref-ann", required=True, help="annotation existante, pour reprendre exactement son format")
    ap.add_argument("--out", required=True)
    ap.add_argument("--every-min", type=int, default=10)
    ap.add_argument("--classify-every", type=float, default=1.0)
    add_track_args(ap)
    args = ap.parse_args()
    out = Path(args.out)
    (out / "a_annoter/images").mkdir(parents=True, exist_ok=True)
    (out / "interne/images").mkdir(parents=True, exist_ok=True)
    ref = pd.read_parquet(args.ref_ann)
    a, b, off = time_columns(ref)
    rows, preds, summary = [], [], []
    for h in args.hour:
        chunks, tracks, video, tag, start = h.split(",")
        ks = sorted(int(p.stem.split("_")[1]) for p in Path(tracks).glob("chunk_*.jsonl"))
        meta, table = load_tracks(Path(chunks), Path(tracks), ks)
        table, _, contacts, settings = prepare_tracks(meta, table, args)
        step = meta["step"]  # images de la vidéo 5× par minute réelle
        targets = {m * step: m for m in range(0, 60, args.every_min)}
        pos = {f: t for t, f in enumerate(table.frames)}
        stride = max(1, int(round(args.classify_every * table.step_hz)))
        steps = set(range(0, table.T, stride))
        probs = classify_all(meta, table, video, args.weights, len(GOATS), 384, 0.15, steps=steps, use_mask=True)
        ev = Evidence(len(GOATS))
        for t in sorted(steps):
            for j, o in enumerate(table.objs[t].tolist()):
                ev.add(t, o, classifier_loglr(probs[t][j], settings["tau"]))
        params = AssignParams(p_swap=settings["p_swap"], accept=settings["accept"])
        labels, confs, _ = identify(table, ev, len(GOATS), params, contacts=contacts)
        name = Path(video).stem
        cap = cv2.VideoCapture(video)
        last = max(targets)
        for fi in range(last + 1):
            if not cap.grab():
                break
            if fi not in targets:
                continue
            _, im = cap.retrieve()
            m, t = targets[fi], pos.get(fi)
            boxes = [to_full(meta, bx) for bx in table.boxes[t]] if t is not None else []
            t_s = fi / a
            dt = pd.Timestamp(start) + pd.to_timedelta(t_s, unit="s") + off
            nums = [f"b{i + 1:02d}" for i in range(len(boxes))]
            for i, (x, y, w, hh) in enumerate(boxes):
                base = {"video": name, "camera": int(ref.camera.iloc[0]), "frame_index": m, "t_s": t_s,
                        "video_t_s": int(fi // b), "video_frame": fi, "datetime": dt, "boite": nums[i]}
                rows.append({**base, "goat_id": "", "x": round(x, 1), "y": round(y, 1), "w": round(w, 1),
                             "h": round(hh, 1), "cx": round(x + w / 2, 1), "cy": round(y + hh / 2, 1)})
                lab = int(labels[t][i])
                preds.append({**base, "goat_id_predit": GOATS[lab] if lab >= 0 else "incertain",
                              "probabilite": round(float(confs[t][i]), 3), "x": round(x, 1), "y": round(y, 1),
                              "w": round(w, 1), "h": round(hh, 1)})
            img = f"{tag}_m{m:02d}.jpg"
            cv2.imwrite(str(out / "a_annoter/images" / img), draw(im, boxes, nums, (0, 220, 255)),
                        [cv2.IMWRITE_JPEG_QUALITY, 90])
            pred_txt = [f"{n} {GOATS[int(l)] if l >= 0 else '?'}" for n, l in zip(nums, labels[t])] if t is not None else []
            cv2.imwrite(str(out / "interne/images" / img), draw(im, boxes, pred_txt, (80, 255, 80)),
                        [cv2.IMWRITE_JPEG_QUALITY, 90])
            lab_t = labels[t] if t is not None else np.zeros(0, int)
            summary.append({"heure": tag, "minute": m, "boites": len(boxes), "identifiees": int((lab_t >= 0).sum()),
                            "chevres_distinctes": len({int(l) for l in lab_t if l >= 0})})
        print(json.dumps({"heure": tag, "reglages": settings, "pistes_par_pas": round(float(np.mean([len(o) for o in table.objs])), 1)}),
              flush=True)
    cols = ["video", "camera", "frame_index", "t_s", "video_t_s", "video_frame", "datetime", "boite", "goat_id",
            "x", "y", "w", "h", "cx", "cy"]
    pd.DataFrame(rows)[cols].to_csv(out / "a_annoter/boites_a_completer.csv", index=False)
    pd.DataFrame(preds).to_csv(out / "interne/predictions.csv", index=False)
    print(pd.DataFrame(summary).to_string(index=False))
    print(json.dumps({"t_s_per_frame": round(1 / a, 4), "video_frames_per_s": round(b, 2), "datetime_offset_s": off.total_seconds()}))


if __name__ == "__main__":
    main()
