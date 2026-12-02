"""Contrôle de cohérence sans étiquettes de l'identification sur une période non annotée.

Exécute le classifieur toutes les --every secondes sur chaque piste, attribue les identités avec le HMM,
et rapporte des indicateurs qui ne nécessitent pas de vérité terrain, pour comparer une heure non annotée
à une référence annotée :
  probabilité top-1 moyenne du classifieur      (chute quand le classifieur est dépassé)
  part des pas de piste qui reçoivent une étiquette  (couverture)
  part du temps étiqueté par chèvre             (chacune des 14 devrait recevoir environ 1/14 quand toutes sont visibles)
  changements d'étiquette par piste et par minute (scintillement d'identité)
  minutes pendant lesquelles une chèvre n'est jamais étiquetée (chèvres perdues par le système)

Utilisation : python consistency_report.py --chunks work/chunks_ch1_19h --tracks work/yolo_ch1_19h --range 0-60 \
           --video V_5x.mp4 --weights MODEL.pt --out OUT [--every 5]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from goat_id import AssignParams, Evidence, classifier_loglr, identify  # noqa: E402
from e2e_identify import add_track_args, classify_all, load_tracks, prepare_tracks  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", required=True)
    ap.add_argument("--tracks", required=True)
    ap.add_argument("--range", required=True)
    ap.add_argument("--video", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--every", type=float, default=5.0)
    ap.add_argument("--n-goats", type=int, default=14)
    ap.add_argument("--mask", action="store_true", help="griser les pixels hors du masque de la piste")
    add_track_args(ap)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    a, b = (int(v) for v in args.range.split("-"))
    ks = [k for k in range(a, b + 1) if (Path(args.tracks) / f"chunk_{k:03d}.jsonl").exists()]
    meta, table = load_tracks(Path(args.chunks), Path(args.tracks), ks)
    table, _, contacts, settings = prepare_tracks(meta, table, args)
    stride = max(1, int(round(args.every * table.step_hz)))
    steps = set(range(0, table.T, stride))
    probs = classify_all(meta, table, args.video, args.weights, args.n_goats, 384, 0.15, steps=steps, use_mask=args.mask)
    n = args.n_goats
    ev = Evidence(n)
    top1 = []
    for t in sorted(steps):
        for j, o in enumerate(table.objs[t].tolist()):
            ev.add(t, o, classifier_loglr(probs[t][j], settings["tau"]))
            top1.append(float(probs[t][j].max()))
    labels, _, _ = identify(table, ev, n, AssignParams(p_swap=settings["p_swap"], accept=settings["accept"]),
                            contacts=contacts)
    total = sum(len(l) for l in labels)
    labelled = sum(int((l >= 0).sum()) for l in labels)
    per_goat = np.zeros(n)
    for l in labels:
        for g in l[l >= 0]:
            per_goat[g] += 1
    # changements d'étiquette par piste
    last, changes = {}, 0
    for t in range(table.T):
        for j, o in enumerate(table.objs[t].tolist()):
            lab = int(labels[t][j])
            if lab >= 0:
                if o in last and last[o] != lab:
                    changes += 1
                last[o] = lab
    minutes = table.T / table.step_hz / 60
    per_min = int(round(60 * table.step_hz))
    missing = 0
    for m0 in range(0, table.T, per_min):
        seen = set()
        for l in labels[m0:m0 + per_min]:
            seen.update(int(g) for g in l[l >= 0])
        missing += n - len(seen)
    tracks_per_step = float(np.mean([len(o) for o in table.objs]))
    rep = {
        "minutes": round(minutes, 1), "tracks_per_step_mean": round(tracks_per_step, 2),
        "classifier_calls": len(top1), "classifier_top1_prob_mean": round(float(np.mean(top1)), 3),
        "classifier_top1_prob_median": round(float(np.median(top1)), 3),
        "labelled_share_of_track_steps": round(labelled / max(total, 1), 3),
        "labelled_time_per_goat_share": [round(float(v), 3) for v in per_goat / max(per_goat.sum(), 1)],
        "label_changes_per_track_minute": round(changes / max(minutes * tracks_per_step, 1e-9), 3),
        "goat_minutes_never_labelled": int(missing), "goat_minutes_total": int(round(minutes)) * n,
        "settings": settings,
    }
    (out / "consistency.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep))


if __name__ == "__main__":
    main()
