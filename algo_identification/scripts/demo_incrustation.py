"""Vidéo de démonstration : boîtes et identités incrustées, comme les calculerait le système en temps réel.

À chaque instant, l'identité affichée n'utilise que ce qui a été vu jusqu'à cet instant plus le retard d'affichage
(--retard, en secondes ; 0 = passe avant seule) : c'est le mode temps réel, et non le calcul hors ligne qui connaît
toute la vidéo. Le classifieur est appelé une fois par seconde et par piste. Les pistes retirées par le filtre du parc
ne sont pas dessinées ; une piste sans identité assez sûre est dessinée en gris avec « ? ».

Les probabilités du classifieur viennent du cache (probs.npz) : pas besoin de carte graphique. La fenêtre montrée est
choisie d'avance (par défaut minutes 45–47 de 18 h, dans le test, avec cinq minutes d'historique avant), sans
regarder le résultat. Seule l'heure 18 h sert : tant que 19 h–21 h n'est pas annotée, on ne montre pas les
identités prédites sur ces images.

Utilisation : python demo_incrustation.py --data DONNEES --video V18_5x.mp4 --retard 5 --out demo.mp4
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from e2e_identify import TRACKER_PRESETS, filter_table, load_tracks, schedule_mask, to_full  # noqa: E402
from goat_id import AssignParams, Evidence, classifier_loglr, detect_contacts  # noqa: E402
from goat_id.assign import _assign_step, posteriors_lag  # noqa: E402

GOATS = [f"G{i:02d}" for i in range(1, 15)]
# 14 couleurs bien distinctes (BGR)
COULEURS = [(75, 25, 230), (75, 180, 60), (25, 225, 255), (200, 130, 0), (48, 130, 245), (180, 30, 145),
            (240, 240, 70), (230, 50, 240), (60, 245, 210), (212, 190, 250), (128, 128, 0), (255, 190, 220),
            (40, 110, 170), (0, 0, 128)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--video", required=True)
    ap.add_argument("--minutes", default="45-47", help="fenêtre montrée, minutes de 18 h (incluses)")
    ap.add_argument("--retard", type=float, default=0.0, help="retard d'affichage, en secondes")
    ap.add_argument("--modele", default="selftrain", help="dossier probs_18h/e2e_yoloseg_<modele>_ch1_18h")
    ap.add_argument("--contour", type=Path, help="contour du parc (R8) ; sinon le filtre en place")
    ap.add_argument("--echelle", type=float, default=0.5)
    ap.add_argument("--fps", type=float, default=5.0, help="5 = temps réel (une image toutes les 0,2 s)")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    D = args.data
    a, b = (int(v) for v in args.minutes.split("-"))
    meta, table = load_tracks(D / "chunks/chunks_ch1_18h", D / "pistes/yoloseg_ch1_18h", list(range(40, 60)))
    table.masks = None
    probs = list(np.load(D / f"probs_18h/e2e_yoloseg_{args.modele}_ch1_18h/probs.npz", allow_pickle=True)["probs"])
    s = TRACKER_PRESETS[table.tracker]
    meta_f = dict(meta, roi_hull=json.loads(args.contour.read_text())["polygon"]) if args.contour else meta
    t2, keep = filter_table(meta_f, table, hull_slack=s["hull_slack"])
    p2 = [q[k] for q, k in zip(probs, keep)]
    con = detect_contacts(t2, min_steps=s["contact_min_steps"], merge_gap=s["contact_merge"])
    m = schedule_mask(t2, "every", 1.0, con)
    ev = Evidence(len(GOATS))
    for st in range(t2.T):
        for j in np.flatnonzero(m[st]):
            ev.add(st, int(t2.objs[st][j]), classifier_loglr(p2[st][j], s["tau"]))
    params = AssignParams(p_swap=s["p_swap"], accept=s["accept"])
    step = meta["step"]
    pos = {f: t for t, f in enumerate(t2.frames)}
    fenetre = [pos[f] for f in range(a * step, (b + 1) * step) if f in pos]
    lag = int(round(args.retard * t2.step_hz))
    gam = posteriors_lag(t2, ev, con, len(GOATS), [lag], params, steps=fenetre)[lag]
    labels = {t: _assign_step(gam[t], len(t2.objs[t]), params) for t in fenetre}

    cap = cv2.VideoCapture(args.video)
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    w, h = int(W * args.echelle), int(H * args.echelle)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    brut = args.out.with_suffix(".brut.mp4")
    vw = cv2.VideoWriter(str(brut), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (w, h))
    first, last = t2.frames[fenetre[0]], t2.frames[fenetre[-1]]
    titre = (f"Temps reel, retard d'affichage {args.retard:g} s - YOLO-seg + MiewID + HMM"
             if lag else "Temps reel, sans retard - YOLO-seg + MiewID + HMM")
    for fi in range(last + 1):
        if not cap.grab():
            break
        if fi < first or fi not in pos:
            continue
        _, im = cap.retrieve()
        t = pos[fi]
        im = cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA)
        lab, conf = labels[t]
        for j, box in enumerate(t2.boxes[t]):
            x, y, bw, bh = (v * args.echelle for v in to_full(meta, box))
            p0, p1 = (int(x), int(y)), (int(x + bw), int(y + bh))
            g = int(lab[j])
            col = COULEURS[g] if g >= 0 else (160, 160, 160)
            txt = GOATS[g] if g >= 0 else "?"
            cv2.rectangle(im, p0, p1, col, 3 if g >= 0 else 1)
            (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
            cv2.rectangle(im, (p0[0], p0[1] - th - 10), (p0[0] + tw + 8, p0[1]), col, -1)
            cv2.putText(im, txt, (p0[0] + 4, p0[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.rectangle(im, (0, h - 40), (w, h), (0, 0, 0), -1)
        cv2.putText(im, titre, (12, h - 13), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1, cv2.LINE_AA)
        vw.write(im)
    vw.release()
    if shutil.which("ffmpeg"):  # H.264, lisible partout (le lecteur de Windows ne lit pas toujours mp4v)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(brut), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                        "-crf", "23", str(args.out)], check=True)
        brut.unlink()
    else:
        brut.rename(args.out)
    n = sum(len(t2.objs[t]) for t in fenetre)
    nl = sum(int((labels[t][0] >= 0).sum()) for t in fenetre)
    print(json.dumps({"images": len(fenetre), "boites": n, "avec_identite": round(nl / max(n, 1), 3),
                      "retard_s": args.retard, "sortie": str(args.out)}))


if __name__ == "__main__":
    main()
