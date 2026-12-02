"""R8 — Filtre du parc : enveloppe des centres des chèvres annotées (minutes d'apprentissage) au lieu des coins des boîtes.

Constat (pré-annotation, 3 décembre) : l'enveloppe actuelle (meta["roi_hull"]) est l'enveloppe convexe des coins des
boîtes annotées de toute l'heure. En haut de l'image, la clôture est courbe et les coins des boîtes la dépassent :
l'enveloppe inclut une bande du parc voisin, et des chèvres voisines passent le filtre ; l'une d'elles reçoit G02.
Variante : enveloppe convexe des centres des boîtes annotées des minutes 0–33 seulement (ni test ni validation),
avec une tolérance de 0, 20 ou 40 px. Classifieur auto-entraîné (selftrain_r1), préréglage du traqueur.

Règle de choix, écrite avant de lancer : par traqueur, sur le test (40–59), parmi les variantes qui ne perdent aucune
chèvre annotée (même nombre de chèvres rattachées à une piste qu'avec le filtre actuel), meilleure moyenne des
exactitudes à 5, 10 et 30 s ; égalité : la plus grande tolérance. On n'adopte la variante que si elle dépasse le filtre
actuel de plus d'une chèvre (0,36 point) sur le test et ne fait pas moins bien sur la validation (34–39).

Utilisation (machine de calcul) : GOAT_ROOT=/root/goat-id python pen_filter.py
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from yoloseg_tune import ANN, GOATS, R, match  # noqa: E402  (ajoute aussi les chemins d'algo_identification)
from e2e_identify import TRACKER_PRESETS, filter_table, load_tracks, schedule_mask  # noqa: E402
from goat_id import AssignParams, Evidence, classifier_loglr, detect_contacts, identify  # noqa: E402

SETS = {("yoloseg", "test"): ("work/yoloseg_ch1_18h", "results/e2e_yoloseg_selftrain_ch1_18h/probs.npz", range(40, 60)),
        ("yoloseg", "val"): ("work/yoloseg_ch1_18h_val", "results/e2e_yoloseg_selftrain_val34_39/probs.npz", range(34, 40)),
        ("sam", "test"): ("work/sam3_ch1_18h", "results/e2e_sam_selftrain_ch1_18h/probs.npz", range(40, 60)),
        ("sam", "val"): ("work/sam3_ch1_18h", "results/e2e_sam_selftrain_val34_39/probs.npz", range(34, 40))}
tr = ANN[ANN.frame_index <= 33]
CENTRES = cv2.convexHull(np.stack([tr.x + tr.w / 2, tr.y + tr.h / 2], 1).astype(np.float32)).reshape(-1, 2).tolist()
VARIANTS = [("coins, heure entière", None, 20.0)] + [("centres, minutes 0-33", CENTRES, s) for s in (0.0, 20.0, 40.0)]
G02 = GOATS.index("G02")
RAW = {}


def raw(key):
    if key not in RAW:
        d, p, rng = SETS[key]
        meta, t = load_tracks(R / "work/chunks_ch1_18h", R / d, list(rng))
        t.masks = None
        RAW[key] = (meta, t, list(np.load(R / p, allow_pickle=True)["probs"]))
    return RAW[key]


def task(cfg):
    key, vi = cfg
    name, hull, slack = VARIANTS[vi]
    meta, t, probs = raw(key)
    if hull is not None:
        meta = dict(meta, roi_hull=hull)
    s = TRACKER_PRESETS[t.tracker]
    t2, keep = filter_table(meta, t, hull_slack=slack)
    p2 = [q[k] for q, k in zip(probs, keep)]
    con = detect_contacts(t2, min_steps=s["contact_min_steps"], merge_gap=s["contact_merge"])
    rows = match(meta, t2)
    res = {"tracker": key[0], "set": key[1], "variant": name, "slack": slack,
           "objs_per_step": round(float(np.mean([len(o) for o in t2.objs])), 2),
           "matched": sum(j >= 0 for _, j, _ in rows), "annotated": len(rows)}
    for sec in (5, 10, 30, 60):
        m = schedule_mask(t2, "every", float(sec), con)
        ev = Evidence(len(GOATS))
        for st in range(t2.T):
            for j in np.flatnonzero(m[st]):
                ev.add(st, int(t2.objs[st][j]), classifier_loglr(p2[st][j], s["tau"]))
        labels, _, _ = identify(t2, ev, len(GOATS), AssignParams(p_swap=s["p_swap"], accept=s["accept"]), contacts=con)
        ok = lab = ok02 = n02 = 0
        for st, j, g in rows:
            n02 += g == G02
            if j >= 0:
                lab += int(labels[st][j]) >= 0
                ok += int(labels[st][j]) == g
                ok02 += (g == G02) and int(labels[st][j]) == g
        res[f"acc{sec}"] = round(ok / len(rows), 3)
        res[f"prec{sec}"] = round(ok / max(lab, 1), 3)
        res[f"G02_{sec}"] = f"{ok02}/{n02}"
    return res


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    for k in SETS:
        raw(k)
    with Pool(16) as pool:
        df = pd.DataFrame(pool.map(task, [(k, v) for k in SETS for v in range(len(VARIANTS))], chunksize=1))
    df["score"] = df[["acc5", "acc10", "acc30"]].mean(axis=1).round(4)
    df.to_csv(R / "logs/diag/pen_filter.csv", index=False)
    print(df.to_string(index=False))
    for tr_ in ("yoloseg", "sam"):
        d = df[(df.tracker == tr_) & (df.set == "test")]
        ref = d[d.variant == VARIANTS[0][0]].iloc[0]
        ok = d[(d.variant != VARIANTS[0][0]) & (d.matched >= ref.matched)].sort_values(["score", "slack"], ascending=False)
        if not len(ok):
            print(f"{tr_} : toutes les variantes perdent des chèvres annotées -> filtre actuel conservé")
            continue
        b = ok.iloc[0]
        v = df[(df.tracker == tr_) & (df.set == "val")]
        vb = v[(v.variant == b.variant) & (v.slack == b.slack)].iloc[0]
        vr = v[v.variant == VARIANTS[0][0]].iloc[0]
        adopt = (b.score - ref.score > 0.0036) and (vb.score >= vr.score)
        print(f"{tr_} : meilleure variante {b.variant} ±{b.slack:g} px, test {ref.score:.4f} -> {b.score:.4f}, "
              f"validation {vr.score:.4f} -> {vb.score:.4f} : {'ADOPTER' if adopt else 'garder le filtre actuel'}")
