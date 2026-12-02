"""R6 — Atténuation des indices (tau) × seuil d'étiquetage (accept), pistes SAM et YOLO-seg, classifieur auto-entraîné.

Constat de R5 : presque toutes les erreurs sont des « incertain » et la précision est proche de 100 % ; la couche
de décision est peut-être trop prudente. Grille : tau {0,2 ; 0,3 ; 0,5 ; 0,7 ; 1,0} × accept {0,3 ; 0,4 ; 0,5 ; 0,6},
20 réglages par traqueur ; le regroupement des contacts et p_swap restent ceux du préréglage du traqueur.

Règle de choix, fixée avant de lire la validation : pour chaque traqueur, sur le test (minutes 40–59), meilleure
moyenne des exactitudes à 5, 10 et 30 s parmi les réglages dont la précision reste >= 0,98 à chacun de ces
calendriers (égalité : le plus petit tau). La validation (34–39) n'est lue que pour ce réglage et pour le réglage
d'alors (tau 0,3, accept 0,5).
Sortie : logs/diag/tau_accept_test.csv (copie dans docs/reglages/).

Utilisation (machine de calcul) : GOAT_ROOT=/root/goat-id python tau_accept.py
"""
import itertools
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from yoloseg_tune import GOATS, R, match  # noqa: E402  (ajoute aussi les chemins d'algo_identification)
from e2e_identify import TRACKER_PRESETS, filter_table, load_tracks, schedule_mask  # noqa: E402
from goat_id import AssignParams, Evidence, classifier_loglr, detect_contacts, identify  # noqa: E402

SETS = {("yoloseg", "test"): ("work/yoloseg_ch1_18h", "results/e2e_yoloseg_selftrain_ch1_18h/probs.npz", range(40, 60)),
        ("yoloseg", "val"): ("work/yoloseg_ch1_18h_val", "results/e2e_yoloseg_selftrain_val34_39/probs.npz", range(34, 40)),
        ("sam", "test"): ("work/sam3_ch1_18h", "results/e2e_sam_selftrain_ch1_18h/probs.npz", range(40, 60)),
        ("sam", "val"): ("work/sam3_ch1_18h", "results/e2e_sam_selftrain_val34_39/probs.npz", range(34, 40))}
TAUS, ACCEPTS, SCHED = (0.2, 0.3, 0.5, 0.7, 1.0), (0.3, 0.4, 0.5, 0.6), (5, 10, 30, 60)
CURRENT = (0.3, 0.5)
D = {}


def load(key):
    d, p, rng = SETS[key]
    meta, t = load_tracks(R / "work/chunks_ch1_18h", R / d, list(rng))
    t.masks = None
    probs = list(np.load(R / p, allow_pickle=True)["probs"])
    s = TRACKER_PRESETS[t.tracker]
    t, keep = filter_table(meta, t, hull_slack=s["hull_slack"])
    probs = [q[k] for q, k in zip(probs, keep)]
    con = detect_contacts(t, min_steps=s["contact_min_steps"], merge_gap=s["contact_merge"])
    return meta, t, probs, con, s["p_swap"], match(meta, t)


def task(cfg):
    key, tau, accept = cfg
    meta, t, probs, con, p_swap, rows = D[key]
    res = {"tracker": key[0], "set": key[1], "tau": tau, "accept": accept}
    for sec in SCHED:
        m = schedule_mask(t, "every", float(sec), con)
        ev = Evidence(len(GOATS))
        for s in range(t.T):
            for j in np.flatnonzero(m[s]):
                ev.add(s, int(t.objs[s][j]), classifier_loglr(probs[s][j], tau))
        labels, _, _ = identify(t, ev, len(GOATS), AssignParams(p_swap=p_swap, accept=accept), contacts=con)
        ok = lab = 0
        for s, j, g in rows:
            if j >= 0:
                lab += int(labels[s][j]) >= 0
                ok += int(labels[s][j]) == g
        res[f"acc{sec}"] = round(ok / len(rows), 3)
        res[f"prec{sec}"] = round(ok / max(lab, 1), 3)
    return res


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    t0 = time.time()
    for k in SETS:
        D[k] = load(k)
    print(f"chargé en {time.time() - t0:.0f} s ; chèvres rattachées à une piste / annotées :",
          {f"{k[0]}-{k[1]}": f"{sum(j >= 0 for _, j, _ in D[k][5])}/{len(D[k][5])}" for k in SETS}, flush=True)
    cfgs = [((tr, "test"), tau, acc) for tr in ("yoloseg", "sam") for tau, acc in itertools.product(TAUS, ACCEPTS)]
    with Pool(30) as pool:
        df = pd.DataFrame(pool.map(task, cfgs, chunksize=1))
    df["score"] = df[["acc5", "acc10", "acc30"]].mean(axis=1).round(4)
    df["min_prec"] = df[["prec5", "prec10", "prec30"]].min(axis=1)
    df.to_csv(R / "logs/diag/tau_accept_test.csv", index=False)
    chosen = {}
    for tr in ("yoloseg", "sam"):
        d = df[df.tracker == tr].sort_values(["score", "tau"], ascending=[False, True])
        print(f"== {tr}, test (tous les réglages)")
        print(d.drop(columns=["tracker", "set"]).to_string(index=False))
        b = d[d.min_prec >= 0.98].iloc[0]
        chosen[tr] = (float(b.tau), float(b.accept))
        print(f"choisi pour {tr} (tau, accept) :", chosen[tr])
    vcfg = [((tr, "val"), *c) for tr in ("yoloseg", "sam") for c in dict.fromkeys([CURRENT, chosen[tr]])]
    with Pool(4) as pool:
        val = pd.DataFrame(pool.map(task, vcfg))
    val["score"] = val[["acc5", "acc10", "acc30"]].mean(axis=1).round(4)
    print("== validation : réglage d'alors, puis réglage choisi")
    print(val.to_string(index=False))
    print(f"terminé en {time.time() - t0:.0f} s")
