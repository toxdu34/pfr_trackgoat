"""R2/R3 — Premier balayage sur les minutes de test (40–59) : filtre du parc, regroupement des contacts, p_swap.

Treize configurations choisies à la main, pour SAM et pour YOLO, à partir des probabilités du classifieur déjà
calculées par e2e_identify.py (probs.npz) : uniquement du calcul CPU. Tau = 0,3 et accept = 0,5 (valeurs d'alors).
Sortie : logs/diag/sweep_hmm.csv (copie dans docs/reglages/).

Utilisation (machine de calcul) : GOAT_ROOT=/root/goat-id python sweep_hmm.py
"""
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[2]))
sys.path.insert(0, str(HERE.parents[1]))
from e2e_identify import evaluate, filter_table, load_tracks, schedule_mask  # noqa: E402
from goat_id import AssignParams, Evidence, classifier_loglr, detect_contacts, identify  # noqa: E402

R = Path(os.environ.get("GOAT_ROOT", "/root/goat-id"))
ANN = pd.read_parquet(R / "data/annotations_interieur_ch1_main_20250602180000_20250602190000_5x.parquet")
GOATS = sorted(ANN.goat_id.unique())
SRC = {"sam": ("work/sam3_ch1_18h", "results/e2e_sam_masked_ch1_18h/probs.npz"),
       "yolo": ("work/yolo_ch1_18h", "results/e2e_yolo_ch1_18h/probs.npz")}
DATA = {}


def get(src):
    if src not in DATA:
        meta, t = load_tracks(R / "work/chunks_ch1_18h", R / SRC[src][0], list(range(40, 60)))
        probs = list(np.load(R / SRC[src][1], allow_pickle=True)["probs"])
        DATA[src] = (meta, t, probs)
    return DATA[src]


def run(cfg):
    src, hull, min_len, merge, min_steps, p_swap = cfg
    meta, t, probs = get(src)
    if hull or min_len:
        t, keep = filter_table(meta, t, hull_slack=20.0 if hull else None, min_len=min_len)
        probs = [p[k] for p, k in zip(probs, keep)]
    con = detect_contacts(t, min_steps=min_steps, merge_gap=merge)
    res = {"src": src, "hull": hull, "min_len": min_len, "merge": merge, "min_steps": min_steps, "p_swap": p_swap,
           "objs": round(float(np.mean([len(o) for o in t.objs])), 2), "contacts_min": round(len(con) / (t.T / 300), 1)}
    for sec in (1, 5, 10, 30):
        mask = schedule_mask(t, "every", sec, con)
        ev = Evidence(14)
        for s in range(t.T):
            for j in np.flatnonzero(mask[s]):
                ev.add(s, int(t.objs[s][j]), classifier_loglr(probs[s][j], 0.3))
        labels, _, _ = identify(t, ev, 14, AssignParams(p_swap=p_swap), contacts=con)
        e = evaluate(meta, t, labels, ANN, GOATS)
        res[f"acc{sec}"], res[f"cov{sec}"], res[f"prec{sec}"] = e["accuracy"], e["coverage"], e["precision"]
    return res


# (traqueur, filtre du parc, durée minimale de piste, regroupement des contacts, durée minimale d'un contact, p_swap)
CFGS = [("sam", 0, 0, 0, 1, 0.2), ("sam", 1, 0, 0, 1, 0.2), ("sam", 1, 0, 5, 1, 0.2), ("sam", 1, 0, 5, 5, 0.2),
        ("sam", 1, 0, 5, 1, 0.05), ("sam", 1, 0, 10, 5, 0.05), ("sam", 1, 0, 0, 1, 0.02), ("sam", 1, 0, 10, 5, 0.02),
        ("sam", 1, 50, 5, 1, 0.05),
        ("yolo", 0, 0, 0, 1, 0.2), ("yolo", 1, 0, 0, 1, 0.2), ("yolo", 1, 0, 5, 1, 0.2), ("yolo", 1, 0, 5, 5, 0.2)]

if __name__ == "__main__":
    with Pool(min(len(CFGS), 13)) as pool:
        rows = pool.map(run, CFGS)
    df = pd.DataFrame(rows)
    df.to_csv(R / "logs/diag/sweep_hmm.csv", index=False)
    pd.set_option("display.width", 250)
    print(df.to_string(index=False))
