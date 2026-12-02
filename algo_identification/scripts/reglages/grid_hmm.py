"""R2 — Grille de 27 réglages autour du préréglage SAM, sur les minutes de test (40–59) et de validation (34–39).

Regroupement des contacts {5, 10, 20} pas × durée minimale {3, 5, 10} pas × p_swap {0,01 ; 0,02 ; 0,05},
classifieur sans arrière-plan, tau = 0,3, accept = 0,5. Lancée après avoir fixé le préréglage et lu la validation
de ce seul préréglage : elle sert à mesurer la sensibilité aux réglages, pas à choisir (voir le journal, R2).
Sortie : logs/diag/grid_hmm.csv (copie dans docs/reglages/).

Utilisation (machine de calcul) : GOAT_ROOT=/root/goat-id python grid_hmm.py
"""
import itertools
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
SETS = {"test40_59": ("results/e2e_sam_masked_ch1_18h/probs.npz", range(40, 60)),
        "val34_39": ("results/e2e_sam_masked_val34_39/probs.npz", range(34, 40))}
DATA = {}


def get(name):
    if name not in DATA:
        meta, t = load_tracks(R / "work/chunks_ch1_18h", R / "work/sam3_ch1_18h", list(SETS[name][1]))
        probs = list(np.load(R / SETS[name][0], allow_pickle=True)["probs"])
        t, keep = filter_table(meta, t, hull_slack=20.0)
        DATA[name] = (meta, t, [p[k] for p, k in zip(probs, keep)])
    return DATA[name]


def run(cfg):
    name, merge, min_steps, p_swap = cfg
    meta, t, probs = get(name)
    con = detect_contacts(t, min_steps=min_steps, merge_gap=merge)
    res = {"set": name, "merge": merge, "min_steps": min_steps, "p_swap": p_swap,
           "contacts_min": round(len(con) / (t.T / 300), 1)}
    for sec in (5, 30):
        mask = schedule_mask(t, "every", sec, con)
        ev = Evidence(14)
        for s in range(t.T):
            for j in np.flatnonzero(mask[s]):
                ev.add(s, int(t.objs[s][j]), classifier_loglr(probs[s][j], 0.3))
        labels, _, _ = identify(t, ev, 14, AssignParams(p_swap=p_swap), contacts=con)
        e = evaluate(meta, t, labels, ANN, GOATS)
        res[f"acc{sec}"], res[f"prec{sec}"] = e["accuracy"], e["precision"]
    return res


CFGS = [(n, m, s, p) for n in SETS for m, s, p in itertools.product((5, 10, 20), (3, 5, 10), (0.01, 0.02, 0.05))]

if __name__ == "__main__":
    with Pool(27) as pool:
        rows = pool.map(run, CFGS, chunksize=1)
    df = pd.DataFrame(rows)
    df.to_csv(R / "logs/diag/grid_hmm.csv", index=False)
    pd.set_option("display.width", 250)
    print(df.to_string(index=False))
    for n in SETS:
        d = df[df.set == n]
        print(n, "acc5 min/médiane/max", d.acc5.min(), d.acc5.median(), d.acc5.max(),
              "| acc30", d.acc30.min(), d.acc30.median(), d.acc30.max())
