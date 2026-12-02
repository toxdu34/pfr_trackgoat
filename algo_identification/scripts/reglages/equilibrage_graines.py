"""R7 — Équilibrage des classes (G02) et variabilité d'une graine d'entraînement à l'autre.

1. Règle R7 (écrite dans equilibrage_g02.sh avant l'entraînement) : score = moyenne des exactitudes à 5, 10 et 30 s sur
   le test (pistes YOLO-seg, préréglage « yoloseg »). On adopte l'échantillonnage équilibré seulement si la moyenne des
   deux graines équilibrées dépasse celle des deux graines non équilibrées de plus d'une chèvre (0,36 point) et de plus
   de l'écart entre graines d'une même condition, et si elle n'est pas inférieure sur la validation.
2. Diagnostic, sans rien régler : les modèles gardent une précision proche de 100 % ; quand le score baisse, ce sont
   des chèvres annotées laissées sans étiquette. Pour chacune, on regarde si, au même instant, son identité est portée
   par une piste qui n'est rattachée à aucune chèvre annotée (souvent une chèvre du parc voisin). Puis on refait le
   calcul avec le contour tracé à la main (R8), pour voir si l'écart entre graines tient au filtre du parc.

Utilisation (machine de calcul) : GOAT_ROOT=/root/goat-id python equilibrage_graines.py docs/reglages/parc_ch1.json
"""
import json
import sys
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from yoloseg_tune import ANN, GOATS, R, match  # noqa: E402  (ajoute aussi les chemins d'algo_identification)
from e2e_identify import TRACKER_PRESETS, filter_table, load_tracks, schedule_mask  # noqa: E402
from goat_id import AssignParams, Evidence, classifier_loglr, detect_contacts, identify  # noqa: E402

# modèle -> nom du dossier de résultats ; selftrain_r1 = graine 0 sans équilibrage (modèle actuel)
MODELES = {"selftrain_r1": "selftrain", "nobal_s1": "nobal_s1", "bal_s0": "bal_s0", "bal_s1": "bal_s1"}
EQUILIBRE = {"selftrain_r1": False, "nobal_s1": False, "bal_s0": True, "bal_s1": True}
ENSEMBLES = {"test": ("work/yoloseg_ch1_18h", "ch1_18h", range(40, 60)),
             "val": ("work/yoloseg_ch1_18h_val", "val34_39", range(34, 40))}
PISTES, PROBS = {}, {}
POLY = None


def charger():
    for e, (d, suf, rng) in ENSEMBLES.items():
        meta, t = load_tracks(R / "work/chunks_ch1_18h", R / d, list(rng))
        t.masks = None
        PISTES[e] = (meta, t)
        for m, dossier in MODELES.items():
            PROBS[(m, e)] = list(np.load(R / f"results/e2e_yoloseg_{dossier}_{suf}/probs.npz", allow_pickle=True)["probs"])


def tache(cfg):
    modele, ens, filtre = cfg
    meta, t = PISTES[ens]
    if filtre == "contour":
        meta = dict(meta, roi_hull=POLY)
    s = TRACKER_PRESETS[t.tracker]
    t2, keep = filter_table(meta, t, hull_slack=s["hull_slack"])
    p2 = [q[k] for q, k in zip(PROBS[(modele, ens)], keep)]
    con = detect_contacts(t2, min_steps=s["contact_min_steps"], merge_gap=s["contact_merge"])
    rows = match(meta, t2)
    rattachees = defaultdict(set)
    for st, j, _ in rows:
        if j >= 0:
            rattachees[st].add(j)
    res = {"modele": modele, "equilibre": EQUILIBRE[modele], "ensemble": ens, "filtre": filtre,
           "annotees": len(rows), "rattachees": sum(j >= 0 for _, j, _ in rows)}
    for sec in (5, 10, 30):
        m = schedule_mask(t2, "every", float(sec), con)
        ev = Evidence(len(GOATS))
        for st in range(t2.T):
            for j in np.flatnonzero(m[st]):
                ev.add(st, int(t2.objs[st][j]), classifier_loglr(p2[st][j], s["tau"]))
        labels, _, _ = identify(t2, ev, len(GOATS), AssignParams(p_swap=s["p_swap"], accept=s["accept"]), contacts=con)
        ok = fausses = incertaines = prises = 0
        manque = Counter()
        for st, j, g in rows:
            lab = int(labels[st][j]) if j >= 0 else -1
            if lab == g:
                ok += 1
                continue
            manque[GOATS[g]] += 1
            if lab >= 0:
                fausses += 1
            elif j >= 0:
                incertaines += 1
                autres = [k for k in range(len(labels[st])) if k not in rattachees[st]]
                prises += any(int(labels[st][k]) == g for k in autres)
        res[f"acc{sec}"] = round(ok / len(rows), 3)
        res[f"fausses{sec}"] = fausses
        res[f"incertaines{sec}"] = incertaines
        res[f"prises_par_piste_non_annotee{sec}"] = prises
        if sec == 10:
            res["manquees10"] = " ".join(f"{k}:{v}" for k, v in sorted(manque.items()))
    return res


if __name__ == "__main__":
    pd.set_option("display.width", 300)
    pd.set_option("display.max_columns", 40)
    POLY = json.loads(Path(sys.argv[1]).read_text())["polygon"]
    charger()
    cfgs = [(m, e, f) for f in ("actuel", "contour") for e in ENSEMBLES for m in MODELES]
    with Pool(8) as pool:
        df = pd.DataFrame(pool.map(tache, cfgs, chunksize=1))
    df["score"] = df[["acc5", "acc10", "acc30"]].mean(axis=1).round(4)
    df.to_csv(R / "logs/diag/equilibrage_graines.csv", index=False)
    print(df.to_string(index=False))

    a = df[df.filtre == "actuel"]
    sc = {(r.modele, r.ensemble): r.score for r in a.itertuples()}
    moy = {(eq, e): np.mean([sc[(m, e)] for m in MODELES if EQUILIBRE[m] == eq]) for eq in (True, False) for e in ENSEMBLES}
    ecart = max(abs(sc[("selftrain_r1", "test")] - sc[("nobal_s1", "test")]), abs(sc[("bal_s0", "test")] - sc[("bal_s1", "test")]))
    gain = moy[(True, "test")] - moy[(False, "test")]
    adopt = gain > 0.0036 and gain > ecart and moy[(True, "val")] >= moy[(False, "val")]
    print(f"\nR7 : test, équilibré {moy[(True, 'test')]:.4f} contre {moy[(False, 'test')]:.4f} (gain {gain * 100:+.2f} points, "
          f"écart entre graines {ecart * 100:.2f} points) ; validation {moy[(True, 'val')]:.4f} contre "
          f"{moy[(False, 'val')]:.4f} : {'ADOPTER' if adopt else 'garder selftrain_r1'}")
