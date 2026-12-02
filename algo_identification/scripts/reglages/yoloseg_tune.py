"""R5 — Pistes YOLO-seg + classifieur auto-entraîné : raccord des pistes coupées, réglages des contacts, analyse des erreurs.

Grille sur les minutes de test (40–59) : fenêtre de raccord {0, 10, 25, 50} pas × p_swap {0,02 ; 0,05 ; 0,1 ; 0,2}
× regroupement des contacts {5, 10} × durée minimale d'un contact {3, 5}, soit 64 réglages, avec tau = 0,3 et
accept = 0,5. Calendriers : toutes les 5, 10, 30 s, et « new+30 » (toutes les 30 s plus un appel à la naissance
de chaque piste).

Règle de choix, fixée avant de lire la validation : sur le test, meilleure moyenne des exactitudes à 5, 10 et 30 s
(lissage avant-arrière). La validation (minutes 34–39) n'est calculée que pour ce réglage et pour le préréglage
« yolo » d'alors. Les erreurs du test sont ensuite classées : chèvre non détectée, étiquette fausse, « incertain »
sur une piste qui n'a reçu aucun appel du classifieur, ou « incertain » malgré des appels.
Sortie : logs/diag/yoloseg_grid_test.csv (copie dans docs/reglages/).

Utilisation (machine de calcul) : GOAT_ROOT=/root/goat-id python yoloseg_tune.py
"""
import itertools
import os
import sys
import time
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[2]))
sys.path.insert(0, str(HERE.parents[1]))
from scipy.optimize import linear_sum_assignment  # noqa: E402
from e2e_identify import filter_table, load_tracks, schedule_mask, to_full  # noqa: E402
from sam3_eval_chunks import box_iou  # noqa: E402
from goat_id import AssignParams, Evidence, TrackTable, classifier_loglr, detect_contacts, identify  # noqa: E402

R = Path(os.environ.get("GOAT_ROOT", "/root/goat-id"))
ANN = pd.read_parquet(R / "data/annotations_interieur_ch1_main_20250602180000_20250602190000_5x.parquet")
GOATS = sorted(ANN.goat_id.unique())
GI = {g: i for i, g in enumerate(GOATS)}
SETS = {"test40_59": ("work/yoloseg_ch1_18h", "results/e2e_yoloseg_selftrain_ch1_18h/probs.npz", range(40, 60)),
        "val34_39": ("work/yoloseg_ch1_18h_val", "results/e2e_yoloseg_selftrain_val34_39/probs.npz", range(34, 40))}
DEFAULT = (0, 0.2, 5, 5)  # fenêtre de raccord (pas), p_swap, regroupement, durée minimale = préréglage « yolo »
GAPS, PSWAPS, MERGES, MINS = (0, 10, 25, 50), (0.02, 0.05, 0.1, 0.2), (5, 10), (3, 5)
SCHED = ("every5", "every10", "every30", "new+30")
CACHE = {}


def stitch(t, probs, gap):
    """Raccorde une piste qui se termine à une piste qui commence au plus `gap` pas plus tard, si le centre de la
    nouvelle boîte est à moins d'une taille de boîte du dernier centre (glouton : plus petit écart, puis plus proche).
    Renvoie (table, probabilités réordonnées, nombre de raccords)."""
    if gap <= 0:
        return t, probs, 0
    first, last, starts = {}, {}, defaultdict(list)
    for s in range(t.T):
        for o, b in zip(t.objs[s].tolist(), t.boxes[s]):
            if o not in first:
                first[o] = (s, b)
                starts[s].append(o)
            last[o] = (s, b)
    cands = []
    for a, (ea, ba) in last.items():
        ca, size = ba[:2] + ba[2:] / 2, max(ba[2], ba[3])
        for s in range(ea + 1, ea + gap + 1):
            for b in starts.get(s, []):
                bb = first[b][1]
                d = float(np.hypot(*(ca - (bb[:2] + bb[2:] / 2))))
                if d <= size:
                    cands.append((s - ea, d, a, b))
    cands.sort()
    succ, pred = {}, {}
    for _, _, a, b in cands:
        if a not in succ and b not in pred:
            succ[a], pred[b] = b, a
    root = {}

    def find(o):
        if o not in root:
            r = o
            while r in pred:
                r = pred[r]
            root[o] = r
        return root[o]

    out = TrackTable(step_hz=t.step_hz)
    out.tracker = getattr(t, "tracker", "yolo")
    newp = []
    for s in range(t.T):
        ids = np.array([find(o) for o in t.objs[s].tolist()], dtype=np.int64)
        order = np.argsort(ids, kind="stable")
        out.append(ids[order], np.asarray(t.boxes[s]).reshape(-1, 4)[order], np.asarray(t.scores[s])[order],
                   frame=t.frames[s])
        newp.append(probs[s][order])
    return out, newp, len(succ)


def match(meta, t):
    """Chèvres annotées -> (pas, colonne ou -1, indice de la chèvre), même appariement que e2e_identify.evaluate."""
    pos = {f: s for s, f in enumerate(t.frames)}
    rows = []
    for vf, g in ANN.groupby("video_frame"):
        if vf not in pos:
            continue
        s = pos[vf]
        sb = np.array([to_full(meta, b) for b in t.boxes[s]]).reshape(-1, 4)
        iou = box_iou(g[["x", "y", "w", "h"]].to_numpy(float), sb)
        hit = {}
        if iou.size:
            r, c = linear_sum_assignment(-iou)
            hit = {i: j for i, j in zip(r, c) if iou[i, j] >= 0.3}
        for i, goat in enumerate(g.goat_id):
            rows.append((s, hit.get(i, -1), GI[goat]))
    return rows


def data(name, gap):
    key = (name, gap)
    if key not in CACHE:
        if (name, 0) not in CACHE:
            d, p, rng = SETS[name]
            meta, t = load_tracks(R / "work/chunks_ch1_18h", R / d, list(rng))
            t.masks = None
            probs = list(np.load(R / p, allow_pickle=True)["probs"])
            t, keep = filter_table(meta, t, hull_slack=20.0)
            probs = [q[k] for q, k in zip(probs, keep)]
            CACHE[(name, 0)] = (meta, t, probs, 0, match(meta, t))
        meta, t, probs, _, _ = CACHE[(name, 0)]
        t2, p2, links = stitch(t, probs, gap)
        CACHE[key] = (meta, t2, p2, links, match(meta, t2))
    return CACHE[key]


def masks_for(t, sched, con, annotated):
    if sched.startswith("every"):
        return schedule_mask(t, "every", float(sched[5:]), con)
    # « new+30 » : toutes les 30 s, plus un appel sur chaque piste au premier pas de la grille d'une seconde (où le
    # classifieur a été exécuté), en évitant les instants annotés : l'image évaluée n'est jamais celle classée
    m = schedule_mask(t, "every", 30.0, con)
    seen = set()
    for s in range(t.T):
        if s % 5 or s in annotated:
            continue
        for j, o in enumerate(t.objs[s].tolist()):
            if o not in seen:
                seen.add(o)
                m[s][j] = True
    return m


def run_one(t, probs, con, p_swap, sched, annotated):
    m = masks_for(t, sched, con, annotated)
    ev, calls = Evidence(len(GOATS)), 0
    for s in range(t.T):
        for j in np.flatnonzero(m[s]):
            ev.add(s, int(t.objs[s][j]), classifier_loglr(probs[s][j], 0.3))
            calls += 1
    labels, _, _ = identify(t, ev, len(GOATS), AssignParams(p_swap=p_swap), contacts=con)
    return labels, ev, calls


def task(cfg):
    name, gap, p_swap, merge, mins = cfg
    meta, t, probs, links, rows = data(name, gap)
    con = detect_contacts(t, min_steps=mins, merge_gap=merge)
    annotated = {s for s, _, _ in rows}
    minutes, ntr = t.T / t.step_hz / 60, np.mean([len(o) for o in t.objs])
    res = {"set": name, "gap": gap, "p_swap": p_swap, "merge": merge, "min_steps": mins, "links": links,
           "tracks": len(t.all_obj_ids()), "contacts_min": round(len(con) / minutes, 1)}
    for sc in SCHED:
        labels, _, calls = run_one(t, probs, con, p_swap, sc, annotated)
        ok = lab = 0
        for s, j, g in rows:
            if j >= 0:
                lab += int(labels[s][j]) >= 0
                ok += int(labels[s][j]) == g
        res[f"acc_{sc}"] = round(ok / len(rows), 3)
        res[f"prec_{sc}"] = round(ok / max(lab, 1), 3)
        res[f"calls_{sc}"] = round(calls / minutes / max(ntr, 1), 1)
    return res


def breakdown(args):
    name, (gap, p_swap, merge, mins), sc = args
    meta, t, probs, _, rows = data(name, gap)
    con = detect_contacts(t, min_steps=mins, merge_gap=merge)
    labels, ev, _ = run_one(t, probs, con, p_swap, sc, {s for s, _, _ in rows})
    life, ncalls, touch = {}, defaultdict(int), defaultdict(list)
    for s in range(t.T):
        for o in t.objs[s].tolist():
            life[o] = (life.get(o, (s, s))[0], s)
    for (_, o) in ev._d:
        ncalls[o] += 1
    for te, a, b in con:
        touch[a].append(te)
        touch[b].append(te)
    out = []
    for s, j, g in rows:
        if j < 0:
            out.append({"status": "miss"})
            continue
        o, lab = int(t.objs[s][j]), int(labels[s][j])
        st = "ok" if lab == g else ("wrong" if lab >= 0 else ("uncertain_no_call" if ncalls[o] == 0 else "uncertain"))
        a, b = life[o]
        out.append({"status": st, "step": s, "goat": GOATS[g], "said": GOATS[lab] if lab >= 0 else "-",
                    "track_s": round((b - a + 1) / 5, 1), "age_s": round((s - a) / 5, 1), "left_s": round((b - s) / 5, 1),
                    "calls": ncalls[o], "clf_ok": int(np.argmax(probs[s][j]) == g),
                    "contact_10s": int(any(abs(te - s) <= 50 for te in touch[o]))})
    return pd.DataFrame(out)


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    t0 = time.time()
    for n in SETS:
        for g in GAPS:
            data(n, g)  # chargé une fois dans le processus parent, partagé par les processus fils
    print(f"chargé en {time.time() - t0:.0f} s ; raccords par fenêtre (test) :",
          {g: CACHE[("test40_59", g)][3] for g in GAPS}, "| pistes :",
          {g: len(CACHE[("test40_59", g)][1].all_obj_ids()) for g in GAPS}, flush=True)

    cfgs = [("test40_59", *c) for c in itertools.product(GAPS, PSWAPS, MERGES, MINS)]
    with Pool(30) as pool:
        df = pd.DataFrame(pool.map(task, cfgs, chunksize=1))
    df["score"] = df[["acc_every5", "acc_every10", "acc_every30"]].mean(axis=1).round(4)
    df.to_csv(R / "logs/diag/yoloseg_grid_test.csv", index=False)
    print(f"grille terminée en {time.time() - t0:.0f} s")
    cols = ["gap", "p_swap", "merge", "min_steps", "links", "contacts_min", "score",
            "acc_every5", "acc_every10", "acc_every30", "acc_new+30", "calls_new+30",
            "prec_every5", "prec_every30"]
    print("== test, préréglage actuel")
    d0 = df[(df["gap"] == DEFAULT[0]) & (df["p_swap"] == DEFAULT[1]) & (df["merge"] == DEFAULT[2])
            & (df["min_steps"] == DEFAULT[3])]
    print(d0[cols].to_string(index=False))
    print("== test, 12 meilleurs")
    ranked = df.sort_values(["score", "gap", "p_swap"], ascending=[False, True, False])
    print(ranked[cols].head(12).to_string(index=False))
    print("== test, meilleur par fenêtre de raccord")
    print(ranked.groupby("gap").head(1)[cols].to_string(index=False))
    print("== test, effet de chaque réglage (score moyen sur les autres)")
    for c in ("gap", "p_swap", "merge", "min_steps"):
        print(c, df.groupby(c).score.mean().round(4).to_dict())
    b = ranked.iloc[0]
    chosen = (int(b["gap"]), float(b["p_swap"]), int(b["merge"]), int(b["min_steps"]))
    print("choisi (fenêtre, p_swap, regroupement, durée minimale) :", chosen)

    with Pool(2) as pool:
        val = pd.DataFrame(pool.map(task, [("val34_39", *DEFAULT), ("val34_39", *chosen)]))
    val["score"] = val[["acc_every5", "acc_every10", "acc_every30"]].mean(axis=1).round(4)
    print("== validation : préréglage actuel, puis réglage choisi")
    print(val[cols].to_string(index=False))

    jobs = [("test40_59", cfg, sc) for cfg in dict.fromkeys([DEFAULT, chosen]) for sc in ("every5", "every30")]
    with Pool(4) as pool:
        dfs = pool.map(breakdown, jobs)
    for (name, cfg, sc), d in zip(jobs, dfs):
        print(f"== erreurs, test, {'préréglage' if cfg == DEFAULT else 'choisi'} {cfg}, {sc}")
        print(d.status.value_counts().to_dict())
        bad = d[~d.status.isin(["ok", "miss"])]
        if len(bad):
            print(bad.groupby("status")[["track_s", "age_s", "left_s", "calls", "clf_ok", "contact_10s"]]
                  .agg(["median", "mean"]).round(2).to_string())
            print(bad.sort_values(["status", "step"]).to_string(index=False))
    print(f"terminé en {time.time() - t0:.0f} s")
