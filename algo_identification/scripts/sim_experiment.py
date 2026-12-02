"""Expériences simulées pour la couche d'identification (14 chèvres, une caméra).

A : comment la précision d'identité dépend de la fréquence à laquelle les marques sont lisibles (intervalle d'ancrage),
    de la qualité du classifieur de troupeau et du taux d'échange de pistes du suiveur,
    avec lissage hors ligne (forward-backward) ou filtrage en ligne (forward).
B : à quelle fréquence exécuter le classifieur de troupeau (« ré-identification ») : intervalles fixes ou
    déclenchement par événement avec plafond, à coût de calcul respectif.

Le simulateur est un jouet : ces chiffres vérifient le code et le protocole, pas de vraies chèvres.

Utilisation :  python scripts/sim_experiment.py --out results/sim_20261202 [--seeds 3] [--duration 1800]
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from goat_id import AssignParams, Evidence, MarkModel, classifier_loglr, detect_contacts, identify, identity_metrics  # noqa: E402
from goat_id.events import contacts_by_step  # noqa: E402
from goat_id.metrics import summarize_ttc, time_to_correction  # noqa: E402
from goat_id.simulate import SimConfig, simulate  # noqa: E402

READ_RATES = [1.0, 0.34, 0.17, 0.085, 0.042]     # ~5, 15, 30, 60, 120 s entre deux marques lisibles
CLASSIFIERS = {"none": None, "weak": 1.2, "medium": 2.5}
TRACKERS = {"good": 0.02, "poor": 0.15}             # probabilité d'échange à la fin d'un contact


def classifier_positions(sim, schedule: tuple[str, float]) -> list[tuple[int, int]]:
    tab, hz = sim.table, sim.cfg.step_hz
    kind, sec = schedule
    pos: list[tuple[int, int]] = []
    if kind == "every":
        stride = max(1, int(round(sec * hz)))
        for t in range(0, tab.T, stride):
            pos.extend((t, j) for j in range(len(tab.objs[t])))
        return pos
    # déclenché par événement : à la fin des contacts (et 2 s après), au début des pistes, et quand une piste
    # n'a pas été vérifiée depuis `sec` secondes
    events = contacts_by_step(detect_contacts(tab))
    tmax = int(round(sec * hz))
    delay = int(round(2 * hz))
    pending: dict[int, set[int]] = defaultdict(set)
    last: dict[int, int] = {}
    for t in range(tab.T):
        ids = tab.objs[t].tolist()
        for a, b in events.get(t, []):
            pending[t].update((a, b))
            pending[t + delay].update((a, b))
        want = pending.pop(t, set())
        for j, o in enumerate(ids):
            if o in want or o not in last or t - last[o] >= tmax:
                pos.append((t, j))
                last[o] = t
    return pos


def run(cfg: SimConfig, schedule: tuple[str, float] | None, smoothing: str, tau: float = 0.3) -> dict:
    sim = simulate(cfg)
    n = cfg.n_goats
    ev = Evidence(n)
    mm = MarkModel(sim.codes, sim.goat_codes, confusable=sim.confusable)
    for t, o, c, conf in sim.mark_reads:
        ev.add(t, o, mm.llr(c, conf))
    calls = 0
    cls_acc = math.nan
    if sim.cls_probs is not None and schedule is not None:
        hits = []
        for t, j in classifier_positions(sim, schedule):
            p = sim.cls_probs[t][j]
            ev.add(t, int(sim.table.objs[t][j]), classifier_loglr(p, tau))
            hits.append(int(np.argmax(p)) == int(sim.gt[t][j]))
            calls += 1
        cls_acc = float(np.mean(hits)) if hits else math.nan
    params = AssignParams(smoothing=smoothing)
    labels, _, _ = identify(sim.table, ev, n, params)
    m = identity_metrics(sim.gt, labels)
    m.update(summarize_ttc(time_to_correction(sim.table, sim.gt, labels, sim.swaps)))
    minutes = cfg.duration_s / 60
    m.update({
        "anchor_interval_s": sim.mean_anchor_interval_s(),
        "cls_top1": cls_acc,
        "cls_calls_per_goat_min": calls / n / minutes,
        "swaps_per_min": len(sim.swaps) / minutes,
    })
    return m


def mean_rows(rows: list[dict], keys: list[str]) -> list[dict]:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in keys)].append(r)
    out = []
    for k, rs in groups.items():
        agg = dict(zip(keys, k))
        for f in rs[0]:
            if f in keys or f == "seed":
                continue
            vals = np.array([r[f] for r in rs], dtype=float)
            fin = vals[np.isfinite(vals)]
            agg[f] = float(fin.mean()) if len(fin) else (math.inf if np.isinf(vals).any() else math.nan)
        agg["n_seeds"] = len(rs)
        out.append(agg)
    return out


def fmt(v) -> str:
    if isinstance(v, str):
        return v
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "–"
    if isinstance(v, float) and math.isinf(v):
        return "∞"
    if isinstance(v, float):
        return f"{v:.3f}" if abs(v) < 10 else f"{v:.1f}"
    return str(v)


def md_table(rows: list[dict], cols: list[str]) -> str:
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        lines.append("| " + " | ".join(fmt(r.get(c)) for c in cols) + " |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/sim")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--duration", type=float, default=1800.0)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    rows_a = []
    for tr_name, p_swap in TRACKERS.items():
        for cls_name, strength in CLASSIFIERS.items():
            for rate in READ_RATES:
                for smoothing in ("forward_backward", "forward"):
                    for seed in range(args.seeds):
                        cfg = SimConfig(duration_s=args.duration, read_rate_per_s=rate, cls_strength=strength,
                                        p_swap=p_swap, seed=seed)
                        m = run(cfg, ("every", 1.0) if strength is not None else None, smoothing)
                        rows_a.append({"tracker": tr_name, "classifier": cls_name, "read_rate": rate,
                                       "smoothing": smoothing, "seed": seed, **m})
    rows_b = []
    schedules = [("every", s) for s in (1, 5, 10, 30, 60)] + [("event", s) for s in (30, 60)]
    for tr_name, p_swap in TRACKERS.items():
        for sched in schedules:
            for seed in range(args.seeds):
                cfg = SimConfig(duration_s=args.duration, read_rate_per_s=0.085, cls_strength=CLASSIFIERS["medium"],
                                p_swap=p_swap, seed=seed)
                m = run(cfg, sched, "forward_backward")
                rows_b.append({"tracker": tr_name, "schedule": f"{sched[0]} {sched[1]:g}s", "seed": seed, **m})

    for name, rows in (("A_anchor_interval", rows_a), ("B_schedule", rows_b)):
        with (out / f"{name}_runs.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    agg_a = mean_rows(rows_a, ["tracker", "classifier", "read_rate", "smoothing"])
    agg_b = mean_rows(rows_b, ["tracker", "schedule"])
    cols_a = ["tracker", "classifier", "smoothing", "anchor_interval_s", "cls_top1", "swaps_per_min",
              "correct_time_fraction", "precision", "coverage", "ttc_median_s", "never_corrected"]
    cols_b = ["tracker", "schedule", "cls_calls_per_goat_min", "swaps_per_min", "correct_time_fraction",
              "precision", "coverage", "ttc_median_s", "never_corrected"]
    agg_a.sort(key=lambda r: (r["tracker"], r["classifier"], r["smoothing"], -r["read_rate"]))
    text = [
        "# Expériences d'identification simulées",
        "",
        f"{args.seeds} graines x {args.duration:.0f} s par configuration, 14 chèvres (2 non marquées), une caméra, 2 Hz.",
        "Simulateur jouet : ces chiffres testent le code et le protocole, pas de vraies chèvres.",
        "",
        "## A. Intervalle d'ancrage x classifieur x suiveur x lissage (classifieur évalué toutes les 1 s)",
        "",
        md_table(agg_a, cols_a),
        "",
        "## B. Calendrier du classifieur (marques toutes les ~60 s, classifieur moyen, forward-backward)",
        "",
        md_table(agg_b, cols_b),
        "",
        f"Durée d'exécution : {time.time() - t0:.0f} s.",
    ]
    (out / "summary.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    print("\n".join(text))


if __name__ == "__main__":
    main()
