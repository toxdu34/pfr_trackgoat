"""Métriques d'identité sur des entrées (pas, piste)."""

from __future__ import annotations

import math

import numpy as np

from .tracks import TrackTable


def identity_metrics(gt: list[np.ndarray], pred: list[np.ndarray]) -> dict:
    """gt[t][j], pred[t][j] : indice de chèvre ou -1.

    correct_time_fraction : part des (chèvre, pas) de la vérité terrain étiquetés avec la bonne chèvre
    precision             : part des étiquettes produites qui sont correctes
    coverage              : part des (chèvre, pas) de la vérité terrain ayant reçu une étiquette
    micro_f1              : 2TP / (2TP + FP + FN) ; une mauvaise étiquette compte comme FP et FN
    """
    n_gt = n_pred = tp = fp = fn = 0
    for g, p in zip(gt, pred):
        valid = g >= 0
        out = p >= 0
        right = (p == g) & valid
        n_gt += int(valid.sum())
        n_pred += int(out.sum())
        tp += int(right.sum())
        fp += int((out & ~right).sum())
        fn += int((valid & ~right).sum())
    return {
        "correct_time_fraction": tp / n_gt if n_gt else math.nan,
        "precision": tp / n_pred if n_pred else math.nan,
        "coverage": n_pred / n_gt if n_gt else math.nan,
        "micro_f1": 2 * tp / (2 * tp + fp + fn) if (tp + fp + fn) else math.nan,
    }


def time_to_correction(table: TrackTable, gt: list[np.ndarray], pred: list[np.ndarray],
                       swaps: list[tuple[int, int, int]], horizon_s: float = 600.0) -> list[float]:
    """Pour chaque échange réel du suivi (t, a, b) : secondes jusqu'à ce que les deux pistes portent la bonne étiquette.

    Renvoie math.inf si la correction n'a pas lieu dans l'horizon ou avant la fin des deux pistes.
    """
    horizon = int(horizon_s * table.step_hz)
    out = []
    for t0, a, b in swaps:
        res = math.inf
        for t in range(t0, min(table.T, t0 + horizon)):
            ok, present = True, False
            for o in (a, b):
                j = table.col(t, o)
                if j < 0:
                    continue
                present = True
                if pred[t][j] != gt[t][j]:
                    ok = False
            if not present:
                break
            if ok:
                res = (t - t0) / table.step_hz
                break
        out.append(res)
    return out


def summarize_ttc(ttc: list[float]) -> dict:
    if not ttc:
        return {"n_swaps": 0, "ttc_median_s": math.nan, "never_corrected": math.nan}
    arr = np.array(ttc, dtype=float)
    finite = arr[np.isfinite(arr)]
    return {
        "n_swaps": len(arr),
        "ttc_median_s": float(np.median(finite)) if len(finite) else math.inf,
        "never_corrected": float(np.mean(~np.isfinite(arr))),
    }
