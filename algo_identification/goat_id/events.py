"""Événements à risque : moments où le suivi a pu échanger deux identités."""

from __future__ import annotations

import numpy as np

from .tracks import TrackTable


def _close_pairs(ids: np.ndarray, boxes: np.ndarray, gap: float) -> set[tuple[int, int]]:
    k = len(ids)
    if k < 2:
        return set()
    x1, y1 = boxes[:, 0], boxes[:, 1]
    x2, y2 = x1 + boxes[:, 2], y1 + boxes[:, 3]
    dx = np.maximum(0.0, np.maximum(x1[:, None], x1[None, :]) - np.minimum(x2[:, None], x2[None, :]))
    dy = np.maximum(0.0, np.maximum(y1[:, None], y1[None, :]) - np.minimum(y2[:, None], y2[None, :]))
    close = (dx <= gap) & (dy <= gap)
    ii, jj = np.nonzero(np.triu(close, k=1))
    return {(int(ids[i]), int(ids[j])) for i, j in zip(ii, jj)}


def detect_contacts(table: TrackTable, gap: float = 0.005, min_steps: int = 1,
                    merge_gap: int = 0) -> list[tuple[int, int, int]]:
    """Contact = deux boîtes se chevauchent ou sont plus proches que `gap` (unités normalisées).

    Renvoie des événements (t_end, a, b) avec a < b : t_end est le premier pas
    où la paire n'est plus en contact (séparation, ou disparition de l'une).
    Les contacts encore ouverts à la fin de la table ne sont pas signalés.

    merge_gap : une paire qui se sépare puis se retouche en au plus `merge_gap` pas compte comme un
    seul contact. Les boîtes de deux chèvres couchées côte à côte oscillent autour du seuil ; sans
    cette fusion, chaque oscillation produit un événement, donc une occasion d'échange dans le HMM.
    """
    open_since: dict[tuple[int, int], int] = {}
    last_seen: dict[tuple[int, int], int] = {}
    events: list[tuple[int, int, int]] = []
    for t in range(table.T):
        now = _close_pairs(table.objs[t], table.boxes[t], gap)
        present = {int(o) for o in table.objs[t]}
        for pair in now:
            open_since.setdefault(pair, t)
            last_seen[pair] = t
        for pair in [p for p in open_since if p not in now]:
            gone = pair[0] not in present or pair[1] not in present
            if not gone and t - last_seen[pair] <= merge_gap:
                continue  # séparation brève : le contact reste ouvert
            if last_seen[pair] + 1 - open_since[pair] >= min_steps:
                events.append((last_seen[pair] + 1, pair[0], pair[1]))
            del open_since[pair], last_seen[pair]
    events.sort()
    return events


def contacts_by_step(events: list[tuple[int, int, int]]) -> dict[int, list[tuple[int, int]]]:
    out: dict[int, list[tuple[int, int]]] = {}
    for t, a, b in events:
        out.setdefault(t, []).append((a, b))
    return out
