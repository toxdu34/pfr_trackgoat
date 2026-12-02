"""Table par pas des objets suivis (une caméra)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class TrackTable:
    """Objets visibles à chaque pas de temps.

    objs[t]   : tableau d'entiers (K_t,), obj_ids SAM 3 présents au pas t, triés
    boxes[t]  : tableau de flottants (K_t, 4), xywh normalisé (x, y = coin supérieur gauche)
    scores[t] : tableau de flottants (K_t,), out_probs de SAM 3
    step_hz   : pas de temps par seconde
    frames[t] : indice de l'image vidéo source du pas t
    """

    step_hz: float
    objs: list[np.ndarray] = field(default_factory=list)
    boxes: list[np.ndarray] = field(default_factory=list)
    scores: list[np.ndarray] = field(default_factory=list)
    frames: list[int] = field(default_factory=list)

    @property
    def T(self) -> int:
        return len(self.objs)

    def append(self, objs, boxes, scores, frame: int | None = None) -> None:
        objs = np.asarray(objs, dtype=np.int64).reshape(-1)
        boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
        scores = np.asarray(scores, dtype=np.float64).reshape(-1)
        order = np.argsort(objs, kind="stable")
        self.objs.append(objs[order])
        self.boxes.append(boxes[order])
        self.scores.append(scores[order])
        self.frames.append(len(self.frames) if frame is None else int(frame))

    def col(self, t: int, obj: int) -> int:
        """Position de obj dans objs[t], ou -1 s'il est absent."""
        ids = self.objs[t]
        i = int(np.searchsorted(ids, obj))
        return i if i < len(ids) and ids[i] == obj else -1

    def all_obj_ids(self) -> np.ndarray:
        if not self.objs:
            return np.zeros(0, dtype=np.int64)
        return np.unique(np.concatenate(self.objs))

    def seconds(self, t: int) -> float:
        return t / self.step_hz
