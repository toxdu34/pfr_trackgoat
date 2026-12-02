"""Simulateur simplifié d'une caméra sur un enclos de N chèvres, pour tester la couche d'identification.

Il produit ce que produira la vraie chaîne : une TrackTable comme issue de SAM 3
(avec des échanges d'identité occasionnels lors des contacts et une
fragmentation des pistes), des lectures de marques éparses et, facultativement,
un classifieur à ensemble fermé bruité. Les chiffres obtenus testent le code et
le protocole expérimental ; ils ne disent rien des vraies chèvres.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .events import _close_pairs
from .tracks import TrackTable

LIE, STAND, WALK = 0, 1, 2

DEFAULT_CODES = ["V", "T", "T1", "13", "31", "1", "7", "A", "H", "8", "3", "X", "K", "N"]
DEFAULT_CONFUSABLE = {"T": "T1", "T1": "T", "13": "31", "31": "13", "1": "7", "7": "1",
                      "8": "3", "3": "8", "V": "N", "N": "V", "X": "K", "K": "X", "A": "H", "H": "A"}


@dataclass
class SimConfig:
    n_goats: int = 14
    n_unmarked: int = 2
    pen_w: float = 12.0
    pen_h: float = 6.0
    step_hz: float = 2.0
    duration_s: float = 1800.0
    # comportement (taux par seconde)
    rate_lie_to_stand: float = 1 / 900
    rate_stand_to_lie: float = 1 / 600
    rate_stand_to_walk: float = 1 / 30
    rate_walk_to_stand: float = 1 / 10
    walk_speed: float = 0.4
    turn_sd: float = 0.6
    feed_every_s: float = 600.0
    feed_len_s: float = 120.0
    # géométrie (mètres -> boîtes normalisées)
    body_len: float = 1.1
    body_wid: float = 0.45
    box_h_stand: float = 0.14
    box_h_lie: float = 0.08
    contact_gap: float = 0.005
    # comportement du suivi
    p_swap: float = 0.15
    track_loss_per_s: float = 1 / 900
    loss_gap_s: tuple[float, float] = (1.0, 8.0)
    # lecteur de marques
    read_rate_per_s: float = 0.2
    p_read_error: float = 0.03
    false_read_rate_per_s: float = 0.002
    # classifieur de substitution (None = pas de classifieur)
    cls_strength: float | None = None
    cls_noise: float = 1.0
    cls_rho_per_s: float = 0.95
    seed: int = 0


@dataclass
class SimResult:
    cfg: SimConfig
    table: TrackTable
    gt: list[np.ndarray]
    swaps: list[tuple[int, int, int]]
    mark_reads: list[tuple[int, int, int, float]]
    codes: list[str]
    goat_codes: list[str | None]
    confusable: dict[str, str]
    cls_probs: list[np.ndarray] | None = None
    reads_per_goat: np.ndarray = field(default_factory=lambda: np.zeros(0))

    def mean_anchor_interval_s(self) -> float:
        marked = [g for g, c in enumerate(self.goat_codes) if c is not None]
        n = self.reads_per_goat[marked]
        return float(self.cfg.duration_s / max(n.mean(), 1e-9))


def _boxes(pos, theta, state, cfg: SimConfig) -> np.ndarray:
    w = (np.abs(np.cos(theta)) * cfg.body_len + np.abs(np.sin(theta)) * cfg.body_wid) / cfg.pen_w
    h = np.where(state == LIE, cfg.box_h_lie, cfg.box_h_stand)
    cx, cy = pos[:, 0] / cfg.pen_w, pos[:, 1] / cfg.pen_h
    return np.stack([cx - w / 2, cy - h / 2, w, h], axis=1)


def simulate(cfg: SimConfig) -> SimResult:
    rng = np.random.default_rng(cfg.seed)
    n = cfg.n_goats
    dt = 1.0 / cfg.step_hz
    T = int(round(cfg.duration_s * cfg.step_hz))
    W, H = cfg.pen_w, cfg.pen_h

    goat_codes: list[str | None] = list(DEFAULT_CODES[:n])
    for g in rng.choice(n, size=cfg.n_unmarked, replace=False):
        goat_codes[g] = None
    codes = [c for c in goat_codes if c is not None]
    code_idx = {c: i for i, c in enumerate(codes)}

    pos = rng.uniform([0.5, 0.5], [W - 0.5, H - 0.5], size=(n, 2))
    theta = rng.uniform(-np.pi, np.pi, n)
    state = rng.choice([LIE, STAND, WALK], size=n, p=[0.4, 0.4, 0.2])
    obj_of = np.arange(n, dtype=np.int64)
    next_id = n
    hidden_until = np.full(n, -1)
    in_contact: set[tuple[int, int]] = set()
    z = rng.normal(size=(n, n))
    rho = cfg.cls_rho_per_s ** dt

    table = TrackTable(step_hz=cfg.step_hz)
    gt: list[np.ndarray] = []
    swaps: list[tuple[int, int, int]] = []
    reads: list[tuple[int, int, int, float]] = []
    reads_per_goat = np.zeros(n)
    cls_probs: list[np.ndarray] | None = [] if cfg.cls_strength is not None else None

    for t in range(T):
        feeding = (t * dt) % cfg.feed_every_s < cfg.feed_len_s
        # comportement
        r = rng.random(n)
        for g in range(n):
            if state[g] == LIE:
                if r[g] < cfg.rate_lie_to_stand * dt * (5 if feeding else 1):
                    state[g] = STAND
            elif state[g] == STAND:
                p_walk = cfg.rate_stand_to_walk * dt * (3 if feeding else 1)
                p_lie = cfg.rate_stand_to_lie * dt * (0.2 if feeding else 1)
                if r[g] < p_walk:
                    state[g] = WALK
                elif r[g] < p_walk + p_lie:
                    state[g] = LIE
            elif r[g] < cfg.rate_walk_to_stand * dt * (0.5 if feeding else 1):
                state[g] = STAND
        # déplacement
        walk = state == WALK
        theta[walk] += rng.normal(0, cfg.turn_sd * np.sqrt(dt), int(walk.sum()))
        if feeding:
            target = np.arctan2(H - 0.6 - pos[:, 1], 0.3 * np.sign(W / 2 - pos[:, 0]) + 1e-6)
            diff = np.angle(np.exp(1j * (target - theta)))
            theta[walk] += 0.3 * diff[walk]
        step = cfg.walk_speed * dt
        pos[walk, 0] += step * np.cos(theta[walk])
        pos[walk, 1] += step * np.sin(theta[walk])
        for d, lim in ((0, W), (1, H)):
            lo, hi = pos[:, d] < 0.3, pos[:, d] > lim - 0.3
            pos[lo, d], pos[hi, d] = 0.3, lim - 0.3
            if d == 0:
                theta[lo | hi] = np.pi - theta[lo | hi]
            else:
                theta[lo | hi] = -theta[lo | hi]
        boxes = _boxes(pos, theta, state, cfg)

        # perte de piste / réapparition sous un nouvel obj_id SAM 3
        for g in range(n):
            if obj_of[g] >= 0 and rng.random() < cfg.track_loss_per_s * dt:
                gap = rng.uniform(*cfg.loss_gap_s)
                hidden_until[g] = t + int(round(gap * cfg.step_hz))
                obj_of[g] = -1
            elif obj_of[g] < 0 and t > hidden_until[g]:
                obj_of[g] = next_id
                next_id += 1
        visible = np.flatnonzero(obj_of >= 0)

        # contacts entre chèvres visibles ; le suivi peut échanger les identifiants à la fin d'un contact
        now = {(int(visible[i]), int(visible[j])) for i, j in
               _close_pairs(np.arange(len(visible)), boxes[visible], cfg.contact_gap)}
        for gi, gj in in_contact - now:
            if obj_of[gi] >= 0 and obj_of[gj] >= 0 and rng.random() < cfg.p_swap:
                a, b = int(obj_of[gi]), int(obj_of[gj])
                obj_of[gi], obj_of[gj] = b, a
                swaps.append((t, min(a, b), max(a, b)))
        in_contact = now

        ids = obj_of[visible]
        order = np.argsort(ids)
        vis_sorted = visible[order]
        table.append(ids[order], boxes[vis_sorted], np.full(len(ids), 0.9))
        gt.append(vis_sorted.astype(np.int64))

        # lectures de marques
        for g in vis_sorted:
            obj = int(obj_of[g])
            if goat_codes[g] is None:
                if rng.random() < cfg.false_read_rate_per_s * dt:
                    reads.append((t, obj, int(rng.integers(len(codes))), float(rng.beta(2, 5))))
                continue
            f_post = {LIE: 0.15, STAND: 1.0, WALK: 0.5}[int(state[g])]
            c = np.cos(theta[g])
            f_side = 1.0 if c > 0.3 else (0.2 if c > -0.3 else 0.02)
            f_pos = 1.0 if pos[g, 0] > W / 2 else 0.4
            p_read = 1.0 - np.exp(-cfg.read_rate_per_s * dt * f_post * f_side * f_pos)
            if rng.random() < p_read:
                true_c = goat_codes[g]
                if rng.random() < 1 - cfg.p_read_error:
                    ci, conf = code_idx[true_c], float(rng.beta(8, 2))
                else:
                    partner = DEFAULT_CONFUSABLE.get(true_c)
                    if partner in code_idx and rng.random() < 0.7:
                        ci = code_idx[partner]
                    else:
                        ci = int(rng.choice([i for i in range(len(codes)) if i != code_idx[true_c]]))
                    conf = float(rng.beta(3, 3))
                reads.append((t, obj, ci, conf))
                reads_per_goat[g] += 1

        # classifieur à ensemble fermé de substitution, avec erreurs corrélées dans le temps
        if cls_probs is not None:
            z = rho * z + np.sqrt(1 - rho ** 2) * rng.normal(size=(n, n))
            logits = cfg.cls_noise * z[vis_sorted]
            logits[np.arange(len(vis_sorted)), vis_sorted] += cfg.cls_strength
            e = np.exp(logits - logits.max(axis=1, keepdims=True))
            cls_probs.append(e / e.sum(axis=1, keepdims=True))

    return SimResult(cfg=cfg, table=table, gt=gt, swaps=swaps, mark_reads=reads, codes=codes,
                     goat_codes=goat_codes, confusable=DEFAULT_CONFUSABLE, cls_probs=cls_probs,
                     reads_per_goat=reads_per_goat)
