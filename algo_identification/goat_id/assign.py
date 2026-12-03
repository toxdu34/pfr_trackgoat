"""Attribution des identités de chèvres aux pistes.

Modèle (d'après Ngo Bibinbe et al. 2025, adapté aux pistes SAM 3) :
- un HMM par chèvre g ; l'état caché au pas t indique quelle piste porte g,
  ou ABSENT (non visible / piste perdue) ;
- les transitions viennent du suivi : rester sur la même piste, passer
  éventuellement à une piste avec laquelle elle était en contact (risque
  d'échange d'identité), passer le relais à une piste qui démarre quand la
  précédente se termine, entrer depuis ABSENT ;
- les émissions sont les rapports de log-vraisemblance des indices pour
  « cette piste est g » ;
- passe avant-arrière par chèvre, puis à chaque pas une affectation hongroise
  entre chèvres et pistes impose « une chèvre par piste, une piste par
  chèvre », avec une passe d'exclusion facultative (si les autres chèvres sont
  placées, la dernière piste libre est probablement la chèvre restante).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from .events import contacts_by_step, detect_contacts
from .evidence import Evidence
from .tracks import TrackTable


@dataclass
class AssignParams:
    p_swap: float = 0.2        # prob. que l'identité soit passée au partenaire de contact à la fin du contact
    p_leave: float = 1e-4      # prob. par pas qu'une chèvre quitte une piste encore active (robustesse)
    p_handover: float = 0.5    # fin de piste -> la chèvre passe à une piste démarrant au même pas
    p_enter: float = 0.3       # ABSENT -> une des pistes démarrant à ce pas
    p_absent0: float = 0.02    # prob. a priori d'être absente au pas 0
    accept: float = 0.5        # probabilité a posteriori minimale pour produire une étiquette
    exclusion: bool = True
    smoothing: str = "forward_backward"  # ou "forward" (en ligne, causal)
    contact_gap: float = 0.005  # pour detect_contacts quand les contacts ne sont pas fournis


def _transition(prev_ids: np.ndarray, cur_ids: np.ndarray, contacts_t, p: AssignParams) -> np.ndarray:
    kp, kc = len(prev_ids), len(cur_ids)
    A = np.zeros((kp + 1, kc + 1))
    cur_pos = {int(o): j for j, o in enumerate(cur_ids)}
    prev_set = {int(o) for o in prev_ids}
    new = [j for j, o in enumerate(cur_ids) if int(o) not in prev_set]
    partners: dict[int, list[int]] = {}
    for a, b in contacts_t:
        partners.setdefault(a, []).append(b)
        partners.setdefault(b, []).append(a)
    for i, o in enumerate(prev_ids):
        o = int(o)
        j = cur_pos.get(o)
        if j is not None:
            targets = [cur_pos[b] for b in partners.get(o, []) if b in cur_pos]
            swap = min(p.p_swap * len(targets), 0.5) if targets else 0.0
            A[i, j] = 1.0 - p.p_leave - swap
            for jt in targets:
                A[i, jt] += swap / len(targets)
            A[i, kc] += p.p_leave
        elif new:
            for jn in new:
                A[i, jn] += p.p_handover / len(new)
            A[i, kc] += 1.0 - p.p_handover
        else:
            A[i, kc] = 1.0
    if new:
        for jn in new:
            A[kp, jn] += p.p_enter / len(new)
        A[kp, kc] = 1.0 - p.p_enter
    else:
        A[kp, kc] = 1.0
    return A


def _emission(t: int, ids: np.ndarray, evidence: Evidence, n: int) -> np.ndarray:
    E = np.ones((n, len(ids) + 1))
    for j, o in enumerate(ids):
        v = evidence.get(t, int(o))
        if v is not None:
            E[:, j] = np.exp(v)
    return E


def _forward(table: TrackTable, evidence: Evidence, contacts: list[tuple[int, int, int]], n_goats: int,
             p: AssignParams) -> tuple[list[np.ndarray], list, list]:
    """Passe avant : alphas normalisés, matrices de transition et d'émission de chaque pas (pour les passes arrière)."""
    T = table.T
    by_step = contacts_by_step(contacts)
    ids0 = table.objs[0]
    k0 = len(ids0)
    prior = np.zeros((n_goats, k0 + 1))
    if k0:
        prior[:, :k0] = (1.0 - p.p_absent0) / k0
        prior[:, k0] = p.p_absent0
    else:
        prior[:, 0] = 1.0
    E = _emission(0, ids0, evidence, n_goats)
    a = prior * E
    a /= a.sum(axis=1, keepdims=True)
    alphas, As, Es = [a], [None], [E]
    for t in range(1, T):
        A = _transition(table.objs[t - 1], table.objs[t], by_step.get(t, []), p)
        E = _emission(t, table.objs[t], evidence, n_goats)
        a = (alphas[-1] @ A) * E
        a /= a.sum(axis=1, keepdims=True)
        alphas.append(a)
        As.append(A)
        Es.append(E)
    return alphas, As, Es


def posteriors(table: TrackTable, evidence: Evidence, contacts: list[tuple[int, int, int]],
               n_goats: int, params: AssignParams | None = None) -> list[np.ndarray]:
    """gamma[t] a la forme (N, K_t + 1) : P(la chèvre g est sur la piste k au pas t) ; dernière colonne = ABSENT."""
    p = params or AssignParams()
    T = table.T
    if T == 0:
        return []
    alphas, As, Es = _forward(table, evidence, contacts, n_goats, p)
    if p.smoothing == "forward":
        return alphas
    gammas: list[np.ndarray] = [None] * T  # type: ignore[list-item]
    b = np.ones_like(alphas[-1])
    g = alphas[-1] * b
    gammas[-1] = g / g.sum(axis=1, keepdims=True)
    for t in range(T - 1, 0, -1):
        b = (Es[t] * b) @ As[t].T
        b /= b.sum(axis=1, keepdims=True)
        g = alphas[t - 1] * b
        gammas[t - 1] = g / g.sum(axis=1, keepdims=True)
    return gammas


def posteriors_lag(table: TrackTable, evidence: Evidence, contacts: list[tuple[int, int, int]], n_goats: int,
                   lags: list[int], params: AssignParams | None = None, steps=None) -> dict[int, dict[int, np.ndarray]]:
    """Lissage à retard fixe, pour un affichage en temps réel avec un retard : {lag: {t: gamma_t}}, où gamma_t utilise
    les indices jusqu'au pas t + lag. lag = 0 redonne la passe avant ; lag ≥ T, l'avant-arrière.

    Calculé seulement aux pas `steps` (tous par défaut) : une passe avant, puis une courte passe arrière par pas,
    d'où un coût proportionnel à len(steps) × lag.
    """
    p = params or AssignParams()
    T = table.T
    if T == 0:
        return {lag: {} for lag in lags}
    alphas, As, Es = _forward(table, evidence, contacts, n_goats, p)
    steps = range(T) if steps is None else steps
    out: dict[int, dict[int, np.ndarray]] = {}
    for lag in lags:
        out[lag] = {}
        for t in steps:
            end = min(t + lag, T - 1)
            b = np.ones_like(alphas[end])
            for u in range(end, t, -1):
                b = (Es[u] * b) @ As[u].T
                b /= b.sum(axis=1, keepdims=True)
            g = alphas[t] * b
            out[lag][t] = g / g.sum(axis=1, keepdims=True)
    return out


def _assign_step(G: np.ndarray, k: int, p: AssignParams) -> tuple[np.ndarray, np.ndarray]:
    labels = np.full(k, -1, dtype=np.int64)
    conf = np.zeros(k)
    if k == 0:
        return labels, conf
    P = G[:, :k]                     # (N, K)
    absent = G[:, k]
    r, c = linear_sum_assignment(-np.log(P.T + 1e-12))
    for o, g in zip(r, c):
        if P[g, o] >= p.accept:
            labels[o], conf[o] = g, P[g, o]
    if p.exclusion:
        free_o = [o for o in range(k) if labels[o] < 0]
        used = set(labels[labels >= 0].tolist())
        free_g = [g for g in range(P.shape[0]) if g not in used]
        if free_o and free_g:
            sub = P[np.ix_(free_g, free_o)]
            # Une chèvre dont toute la masse est sur des pistes déjà attribuées donne 0/0 : ligne nulle, jamais retenue.
            den = sub.sum(axis=1, keepdims=True) + absent[free_g][:, None]
            sub = np.divide(sub, den, out=np.zeros_like(sub), where=den > 0)
            r2, c2 = linear_sum_assignment(-np.log(sub.T + 1e-12))
            for oi, gi in zip(r2, c2):
                if sub[gi, oi] >= p.accept:
                    labels[free_o[oi]], conf[free_o[oi]] = free_g[gi], sub[gi, oi]
    return labels, conf


def decode(gammas: list[np.ndarray], table: TrackTable, params: AssignParams | None = None
           ) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """labels[t][j] = indice de la chèvre pour la piste table.objs[t][j], ou -1 (incertain)."""
    p = params or AssignParams()
    labels, confs = [], []
    for t, G in enumerate(gammas):
        lab, cf = _assign_step(G, len(table.objs[t]), p)
        labels.append(lab)
        confs.append(cf)
    return labels, confs


def identify(table: TrackTable, evidence: Evidence, n_goats: int, params: AssignParams | None = None,
             contacts: list[tuple[int, int, int]] | None = None):
    p = params or AssignParams()
    if contacts is None:
        contacts = detect_contacts(table, gap=p.contact_gap)
    gammas = posteriors(table, evidence, contacts, n_goats, p)
    labels, confs = decode(gammas, table, p)
    return labels, confs, gammas


def label_runs(table: TrackTable, labels: list[np.ndarray], confs: list[np.ndarray]) -> list[dict]:
    """Plages d'étiquette constante par piste : un changement d'étiquette d'une piste est un point de bascule candidat."""
    runs: list[dict] = []
    current: dict[int, dict] = {}
    for t in range(table.T):
        seen = set()
        for j, o in enumerate(table.objs[t].tolist()):
            seen.add(o)
            lab = int(labels[t][j])
            run = current.get(o)
            if run is None or run["goat"] != lab:
                if run is not None:
                    runs.append(run)
                run = {"obj": o, "goat": lab, "t_start": t, "t_end": t, "conf_sum": 0.0, "n": 0}
                current[o] = run
            run["t_end"] = t
            run["conf_sum"] += float(confs[t][j])
            run["n"] += 1
        for o in [o for o in current if o not in seen]:
            runs.append(current.pop(o))
    runs.extend(current.values())
    for r in runs:
        r["mean_conf"] = r.pop("conf_sum") / max(r.pop("n"), 1)
        r["start_s"] = r["t_start"] / table.step_hz
        r["end_s"] = (r["t_end"] + 1) / table.step_hz
    runs.sort(key=lambda r: (r["obj"], r["t_start"]))
    return runs
