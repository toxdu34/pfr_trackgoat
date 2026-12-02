"""Indices d'identité sous forme de rapports de log-vraisemblance sur les N chèvres.

Pour une piste o au pas t, indice l[g] = log P(obs | o est la chèvre g) - log P(obs | o n'est pas g).
l = 0 signifie « aucune information ». Les indices de plusieurs sources s'additionnent.
"""

from __future__ import annotations

import numpy as np


class Evidence:
    """Stockage creux : (t, obj) -> vecteur de rapports de log-vraisemblance de longueur N."""

    def __init__(self, n_goats: int, cap: float = 8.0):
        self.n = n_goats
        self.cap = cap
        self._d: dict[tuple[int, int], np.ndarray] = {}

    def add(self, t: int, obj: int, llr: np.ndarray) -> None:
        key = (int(t), int(obj))
        v = self._d.get(key)
        self._d[key] = llr.copy() if v is None else v + llr

    def get(self, t: int, obj: int) -> np.ndarray | None:
        v = self._d.get((t, obj))
        return None if v is None else np.clip(v, -self.cap, self.cap)

    def __len__(self) -> int:
        return len(self._d)


class MarkModel:
    """Modèle du lecteur : P(le lecteur produit le code c | vraie chèvre g).

    codes      : vocabulaire du lecteur de marques (indice = identifiant de classe)
    goat_codes : goat_codes[g] = chaîne de code portée par la chèvre g, ou None si non marquée
    confusion  : matrice (N, C) facultative ; sinon construite à partir de p_correct et
                 des paires `confusable` (la masse 1 - p_correct va surtout au partenaire)
    """

    def __init__(self, codes: list[str], goat_codes: list[str | None], p_correct: float = 0.95,
                 confusable: dict[str, str] | None = None, confusion: np.ndarray | None = None,
                 floor: float = 1e-3):
        self.codes = list(codes)
        self.goat_codes = list(goat_codes)
        n, c = len(goat_codes), len(codes)
        if confusion is None:
            P = np.full((n, c), 1.0 / c)
            idx = {code: i for i, code in enumerate(codes)}
            confusable = confusable or {}
            for g, code in enumerate(goat_codes):
                if code is None:
                    continue  # chèvre non marquée : toute lecture sur elle est du bruit
                row = np.full(c, floor)
                row[idx[code]] = p_correct
                partner = confusable.get(code)
                rest = 1.0 - row.sum()
                if partner is not None and partner in idx:
                    row[idx[partner]] += 0.7 * rest
                    rest *= 0.3
                others = [j for j in range(c) if j != idx[code]]
                row[others] += rest / len(others)
                P[g] = row / row.sum()
        else:
            P = np.asarray(confusion, dtype=float)
        self.P = np.maximum(P, floor)
        self.P /= self.P.sum(axis=1, keepdims=True)

    def llr(self, code_idx: int, conf: float = 1.0) -> np.ndarray:
        p = self.P[:, code_idx]
        n = len(p)
        p_not = (p.sum() - p) / (n - 1)
        return float(conf) * (np.log(p) - np.log(p_not))


def classifier_loglr(probs: np.ndarray, tau: float = 0.3, eps: float = 1e-4) -> np.ndarray:
    """Rapport de log-vraisemblance tempéré à partir du softmax d'un classifieur à ensemble fermé.

    Avec un a priori uniforme, P(x|g)/P(x|non g) = q_g / ((1 - q_g)/(N-1)).
    tau < 1 atténue les images consécutives corrélées.
    """
    q = np.clip(np.asarray(probs, dtype=float), eps, 1 - eps)
    n = len(q)
    return tau * (np.log(q) - np.log((1 - q) / (n - 1)))
