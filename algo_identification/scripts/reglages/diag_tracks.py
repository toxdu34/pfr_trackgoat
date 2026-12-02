"""R2 — Compare les tables de pistes SAM et YOLO sur les minutes de test : ce qui alimente les transitions du HMM.

Objets par pas, scores, taille des boîtes, durée des pistes, et par minute : contacts, débuts et fins de piste,
réapparitions après un trou. C'est ce diagnostic qui a montré les ~22 objets par image et les ~1 400 contacts
par minute de SAM (docs/journal_reglages.md, R2).

Utilisation (machine de calcul) : GOAT_ROOT=/root/goat-id python diag_tracks.py
"""
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[2]))
sys.path.insert(0, str(HERE.parents[1]))
from e2e_identify import load_tracks  # noqa: E402
from goat_id import detect_contacts  # noqa: E402

W = Path(os.environ.get("GOAT_ROOT", "/root/goat-id")) / "work"

if __name__ == "__main__":
    meta = json.loads((W / "chunks_ch1_18h/meta.json").read_text())
    print("clés de meta", list(meta))
    for name, d in [("sam", "sam3_ch1_18h"), ("yolo", "yolo_ch1_18h")]:
        _, t = load_tracks(W / "chunks_ch1_18h", W / d, list(range(40, 60)))
        mins = t.T / 5 / 60
        nobj = np.array([len(o) for o in t.objs])
        sc = np.concatenate([np.asarray(s) for s in t.scores])
        con = detect_contacts(t)
        seen = defaultdict(list)  # pas où chaque piste est présente
        for i, o in enumerate(t.objs):
            for x in o.tolist():
                seen[x].append(i)
        lens = np.array([len(v) for v in seen.values()])
        gaps = sum(int(np.sum(np.diff(v) > 1)) for v in seen.values())
        starts = sum(1 for i in range(1, t.T) for x in t.objs[i].tolist() if x not in set(t.objs[i - 1].tolist()))
        ends = sum(1 for i in range(1, t.T) for x in t.objs[i - 1].tolist() if x not in set(t.objs[i].tolist()))
        area = np.concatenate([np.asarray(b)[:, 2] * np.asarray(b)[:, 3] for b in t.boxes if len(b)])
        print(f"== {name} : {t.T} pas, objets par pas {nobj.mean():.2f} (p10 {np.percentile(nobj, 10):.0f}, "
              f"p90 {np.percentile(nobj, 90):.0f})")
        print(f"   part des scores < 0,5 : {np.mean(sc < 0.5):.3f}, quantiles 5/25/50 : {np.round(np.percentile(sc, [5, 25, 50]), 3)}")
        print(f"   aire des boîtes (normalisée), quantiles 5/25/50 : {np.round(np.percentile(area, [5, 25, 50]), 4)}")
        print(f"   {len(seen)} pistes, part de moins de 25 pas : {np.mean(lens < 25):.2f}, durée médiane : {np.median(lens):.0f} pas")
        print(f"   par minute : contacts {len(con) / mins:.1f}, débuts de piste {starts / mins:.1f}, "
              f"fins {ends / mins:.1f}, réapparitions après un trou {gaps / mins:.1f}")
