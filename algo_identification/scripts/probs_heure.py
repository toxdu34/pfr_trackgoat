"""Probabilités du classifieur sur une heure entière, sans évaluation : pour les heures qui ne sont pas encore annotées.

Même calcul et même format que le cache probs.npz d'e2e_identify.py (table de pistes non filtrée, classifieur toutes
les --classify-every s et à chaque minute entière, où se trouvent les images annotées). Une fois l'annotation
disponible, l'évaluation relit ce fichier sans repasser par la carte graphique, avec n'importe quel filtre ou réglage.

Plusieurs modèles peuvent être donnés : la vidéo n'est décodée qu'une fois et chaque découpe passe dans tous les
modèles. Un dossier de sortie par modèle : OUT/<tag>_<nom>/probs.npz et info.json.

Vitesse : le décodage et la découpe se font sur le processeur. Deux processus lancés côte à côte avec les réglages
par défaut (environ 200 fils chacun sur 32 cœurs) se gênent : 65 min pour une heure de vidéo (YOLO-seg, cinq modèles).
Avec chacun sa moitié des cœurs (OMP_NUM_THREADS=16, taskset -c 0-15 et 16-31), 7 à 8,5 min par heure (SAM, un modèle).

Utilisation : python probs_heure.py --chunks work/chunks_ch1_19h --tracks work/yoloseg_ch1_19h --video V19_5x.mp4 \
           --tag yoloseg_19h --model r1=work/selftrain_r1/miewid_selftrain_masked.pt --model ... --out results/heures
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from e2e_identify import classify_all, load_tracks  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", required=True)
    ap.add_argument("--tracks", required=True)
    ap.add_argument("--video", required=True)
    ap.add_argument("--range", default="0-59", help="minutes (segments) à charger")
    ap.add_argument("--tag", required=True, help="préfixe des dossiers de sortie, par ex. yoloseg_19h")
    ap.add_argument("--model", action="append", required=True, help="NOM=chemin des poids ; option répétable")
    ap.add_argument("--out", required=True)
    ap.add_argument("--classify-every", type=float, default=1.0)
    ap.add_argument("--n-classes", type=int, default=14)
    ap.add_argument("--size", type=int, default=384)
    ap.add_argument("--pad", type=float, default=0.15)
    args = ap.parse_args()
    models = [m.split("=", 1) for m in args.model]
    a, b = (int(v) for v in args.range.split("-"))
    meta, table = load_tracks(Path(args.chunks), Path(args.tracks), list(range(a, b + 1)))
    stride = max(1, int(round(args.classify_every * table.step_hz)))
    minutes = {table.frames.index(m * meta["step"]) for m in range(a, b + 1) if m * meta["step"] in table.frames}
    steps = set(range(0, table.T, stride)) | minutes
    use_mask = table.tracker in ("sam", "yoloseg")
    t0 = time.time()
    res = classify_all(meta, table, args.video, [w for _, w in models], args.n_classes, args.size, args.pad,
                       steps=steps, use_mask=use_mask)
    sec = time.time() - t0
    crops = sum(len(table.objs[t]) for t in steps)
    for (name, w), probs in zip(models, res):
        out = Path(args.out) / f"{args.tag}_{name}"
        out.mkdir(parents=True, exist_ok=True)
        np.savez(out / "probs.npz", probs=np.array(probs, dtype=object))
        info = {"weights": w, "weights_bytes": Path(w).stat().st_size, "chunks": args.chunks, "tracks": args.tracks,
                "video": args.video, "range": args.range, "tracker": table.tracker, "mask": use_mask,
                "classify_every_s": args.classify_every, "steps": table.T, "steps_classified": len(steps),
                "crops": crops, "seconds_all_models": round(sec), "n_models_same_pass": len(models)}
        (out / "info.json").write_text(json.dumps(info, indent=1))
    print(json.dumps({"tag": args.tag, "tracker": table.tracker, "steps": table.T, "steps_classified": len(steps),
                      "crops_per_model": crops, "models": [n for n, _ in models], "seconds": round(sec)}), flush=True)


if __name__ == "__main__":
    main()
