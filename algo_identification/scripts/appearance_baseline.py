"""Référence d'apparence en zéro-shot sur les découpes annotées (14 chèvres, ensemble fermé).

Partition temporelle : les images (= minutes) <= train_max forment la galerie / l'ensemble
d'entraînement, les images >= test_min forment l'ensemble de test ; l'écart entre les deux réduit
les fuites de quasi-doublons dues aux chèvres immobiles couchées.

Pour chaque réseau de base, sur les découpes de test :
  proto_top1 / proto_top3 : moyenne de classe la plus proche (cosinus) parmi les 14 chèvres
  knn1_top1               : découpe d'entraînement la plus proche
  logreg_top1             : régression logistique sur plongements figés normalisés L2
  frame_hungarian_top1    : par image de test, affectation un-à-un chèvres <-> découpes sur la similarité aux prototypes
Témoin : la même évaluation avec pour seule caractéristique le centre de la boîte (position dans
l'enclos), pour montrer ce que la position d'une chèvre permet de deviner de son identité.

Utilisation : python scripts/appearance_baseline.py --crops work/annotated_ch1_18h --out results/appearance_ch1_18h
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.optimize import linear_sum_assignment
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from goat_id.backbones import load_backbone  # noqa: E402


@torch.no_grad()
def embed(model, tf, paths, device, batch=32) -> np.ndarray:
    out = []
    for i in range(0, len(paths), batch):
        x = torch.stack([tf(Image.open(p).convert("RGB")) for p in paths[i:i + batch]]).to(device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
            f = model(x)
        out.append(torch.nn.functional.normalize(f.float(), dim=1).cpu().numpy())
    return np.concatenate(out)


def evaluate(feat: np.ndarray, df: pd.DataFrame, train: np.ndarray, test: np.ndarray, normalise: bool) -> dict:
    goats = sorted(df.goat_id.unique())
    gi = {g: i for i, g in enumerate(goats)}
    y = df.goat_id.map(gi).to_numpy()
    X = feat / np.linalg.norm(feat, axis=1, keepdims=True) if normalise else feat
    Xtr, ytr, Xte, yte = X[train], y[train], X[test], y[test]
    protos = np.stack([Xtr[ytr == c].mean(0) for c in range(len(goats))])
    if normalise:
        protos /= np.linalg.norm(protos, axis=1, keepdims=True)
        S = Xte @ protos.T
        Sk = Xte @ Xtr.T
    else:
        S = -((Xte[:, None, :] - protos[None]) ** 2).sum(-1)
        Sk = -((Xte[:, None, :] - Xtr[None]) ** 2).sum(-1)
    rank = np.argsort(-S, axis=1)
    res = {
        "proto_top1": float((rank[:, 0] == yte).mean()),
        "proto_top3": float((rank[:, :3] == yte[:, None]).any(1).mean()),
        "knn1_top1": float((ytr[Sk.argmax(1)] == yte).mean()),
    }
    clf = LogisticRegression(max_iter=5000, C=1.0)
    clf.fit(Xtr, ytr)
    res["logreg_top1"] = float((clf.predict(Xte) == yte).mean())
    # affectation un-à-un dans chaque image de test
    hits, n = 0, 0
    frames = df.frame_index.to_numpy()[test]
    for f in np.unique(frames):
        idx = np.flatnonzero(frames == f)
        r, c = linear_sum_assignment(-S[idx])
        hits += int((c == yte[idx[r]]).sum())
        n += len(idx)
    res["frame_hungarian_top1"] = hits / n
    pred = rank[:, 0]
    res["per_goat_proto_top1"] = {goats[c]: float((pred[yte == c] == c).mean()) for c in range(len(goats))}
    conf = np.zeros((len(goats), len(goats)), dtype=int)
    for a, b in zip(yte, pred):
        conf[a, b] += 1
    res["confusion"] = conf.tolist()
    res["goats"] = goats
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--crops", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", default="miewid,megadescriptor,dinov2l")
    ap.add_argument("--train-max", type=int, default=34)
    ap.add_argument("--test-min", type=int, default=40)
    ap.add_argument("--img-w", type=float, default=2592.0)
    ap.add_argument("--img-h", type=float, default=1944.0)
    args = ap.parse_args()
    root = Path(args.crops)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(root / "crops.csv")
    paths = [str(root / p) for p in df.crop]
    train = (df.frame_index <= args.train_max).to_numpy()
    test = (df.frame_index >= args.test_min).to_numpy()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    results = {"split": {"train_frames": f"0-{args.train_max}", "test_frames": f"{args.test_min}-{df.frame_index.max()}",
                         "n_train": int(train.sum()), "n_test": int(test.sum())}}

    pos = np.stack([((df.x + df.w / 2) / args.img_w).to_numpy(), ((df.y + df.h / 2) / args.img_h).to_numpy()], axis=1)
    results["position_only"] = evaluate(pos, df, train, test, normalise=False)

    for name in args.models.split(","):
        t0 = time.time()
        model, tf, dim = load_backbone(name)
        model = model.to(device)
        feat = embed(model, tf, paths, device)
        np.save(out / f"emb_{name}.npy", feat)
        r = evaluate(feat, df, train, test, normalise=True)
        r["dim"] = dim
        r["seconds"] = round(time.time() - t0, 1)
        results[name] = r
        del model
        torch.cuda.empty_cache()
        print(name, {k: v for k, v in r.items() if k.endswith("top1") or k.endswith("top3")}, flush=True)

    (out / "results.json").write_text(json.dumps(results, indent=1))
    keys = ["proto_top1", "proto_top3", "knn1_top1", "logreg_top1", "frame_hungarian_top1"]
    lines = ["| feature | " + " | ".join(keys) + " |", "|---|" + "---|" * len(keys)]
    for name, r in results.items():
        if name == "split":
            continue
        lines.append(f"| {name} | " + " | ".join(f"{r[k]:.3f}" for k in keys) + " |")
    text = "\n".join([f"partition : {results['split']}", "", *lines])
    (out / "summary.md").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
