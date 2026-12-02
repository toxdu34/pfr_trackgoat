"""Modèle d'apparence entraîné sur des découpes propagées le long des pistes SAM 3.

Entraînement : découpes de piste des segments <= --train-chunk-max (étiquettes issues des images
annotées aux deux extrémités de chaque segment). Tests :
  A  les découpes annotées d'origine des images >= --test-min (découpes de boîte non masquées), même
     ensemble de test que appearance_baseline.py / appearance_finetune.py
  B  découpes de piste à la première image des segments >= --test-min (ancrées sur l'annotation de
     cette image), dans la même variante (box ou masked), afin de comparer box et masked sur des
     échantillons identiques
Pour chaque variante (box, masked) : prototypes MiewID en zéro-shot construits à partir des découpes
de piste, et classifieur MiewID à 14 classes ajusté finement.

Utilisation : python appearance_trackcrops.py --track work/track_crops_ch1_18h --ann-crops work/annotated_ch1_18h --out OUT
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
import torch.nn as nn
import torchvision.transforms as T
from PIL import Image
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from goat_id.backbones import IMAGENET, MiewID  # noqa: E402
from appearance_finetune import Crops, Net  # noqa: E402


def hungarian_acc(scores: np.ndarray, y: np.ndarray, groups: np.ndarray) -> float:
    hits = 0
    for gk in np.unique(groups):
        idx = np.flatnonzero(groups == gk)
        r, c = linear_sum_assignment(-scores[idx])
        hits += int((c == y[idx[r]]).sum())
    return hits / len(y)


@torch.no_grad()
def embed(model, paths, tf, device, batch=64) -> np.ndarray:
    out = []
    for i in range(0, len(paths), batch):
        x = torch.stack([tf(Image.open(p).convert("RGB")) for p in paths[i:i + batch]]).to(device)
        with torch.autocast("cuda", dtype=torch.float16):
            f = model(x)
        out.append(torch.nn.functional.normalize(f.float(), dim=1).cpu().numpy())
    return np.concatenate(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", required=True)
    ap.add_argument("--ann-crops", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--train-chunk-max", type=int, default=33)
    ap.add_argument("--test-min", type=int, default=40)
    ap.add_argument("--train-every", type=int, default=2, help="conserver une découpe de piste sur n par chèvre et par segment")
    ap.add_argument("--variants", default="box,masked")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--size", type=int, default=384)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda"
    tr_root, an_root = Path(args.track), Path(args.ann_crops)
    track = pd.read_csv(tr_root / "crops.csv")
    ann = pd.read_csv(an_root / "crops.csv")
    goats = sorted(ann.goat_id.unique())
    gi = {g: i for i, g in enumerate(goats)}

    train = track[track.chunk <= args.train_chunk_max].sort_values(["goat_id", "chunk", "local_frame"])
    train = train[train.groupby(["goat_id", "chunk"]).cumcount() % args.train_every == 0]
    test_a = ann[ann.frame_index >= args.test_min]
    test_b = track[(track.chunk >= args.test_min) & (track.local_frame == 0)]
    tf_test = T.Compose([T.Resize((args.size, args.size)), T.ToTensor(), T.Normalize(*IMAGENET)])
    tf_zs = T.Compose([T.Resize((440, 440)), T.ToTensor(), T.Normalize(*IMAGENET)])
    results = {"n_train": len(train), "n_test_a": len(test_a), "n_test_b": len(test_b),
               "train_per_goat": train.goat_id.value_counts().sort_index().to_dict()}

    for variant in args.variants.split(","):
        col = "crop" if variant == "box" else "masked"
        tr = train[train[col].fillna("") != ""]
        tb = test_b[test_b[col].fillna("") != ""]
        tr_paths = [str(tr_root / p) for p in tr[col]]
        ytr = tr.goat_id.map(gi).to_numpy()
        tb_paths = [str(tr_root / p) for p in tb[col]]
        yb = tb.goat_id.map(gi).to_numpy()
        ta_paths = [str(an_root / p) for p in test_a.crop]
        ya = test_a.goat_id.map(gi).to_numpy()
        res = {}

        # zéro-shot : prototypes à partir des découpes de piste
        t0 = time.time()
        enc = MiewID.from_hub().to(device).eval()
        Ftr = embed(enc, tr_paths, tf_zs, device)
        protos = np.stack([Ftr[ytr == c].mean(0) for c in range(len(goats))])
        protos /= np.linalg.norm(protos, axis=1, keepdims=True)
        for name, paths, y, grp in (("A", ta_paths, ya, test_a.frame_index.to_numpy()),
                                    ("B", tb_paths, yb, tb.chunk.to_numpy())):
            if variant == "masked" and name == "A":
                continue  # les découpes annotées n'ont pas de masques
            S = embed(enc, paths, tf_zs, device) @ protos.T
            res[f"zeroshot_test{name}_top1"] = float((S.argmax(1) == y).mean())
            res[f"zeroshot_test{name}_hungarian"] = hungarian_acc(S, y, grp)
        res["zeroshot_seconds"] = round(time.time() - t0, 1)
        del enc
        torch.cuda.empty_cache()

        # ajustement fin
        torch.manual_seed(args.seed)
        tf_train = T.Compose([T.RandomResizedCrop(args.size, scale=(0.7, 1.0), ratio=(0.75, 1.33)),
                              T.RandomRotation(180), T.ColorJitter(0.2, 0.2, 0.1), T.ToTensor(), T.Normalize(*IMAGENET)])
        dl = torch.utils.data.DataLoader(Crops(tr_paths, ytr, tf_train), batch_size=args.batch, shuffle=True,
                                         num_workers=12, drop_last=True)
        net = Net(len(goats)).to(device)
        opt = torch.optim.AdamW([{"params": net.enc.parameters(), "lr": args.lr},
                                 {"params": net.head.parameters(), "lr": args.lr * 10}], weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[args.lr, args.lr * 10],
                                                    total_steps=args.epochs * len(dl), pct_start=0.1)
        lossf = nn.CrossEntropyLoss(label_smoothing=0.1)
        scaler = torch.amp.GradScaler()
        t0 = time.time()
        for ep in range(args.epochs):
            net.train()
            tot = 0.0
            for xb, yb_ in dl:
                xb, yb_ = xb.to(device), yb_.to(device)
                with torch.autocast("cuda", dtype=torch.float16):
                    loss = lossf(net(xb)[0], yb_)
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                sched.step()
                tot += loss.item()
            print(f"{variant} époque {ep + 1}/{args.epochs} perte {tot / len(dl):.3f} ({time.time() - t0:.0f}s)", flush=True)
        net.eval()
        for name, paths, y, grp in (("A", ta_paths, ya, test_a.frame_index.to_numpy()),
                                    ("B", tb_paths, yb, tb.chunk.to_numpy())):
            if variant == "masked" and name == "A":
                continue
            probs = []
            with torch.no_grad():
                for i in range(0, len(paths), 64):
                    xb = torch.stack([tf_test(Image.open(p).convert("RGB")) for p in paths[i:i + 64]]).to(device)
                    with torch.autocast("cuda", dtype=torch.float16):
                        probs.append(torch.softmax(net(xb)[0].float(), 1).cpu().numpy())
            P = np.concatenate(probs)
            res[f"finetune_test{name}_top1"] = float((P.argmax(1) == y).mean())
            res[f"finetune_test{name}_hungarian"] = hungarian_acc(np.log(P + 1e-9), y, grp)
            res[f"finetune_test{name}_per_goat"] = {goats[c]: round(float((P.argmax(1)[y == c] == c).mean()), 2)
                                                    for c in range(len(goats)) if (y == c).any()}
        res["finetune_seconds"] = round(time.time() - t0, 1)
        results[variant] = res
        torch.save(net.state_dict(), out / f"miewid_trackcrops_{variant}.pt")
        del net
        torch.cuda.empty_cache()
        print(variant, json.dumps({k: v for k, v in res.items() if "per_goat" not in k}), flush=True)
    (out / "results.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
