"""Ajustement fin rapide de MiewID-msv3 comme classifieur de chèvres à 14 classes sur les découpes annotées.

Même partition temporelle que appearance_baseline.py (images d'entraînement <= 34, images de test
>= 40). Nombre d'époques fixe, pas d'arrêt précoce sur l'ensemble de test. Augmentation : recadrage
aléatoire redimensionné, rotation quelconque (fisheye vu du dessus : l'orientation du corps est
arbitraire), légère variation de couleur ; pas de retournement horizontal (les marques tondues ne
sont pas symétriques en miroir).

Utilisation : python scripts/appearance_finetune.py --crops work/annotated_ch1_18h --out results/finetune_ch1_18h --seeds 0,1,2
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

from goat_id.backbones import IMAGENET, MiewID  # noqa: E402


class Crops(torch.utils.data.Dataset):
    def __init__(self, paths, labels, tf):
        self.paths, self.labels, self.tf = paths, labels, tf

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.tf(Image.open(self.paths[i]).convert("RGB")), self.labels[i]


class Net(nn.Module):
    def __init__(self, n_classes: int):
        super().__init__()
        self.enc = MiewID.from_hub()
        self.head = nn.Linear(self.enc.dim, n_classes)

    def forward(self, x):
        f = self.enc(x)
        return self.head(f), f


def run(seed: int, df, root: Path, args, device) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    goats = sorted(df.goat_id.unique())
    y = df.goat_id.map({g: i for i, g in enumerate(goats)}).to_numpy()
    paths = [str(root / p) for p in df.crop]
    train = np.flatnonzero(df.frame_index <= args.train_max)
    test = np.flatnonzero(df.frame_index >= args.test_min)
    s = args.size
    tf_train = T.Compose([
        T.RandomResizedCrop(s, scale=(0.7, 1.0), ratio=(0.75, 1.33)),
        T.RandomRotation(180),
        T.ColorJitter(0.2, 0.2, 0.1),
        T.ToTensor(), T.Normalize(*IMAGENET)])
    tf_test = T.Compose([T.Resize((s, s)), T.ToTensor(), T.Normalize(*IMAGENET)])
    dl = torch.utils.data.DataLoader(Crops([paths[i] for i in train], y[train], tf_train), batch_size=args.batch,
                                     shuffle=True, num_workers=8, drop_last=True)
    net = Net(len(goats)).to(device)
    opt = torch.optim.AdamW([{"params": net.enc.parameters(), "lr": args.lr},
                             {"params": net.head.parameters(), "lr": args.lr * 10}], weight_decay=1e-4)
    steps = args.epochs * len(dl)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[args.lr, args.lr * 10], total_steps=steps, pct_start=0.1)
    lossf = nn.CrossEntropyLoss(label_smoothing=0.1)
    scaler = torch.amp.GradScaler()
    t0 = time.time()
    for ep in range(args.epochs):
        net.train()
        tot = 0.0
        for xb, yb in dl:
            xb, yb = xb.to(device), yb.to(device)
            with torch.autocast("cuda", dtype=torch.float16):
                logits, _ = net(xb)
                loss = lossf(logits, yb)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item()
        if ep % 5 == 4 or ep == args.epochs - 1:
            print(f"graine {seed} époque {ep + 1} perte {tot / len(dl):.3f}", flush=True)
    net.eval()
    probs = []
    with torch.no_grad():
        for i in range(0, len(test), 32):
            xb = torch.stack([tf_test(Image.open(paths[j]).convert("RGB")) for j in test[i:i + 32]]).to(device)
            with torch.autocast("cuda", dtype=torch.float16):
                logits, _ = net(xb)
            probs.append(torch.softmax(logits.float(), 1).cpu().numpy())
    P = np.concatenate(probs)
    yte = y[test]
    top1 = float((P.argmax(1) == yte).mean())
    hits = 0
    frames = df.frame_index.to_numpy()[test]
    for f in np.unique(frames):
        idx = np.flatnonzero(frames == f)
        r, c = linear_sum_assignment(-np.log(P[idx] + 1e-9))
        hits += int((c == yte[idx[r]]).sum())
    per_goat = {goats[c]: float((P.argmax(1)[yte == c] == c).mean()) for c in range(len(goats))}
    return {"seed": seed, "top1": top1, "frame_hungarian_top1": hits / len(test), "per_goat_top1": per_goat,
            "train_seconds": round(time.time() - t0, 1)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--crops", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--size", type=int, default=384)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--train-max", type=int, default=34)
    ap.add_argument("--test-min", type=int, default=40)
    args = ap.parse_args()
    root, out = Path(args.crops), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(root / "crops.csv")
    device = "cuda"
    runs = [run(int(s), df, root, args, device) for s in args.seeds.split(",")]
    summary = {k: (float(np.mean([r[k] for r in runs])), float(np.std([r[k] for r in runs])))
               for k in ("top1", "frame_hungarian_top1")}
    (out / "results.json").write_text(json.dumps({"args": vars(args), "runs": runs, "mean_std": summary}, indent=1))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
