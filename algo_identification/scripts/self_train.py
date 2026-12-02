"""Auto-entraînement inter-heures du modèle d'apparence à 14 classes (à la manière de Puzzle, étendu à de nouvelles heures).

1. Pour chaque heure non annotée : les pistes SAM 3 + le classifieur courant (masqué) toutes les --classify-every s
   + l'affectation par HMM donnent une étiquette de chèvre par piste et par pas.
2. Ne garder que les séquences à étiquette constante et fiables (probabilité a posteriori moyenne >= --min-conf,
   durée >= --min-run-s) ; en extraire des découpes masquées toutes les --every-s secondes dans la vidéo pleine résolution.
3. Affiner un nouveau classifieur sur les découpes étiquetées d'origine (heure annotée, segments d'entraînement) + ces
   découpes pseudo-étiquetées ; évaluer sur les segments de test réservés de l'heure annotée (même jeu de test B
   que appearance_trackcrops.py, variante masquée).

Utilisation : python self_train.py --hour work/chunks_ch1_19h,work/sam3_ch1_19h,V19_5x.mp4,h19 [--hour ...] \
           --weights MODEL.pt --base-track work/track_crops_ch1_18h --out work/selftrain_r1
Réentraîner sur des pseudo-étiquettes déjà extraites (sans refaire l'étape 1–2) :
           python self_train.py --reuse-pseudo work/selftrain_r1 --base-track ... --out work/selftrain_r1b --balance
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision.transforms as T
from PIL import Image
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from goat_id import AssignParams, Evidence, classifier_loglr, identify  # noqa: E402
from goat_id.assign import label_runs  # noqa: E402
from goat_id.backbones import IMAGENET  # noqa: E402
from goat_id.sam3_io import rle_decode  # noqa: E402
from appearance_finetune import Crops, Net  # noqa: E402
from e2e_identify import add_track_args, classify_all, load_tracks, prepare_tracks, to_full  # noqa: E402

GOATS = [f"G{i:02d}" for i in range(1, 15)]


def pseudo_label_hour(chunks: Path, sam: Path, video: str, tag: str, weights: str, out: Path, args) -> pd.DataFrame:
    ks = sorted(int(p.stem.split("_")[1]) for p in sam.glob("chunk_*.jsonl"))
    meta, table = load_tracks(chunks, sam, ks)
    table, _, contacts, settings = prepare_tracks(meta, table, args)
    stride = max(1, int(round(args.classify_every * table.step_hz)))
    probs = classify_all(meta, table, video, weights, 14, 384, 0.15, steps=set(range(0, table.T, stride)), use_mask=True)
    ev = Evidence(14)
    for t in range(0, table.T, stride):
        for j, o in enumerate(table.objs[t].tolist()):
            ev.add(t, o, classifier_loglr(probs[t][j], settings["tau"]))
    labels, confs, _ = identify(table, ev, 14, AssignParams(p_swap=settings["p_swap"], accept=settings["accept"]),
                                contacts=contacts)
    runs = [r for r in label_runs(table, labels, confs)
            if r["goat"] >= 0 and r["mean_conf"] >= args.min_conf and r["end_s"] - r["start_s"] >= args.min_run_s]
    every = max(1, int(round(args.every_s * table.step_hz)))
    want: dict[int, list] = {}
    for r in runs:
        for t in range(r["t_start"], r["t_end"] + 1, every):
            j = table.col(t, r["obj"])
            if j >= 0:
                want.setdefault(table.frames[t], []).append((t, j, r["goat"]))
    x0, y0, _, _ = meta["crop_xywh"]
    sc = meta["scale"]
    rows = []
    cap = cv2.VideoCapture(video)
    last = max(want) if want else -1
    for fi in range(last + 1):
        if not cap.grab():
            break
        if fi not in want:
            continue
        _, im = cap.retrieve()
        H, W = im.shape[:2]
        for t, j, g in want[fi]:
            x, y, w, h = to_full(meta, table.boxes[t][j])
            a0, b0 = int(max(0, x - 0.15 * w)), int(max(0, y - 0.15 * h))
            a1, b1 = int(min(W, x + w + 0.15 * w)), int(min(H, y + h + 0.15 * h))
            rle = table.masks[t][j]
            if rle is None or a1 - a0 < 16 or b1 - b0 < 16:
                continue
            m = rle_decode(rle)
            cx0, cy0 = int(np.floor((a0 - x0) * sc)), int(np.floor((b0 - y0) * sc))
            cx1, cy1 = int(np.ceil((a1 - x0) * sc)), int(np.ceil((b1 - y0) * sc))
            win = np.zeros((max(cy1 - cy0, 1), max(cx1 - cx0, 1)), np.uint8)
            sy0, sx0, sy1, sx1 = max(cy0, 0), max(cx0, 0), min(cy1, m.shape[0]), min(cx1, m.shape[1])
            if sy1 > sy0 and sx1 > sx0:
                win[sy0 - cy0:sy1 - cy0, sx0 - cx0:sx1 - cx0] = m[sy0:sy1, sx0:sx1]
            win = cv2.resize(win, (a1 - a0, b1 - b0), interpolation=cv2.INTER_NEAREST)
            crop = np.where(win[..., None] > 0, im[b0:b1, a0:a1], 127).astype(np.uint8)
            goat = GOATS[g]
            d = out / "masked" / goat
            d.mkdir(parents=True, exist_ok=True)
            name = f"{tag}_f{fi:05d}_o{int(table.objs[t][j])}.jpg"
            cv2.imwrite(str(d / name), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
            rows.append({"goat_id": goat, "hour": tag, "video_frame": fi, "masked": f"masked/{goat}/{name}"})
    df = pd.DataFrame(rows)
    stats = {"hour": tag, "runs_kept": len(runs), "crops": len(df),
             "labelled_minutes_share": round(sum(r["end_s"] - r["start_s"] for r in runs) / (table.T / table.step_hz * 14), 3),
             "crops_per_goat": df.goat_id.value_counts().sort_index().to_dict() if len(df) else {}}
    print(json.dumps(stats), flush=True)
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hour", action="append", default=[], help="CHUNKS,SAM,VIDEO,TAG")
    ap.add_argument("--weights", help="classifieur qui produit les pseudo-étiquettes (inutile avec --reuse-pseudo)")
    ap.add_argument("--reuse-pseudo", help="dossier d'une exécution précédente : reprend son pseudo_crops.csv et ses découpes")
    ap.add_argument("--balance", action="store_true",
                    help="tirage équilibré entre chèvres (poids inverse de l'effectif de chaque chèvre)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--base-track", required=True, help="découpes de pistes de l'heure annotée (avec crops.csv)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--classify-every", type=float, default=2.0)
    ap.add_argument("--every-s", type=float, default=2.0)
    ap.add_argument("--min-conf", type=float, default=0.95)  # les études de pseudo-étiquettes utilisent des seuils très élevés
    ap.add_argument("--min-run-s", type=float, default=20.0)
    ap.add_argument("--train-chunk-max", type=int, default=33)
    ap.add_argument("--test-min", type=int, default=40)
    ap.add_argument("--epochs", type=int, default=8)
    add_track_args(ap)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if args.reuse_pseudo:
        pseudo_root = Path(args.reuse_pseudo)
        new = pd.read_csv(pseudo_root / "pseudo_crops.csv")
    else:
        if not args.hour or not args.weights:
            ap.error("--hour et --weights sont nécessaires sans --reuse-pseudo")
        pseudo_root = out
        new = []
        for h in args.hour:
            chunks, sam, video, tag = h.split(",")
            new.append(pseudo_label_hour(Path(chunks), Path(sam), video, tag, args.weights, out, args))
        new = pd.concat(new, ignore_index=True)
        new.to_csv(out / "pseudo_crops.csv", index=False)

    base_root = Path(args.base_track)
    base = pd.read_csv(base_root / "crops.csv")
    tr = base[(base.chunk <= args.train_chunk_max) & (base.masked.fillna("") != "")]
    tr = tr[tr.groupby(["goat_id", "chunk"]).cumcount() % 2 == 0]
    te = base[(base.chunk >= args.test_min) & (base.local_frame == 0) & (base.masked.fillna("") != "")]
    gi = {g: i for i, g in enumerate(GOATS)}
    paths = [str(base_root / p) for p in tr.masked] + [str(pseudo_root / p) for p in new.masked]
    y = np.concatenate([tr.goat_id.map(gi).to_numpy(), new.goat_id.map(gi).to_numpy()])
    tf_train = T.Compose([T.RandomResizedCrop(384, scale=(0.7, 1.0), ratio=(0.75, 1.33)), T.RandomRotation(180),
                          T.ColorJitter(0.2, 0.2, 0.0), T.ToTensor(), T.Normalize(*IMAGENET)])
    tf_test = T.Compose([T.Resize((384, 384)), T.ToTensor(), T.Normalize(*IMAGENET)])
    torch.manual_seed(args.seed)
    sampler = None
    if args.balance:  # chaque chèvre est tirée aussi souvent que les autres, quel que soit son nombre de découpes
        counts = np.bincount(y, minlength=len(GOATS))
        sampler = torch.utils.data.WeightedRandomSampler(torch.as_tensor(1.0 / counts[y], dtype=torch.double),
                                                         num_samples=len(y), replacement=True)
    dl = torch.utils.data.DataLoader(Crops(paths, y, tf_train), batch_size=24, shuffle=sampler is None, sampler=sampler,
                                     num_workers=12, drop_last=True)
    net = Net(14).cuda()
    opt = torch.optim.AdamW([{"params": net.enc.parameters(), "lr": 1e-4}, {"params": net.head.parameters(), "lr": 1e-3}],
                            weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[1e-4, 1e-3], total_steps=args.epochs * len(dl), pct_start=0.1)
    lossf = nn.CrossEntropyLoss(label_smoothing=0.1)
    scaler = torch.amp.GradScaler()
    for ep in range(args.epochs):
        net.train()
        tot = 0.0
        for xb, yb in dl:
            xb, yb = xb.cuda(), yb.cuda()
            with torch.autocast("cuda", dtype=torch.float16):
                loss = lossf(net(xb)[0], yb)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item()
        print(f"époque {ep + 1}/{args.epochs} perte {tot / len(dl):.3f}", flush=True)
    net.eval()
    P = []
    with torch.no_grad():
        tp = [str(base_root / p) for p in te.masked]
        for i in range(0, len(tp), 64):
            xb = torch.stack([tf_test(Image.open(p).convert("RGB")) for p in tp[i:i + 64]]).cuda()
            with torch.autocast("cuda", dtype=torch.float16):
                P.append(torch.softmax(net(xb)[0].float(), 1).cpu().numpy())
    P = np.concatenate(P)
    yt = te.goat_id.map(gi).to_numpy()
    hits = 0
    for c in te.chunk.unique():
        idx = np.flatnonzero(te.chunk.to_numpy() == c)
        r, cc = linear_sum_assignment(-np.log(P[idx] + 1e-9))
        hits += int((cc == yt[idx[r]]).sum())
    per_goat = {g: round(float((P.argmax(1)[yt == i] == i).mean()), 3) for i, g in enumerate(GOATS) if (yt == i).any()}
    res = {"n_train_base": len(tr), "n_train_pseudo": len(new), "balance": args.balance, "seed": args.seed,
           "train_per_goat": dict(zip(GOATS, np.bincount(y, minlength=len(GOATS)).tolist())),
           "testB_top1": round(float((P.argmax(1) == yt).mean()), 3), "testB_hungarian": round(hits / len(yt), 3),
           "testB_top1_per_goat": per_goat, "minutes": round((time.time() - t0) / 60, 1)}
    torch.save(net.state_dict(), out / "miewid_selftrain_masked.pt")
    (out / "results.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res))


if __name__ == "__main__":
    main()
