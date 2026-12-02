"""Évalue les segments SAM 3 d'une minute par rapport aux annotations d'identité, relie les segments, propage les étiquettes.

Chaque segment k couvre l'image annotée k (sa première image) et l'image annotée k+1 (sa dernière image).
Pour chaque chèvre G et chaque segment :
  kept       l'objet SAM associé à G au début est associé à G à la fin
  swapped    l'objet du début est associé à une autre chèvre à la fin
  lost       l'objet du début n'existe plus à la fin
  drifted    l'objet du début existe à la fin mais ne correspond à aucune chèvre (G est sur un autre objet)
  undetected G n'est associée à aucun objet, ni au début ni à la fin
Les segments sont reliés sur leur image commune par IoU des masques ; les identifiants globaux obtenus donnent,
pour chaque chèvre, des chaînes d'identité sur l'heure. Les triplets (chèvre, segment, objet) « kept » sont écrits
comme étiquettes pour chaque image du segment.

Utilisation : python sam3_eval_chunks.py --chunks work/chunks_ch1_18h --sam work/sam3_ch1_18h --ann ANN.parquet --out OUT
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from goat_id.sam3_io import rle_decode  # noqa: E402


def read_chunk(path: Path) -> tuple[dict, dict[int, list[dict]]]:
    header, frames = {}, {}
    with path.open() as f:
        for line in f:
            r = json.loads(line)
            if r.get("type") == "header":
                header = r
            else:
                frames[r["frame"]] = r["objects"]
    return header, frames


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a: (n,4) b: (m,4) xywh -> (n,m)"""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    ax2, ay2 = a[:, 0] + a[:, 2], a[:, 1] + a[:, 3]
    bx2, by2 = b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]
    iw = np.clip(np.minimum(ax2[:, None], bx2[None]) - np.maximum(a[:, 0][:, None], b[:, 0][None]), 0, None)
    ih = np.clip(np.minimum(ay2[:, None], by2[None]) - np.maximum(a[:, 1][:, None], b[:, 1][None]), 0, None)
    inter = iw * ih
    return inter / (a[:, 2:].prod(1)[:, None] + b[:, 2:].prod(1)[None] - inter + 1e-9)


def match(cost_sim: np.ndarray, thr: float) -> list[tuple[int, int]]:
    if cost_sim.size == 0:
        return []
    r, c = linear_sum_assignment(-cost_sim)
    return [(i, j) for i, j in zip(r, c) if cost_sim[i, j] >= thr]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", required=True)
    ap.add_argument("--sam", required=True)
    ap.add_argument("--ann", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--iou", type=float, default=0.3, help="IoU des boîtes pour associer un objet SAM à une chèvre annotée")
    ap.add_argument("--link-iou", type=float, default=0.5, help="IoU des masques pour relier les objets d'un segment à l'autre")
    ap.add_argument("--overlay", default="0", help="segments dont la première image est tracée avec les boîtes de référence (GT) et SAM")
    args = ap.parse_args()
    meta = json.loads((Path(args.chunks) / "meta.json").read_text())
    x0, y0, _, _ = meta["crop_xywh"]
    ow, oh = meta["out_size"]
    s = meta["scale"]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ann = pd.read_parquet(args.ann)
    gt = {int(vf): g for vf, g in ann.groupby("video_frame")}

    def to_full(box):  # xywh normalisé de l'image du segment -> pixels de l'image complète
        bx, by, bw, bh = box
        return [x0 + bx * ow / s, y0 + by * oh / s, bw * ow / s, bh * oh / s]

    def gt_match(objs, g):
        gb = g[["x", "y", "w", "h"]].to_numpy(float)
        sb = np.array([to_full(o["box_xywh"]) for o in objs]).reshape(-1, 4)
        m = match(box_iou(gb, sb), args.iou)
        return {g.goat_id.iloc[i]: objs[j]["obj_id"] for i, j in m}, len(objs) - len(m), len(m)

    chunk_files = sorted(Path(args.sam).glob("chunk_*.jsonl"))
    rows, det_rows, link_rows, labels = [], [], [], []
    ends: dict[int, tuple[dict, list[dict]]] = {}
    starts: dict[int, tuple[dict, list[dict]]] = {}
    overlay = {int(v) for v in args.overlay.split(",") if v}
    for path in chunk_files:
        header, frames = read_chunk(path)
        k, first, last = header["chunk"], header["first"], header["last"]
        f0, f1 = 0, max(frames)
        starts[k] = (frames.get(f0, []), first)
        ends[k] = (frames.get(f1, []), last)
        s_map = e_map = None
        for loc, glob in ((f0, first), (f1, last)):
            if glob in gt:
                mp, extra, matched = gt_match(frames.get(loc, []), gt[glob])
                det_rows.append({"chunk": k, "frame": glob, "sam_objects": len(frames.get(loc, [])),
                                 "matched": matched, "extra": extra})
                if loc == f0:
                    s_map = mp
                else:
                    e_map = mp
        if k in overlay and first in gt:
            img = cv2.imread(str(Path(args.chunks) / f"chunk_{k:03d}" / "00000.jpg"))
            for r in gt[first].itertuples():
                bx = [(r.x - x0) * s, (r.y - y0) * s, r.w * s, r.h * s]
                cv2.rectangle(img, (int(bx[0]), int(bx[1])), (int(bx[0] + bx[2]), int(bx[1] + bx[3])), (0, 255, 0), 2)
                cv2.putText(img, r.goat_id, (int(bx[0]), int(bx[1]) + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            for o in frames.get(f0, []):
                bx, by, bw, bh = o["box_xywh"]
                p0, p1 = (int(bx * ow), int(by * oh)), (int((bx + bw) * ow), int((by + bh) * oh))
                cv2.rectangle(img, p0, p1, (0, 0, 255), 1)
                cv2.putText(img, f"{o['obj_id']}:{o['score']:.2f}", (p0[0], p1[1] - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
            cv2.imwrite(str(out / f"overlay_chunk{k:03d}.jpg"), img)
        if s_map is None or e_map is None:
            continue
        end_obj_to_goat = {o: g for g, o in e_map.items()}
        end_ids = {o["obj_id"] for o in frames.get(f1, [])}
        for g in sorted(gt[first].goat_id):
            so, eo = s_map.get(g), e_map.get(g)
            if so is None or eo is None:
                st = "undetected"
            elif so == eo:
                st = "kept"
            elif so in end_obj_to_goat:
                st = "swapped"
            elif so not in end_ids:
                st = "lost"
            else:
                st = "drifted"
            rows.append({"chunk": k, "goat": g, "status": st, "start_obj": so, "end_obj": eo})
            if st == "kept":
                labels.append({"chunk": k, "obj_id": so, "goat": g})

    # relier le segment k (dernière image) au segment k+1 (première image) : même image, comparaison des masques
    parent: dict[tuple[int, int], tuple[int, int]] = {}

    def find(x):
        while parent.get(x, x) != x:
            x = parent[x]
        return x

    for k in sorted(ends):
        if k + 1 not in starts:
            continue
        a, glob = ends[k]
        b, _ = starts[k + 1]
        if not a or not b:
            continue
        if all("mask_rle" in o for o in a + b):
            ma = np.stack([rle_decode(o["mask_rle"]).ravel() for o in a]).astype(np.float32)
            mb = np.stack([rle_decode(o["mask_rle"]).ravel() for o in b]).astype(np.float32)
            inter = ma @ mb.T
            union = ma.sum(1)[:, None] + mb.sum(1)[None] - inter
            miou = inter / np.maximum(union, 1)
            pairs = match(miou, args.link_iou)
        else:  # suiveur à identifiants globaux (sans masques) : même identifiant = même piste
            ids_b = {o["obj_id"]: j for j, o in enumerate(b)}
            pairs = [(i, ids_b[o["obj_id"]]) for i, o in enumerate(a) if o["obj_id"] in ids_b]
        for i, j in pairs:
            parent[find((k + 1, b[j]["obj_id"]))] = find((k, a[i]["obj_id"]))
        if glob in gt:
            ea, _, _ = gt_match(a, gt[glob])
            sb, _, _ = gt_match(b, gt[glob])
            for g in ea:
                if g in sb:
                    ok = find((k, ea[g])) == find((k + 1, sb[g]))
                    link_rows.append({"frame": glob, "goat": g, "linked_correctly": ok})

    # chaînes d'identité sur l'heure : identifiant global portant chaque chèvre à chaque image annotée
    chain = defaultdict(list)
    for path in chunk_files:
        header, frames = read_chunk(path)
        k, first = header["chunk"], header["first"]
        if first in gt:
            mp, _, _ = gt_match(frames.get(0, []), gt[first])
            for g in gt[first].goat_id:
                chain[g].append(find((k, mp[g])) if g in mp else None)
    chain_rows = []
    for g, ids in sorted(chain.items()):
        changes = sum(1 for p, q in zip(ids, ids[1:]) if p is not None and q is not None and p != q)
        chain_rows.append({"goat": g, "minutes": len(ids), "missing": sum(i is None for i in ids),
                           "distinct_global_ids": len({i for i in ids if i is not None}), "id_changes": changes})

    st = pd.DataFrame(rows)
    det = pd.DataFrame(det_rows)
    lk = pd.DataFrame(link_rows)
    ch = pd.DataFrame(chain_rows)
    st.to_csv(out / "per_chunk_status.csv", index=False)
    det.to_csv(out / "detection.csv", index=False)
    lk.to_csv(out / "links.csv", index=False)
    ch.to_csv(out / "chains.csv", index=False)
    pd.DataFrame(labels).to_csv(out / "kept_labels.csv", index=False)
    counts = Counter(st.status) if len(st) else Counter()
    n = sum(counts.values())
    summary = {
        "chunks_evaluated": int(st.chunk.nunique()) if len(st) else 0,
        "goat_minutes": n,
        "status_share": {k: round(v / n, 3) for k, v in counts.most_common()} if n else {},
        "detection_recall_mean": round(float((det.matched / 14).mean()), 3) if len(det) else None,
        "extra_objects_per_frame_mean": round(float(det.extra.mean()), 2) if len(det) else None,
        "link_accuracy": round(float(lk.linked_correctly.mean()), 3) if len(lk) else None,
        "per_goat_id_changes_over_hour": dict(zip(ch.goat, ch.id_changes)) if len(ch) else {},
        "labelled_goat_chunks": len(labels),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
