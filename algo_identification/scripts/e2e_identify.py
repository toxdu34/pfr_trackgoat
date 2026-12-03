"""Identification de bout en bout sur la période de test : pistes + classifieur d'apparence + affectation par HMM.

1. Pistes : fichiers JSONL de segments produits par yolo_track_chunks.py (ou SAM 3) pour les segments de test.
2. Apparence : un MiewID à 14 classes affiné (appearance_trackcrops.py, entraîné sur les minutes
   précédentes) note une découpe pleine résolution de chaque piste à chaque pas (calculé une fois, mis en cache).
3. Identité : un HMM par chèvre sur les pistes + un algorithme hongrois à chaque pas (goat_id.assign), avec les
   indices du classifieur fournis selon un calendrier (toutes les k secondes, ou déclenché par événement avec un plafond).
4. Évaluation aux images annotées : chaque chèvre annotée est associée à une piste par IoU des boîtes, et
   l'étiquette prédite de la piste est comparée à l'annotation.

Utilisation : python e2e_identify.py --chunks work/chunks_ch1_18h --tracks work/yolo_ch1_18h --range 40-59 \
           --video V_5x.mp4 --ann ANN.parquet --weights results/.../miewid_trackcrops_box.pt --out OUT
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from goat_id import AssignParams, Evidence, TrackTable, classifier_loglr, detect_contacts, identify  # noqa: E402
from goat_id.events import contacts_by_step  # noqa: E402
from sam3_eval_chunks import box_iou  # noqa: E402

# PyTorch n'est importé que par classify_all : le reste (pistes, HMM, évaluation) tourne sur une machine sans carte
# graphique ni PyTorch, à partir des probabilités mises en cache.


def _link_ids(prev_objs: list[dict], next_objs: list[dict], prev_map: dict[int, int], new_id, min_iou: float) -> dict[int, int]:
    """Identifiants globaux des objets d'un segment, raccordés au segment précédent sur l'image commune.

    Avec masques : appariement hongrois sur l'IoU des masques ; sans masques : appariement sur l'IoU des boîtes.
    Les objets non raccordés reçoivent un nouvel identifiant global.
    """
    from goat_id.sam3_io import rle_decode
    out: dict[int, int] = {}
    if prev_objs and next_objs:
        if all(o.get("mask_rle") for o in prev_objs + next_objs):
            ma = np.stack([rle_decode(o["mask_rle"]).ravel() for o in prev_objs]).astype(np.float32)
            mb = np.stack([rle_decode(o["mask_rle"]).ravel() for o in next_objs]).astype(np.float32)
            inter = ma @ mb.T
            iou = inter / np.maximum(ma.sum(1)[:, None] + mb.sum(1)[None] - inter, 1)
        else:
            iou = box_iou(np.array([o["box_xywh"] for o in prev_objs]), np.array([o["box_xywh"] for o in next_objs]))
        r, c = linear_sum_assignment(-iou)
        for i, j in zip(r, c):
            if iou[i, j] >= min_iou and prev_objs[i]["obj_id"] in prev_map:
                out[next_objs[j]["obj_id"]] = prev_map[prev_objs[i]["obj_id"]]
    for o in next_objs:
        if o["obj_id"] not in out:
            out[o["obj_id"]] = new_id()
    return out


def load_tracks(chunks_dir: Path, tracks_dir: Path, ks: list[int], link: str = "auto", min_iou: float = 0.5):
    """Fusionne les fichiers de segments en une seule TrackTable sur les images globales de la vidéo 5x (images de frontière comptées une fois).

    Les identifiants SAM 3 recommencent à chaque segment (une session par segment) : avec link="auto", si les
    en-têtes ne viennent pas d'un suivi continu (YOLO), les pistes sont raccordées d'un segment à l'autre sur
    l'image commune et renumérotées avec des identifiants globaux.
    """
    meta = json.loads((chunks_dir / "meta.json").read_text())
    step = meta["step"]
    per_chunk: dict[int, dict[int, list[dict]]] = {}
    continuous = True
    for k in ks:
        per_chunk[k] = {}
        with (tracks_dir / f"chunk_{k:03d}.jsonl").open() as f:
            for line in f:
                r = json.loads(line)
                if r.get("type") == "header":
                    continuous = continuous and "tracker" in r
                    continue
                per_chunk[k][r["frame"]] = r["objects"]
    do_link = (link == "yes") or (link == "auto" and not continuous)
    frames: dict[int, list[dict]] = {}
    counter = iter(range(10 ** 9))
    prev_k, prev_map = None, {}
    for k in ks:
        fr = per_chunk[k]
        if do_link:
            first = fr.get(0, [])
            last_prev = per_chunk[prev_k].get(max(per_chunk[prev_k]), []) if prev_k is not None and per_chunk[prev_k] else []
            mp = _link_ids(last_prev, first, prev_map, lambda: next(counter), min_iou) if prev_k is not None and prev_k == k - 1 \
                else {o["obj_id"]: next(counter) for o in first}
            for objs in fr.values():  # objets apparus après la première image du segment
                for o in objs:
                    if o["obj_id"] not in mp:
                        mp[o["obj_id"]] = next(counter)
            fr = {loc: [dict(o, obj_id=mp[o["obj_id"]]) for o in objs] for loc, objs in fr.items()}
            prev_map = mp  # identifiant local du segment k -> identifiant global (sert au raccord suivant)
        for loc, objs in fr.items():
            g = k * step + loc
            if do_link and loc == 0 and g in frames:
                frames[g] = objs  # image commune : on garde la version du segment qui commence (détection fraîche)
            else:
                frames.setdefault(g, objs)
        prev_k = k
    gfs = sorted(frames)
    table = TrackTable(step_hz=5.0)
    # choisit le préréglage de TRACKER_PRESETS : SAM (segments indépendants), YOLO-seg (suivi continu avec
    # masques) ou YOLO détection (suivi continu, boîtes seules)
    has_masks = any(o.get("mask_rle") for objs in frames.values() for o in objs)
    table.tracker = "sam" if not continuous else ("yoloseg" if has_masks else "yolo")
    table.masks = []  # par pas : liste de RLE (ou None), dans le même ordre que table.objs[t]
    for g in gfs:
        objs = sorted(frames[g], key=lambda o: o["obj_id"])
        table.append([o["obj_id"] for o in objs], [o["box_xywh"] for o in objs], [o["score"] for o in objs], frame=g)
        table.masks.append([o.get("mask_rle") for o in objs])
    return meta, table


def to_full(meta, box):
    x0, y0, _, _ = meta["crop_xywh"]
    ow, oh = meta["out_size"]
    s = meta["scale"]
    bx, by, bw, bh = box
    return [x0 + bx * ow / s, y0 + by * oh / s, bw * ow / s, bh * oh / s]


def filter_table(meta, table: TrackTable, hull_slack: float | None = 20.0, min_len: int = 0):
    """Retire les objets qui ne peuvent pas être une chèvre du parc, avant le HMM.

    - hull_slack : le centre de la boîte doit être dans l'enveloppe convexe des boîtes annotées
      (meta["roi_hull"], pixels pleine résolution), à `hull_slack` px près ; None désactive le test.
      La découpe des segments déborde du parc : SAM y suit aussi des chèvres des parcs voisins.
    - min_len : une piste présente sur moins de `min_len` pas au total est retirée.

    Renvoie (nouvelle table, keep) ; keep[t] donne les indices conservés au pas t, pour filtrer
    de la même façon des tableaux alignés sur la table d'origine (probabilités du classifieur).
    """
    hull = np.array(meta["roi_hull"], np.float32).reshape(-1, 1, 2) if hull_slack is not None else None
    length: dict[int, int] = defaultdict(int)
    for o in table.objs:
        for x in o.tolist():
            length[x] += 1
    out = TrackTable(step_hz=table.step_hz)
    masks = getattr(table, "masks", None)
    out.masks = [] if masks is not None else None
    keep = []
    for t in range(table.T):
        k = []
        for j, (o, b) in enumerate(zip(table.objs[t].tolist(), table.boxes[t])):
            if length[o] < min_len:
                continue
            if hull is not None:
                x, y, w, h = to_full(meta, b)
                if cv2.pointPolygonTest(hull, (float(x + w / 2), float(y + h / 2)), True) < -hull_slack:
                    continue
            k.append(j)
        k = np.array(k, dtype=np.int64)
        keep.append(k)
        out.append(table.objs[t][k].tolist(), np.asarray(table.boxes[t]).reshape(-1, 4)[k].tolist(),
                   np.asarray(table.scores[t])[k].tolist(), frame=table.frames[t])
        if masks is not None:
            out.masks.append([masks[t][j] for j in k])
    out.tracker = getattr(table, "tracker", "sam")
    return out, keep


# Réglages par traqueur. Chaque valeur, son origine et les essais qui la justifient sont consignés dans
# docs/journal_reglages.md (entrées R1 à R6) ; ne pas modifier une valeur sans y ajouter une entrée.
# - SAM 3 n'a fait aucun échange d'identité sur 826 chèvres-minutes : p_swap bas. Ses boîtes de chèvres
#   couchées côte à côte oscillent autour du seuil de contact : on fusionne les séparations de moins de
#   2 s et on ignore les contacts de moins de 1 s (R2).
# - YOLO-seg : indices du classifieur non atténués (tau = 1) et seuil d'étiquetage abaissé à 0,3 (R6) ;
#   le regroupement des contacts et p_swap sont ceux de YOLO, sans effet mesurable sur YOLO-seg (R5).
# - tau = 0,3 et accept = 0,5 pour SAM et YOLO : valeurs choisies a priori, inchangées (R6).
TRACKER_PRESETS = {
    "sam": {"hull_slack": 20.0, "min_len": 0, "contact_merge": 10, "contact_min_steps": 5, "p_swap": 0.02,
            "tau": 0.3, "accept": 0.5},
    "yolo": {"hull_slack": 20.0, "min_len": 0, "contact_merge": 5, "contact_min_steps": 5, "p_swap": 0.2,
             "tau": 0.3, "accept": 0.5},
    "yoloseg": {"hull_slack": 20.0, "min_len": 0, "contact_merge": 5, "contact_min_steps": 5, "p_swap": 0.2,
                "tau": 1.0, "accept": 0.3},
}


def add_track_args(ap: argparse.ArgumentParser) -> None:
    g = ap.add_argument_group("pistes et HMM (par défaut : préréglage du traqueur, voir TRACKER_PRESETS)")
    g.add_argument("--hull-slack", type=float, help="tolérance en px autour du parc ; négatif = pas de filtre")
    g.add_argument("--min-len", type=int, help="longueur minimale d'une piste, en pas")
    g.add_argument("--contact-merge", type=int, help="séparations fusionnées dans un même contact, en pas")
    g.add_argument("--contact-min-steps", type=int, help="durée minimale d'un contact, en pas")
    g.add_argument("--p-swap", type=float, help="probabilité d'échange à la fin d'un contact")
    g.add_argument("--tau", type=float, help="atténuation des indices du classifieur (1 = non atténués)")
    g.add_argument("--accept", type=float, help="probabilité a posteriori minimale pour donner une étiquette")


def prepare_tracks(meta, table: TrackTable, args=None):
    """Applique le préréglage du traqueur (surchargé par les options en ligne de commande).

    Renvoie (table filtrée, keep, contacts, réglages) ; voir filter_table pour keep.
    """
    s = dict(TRACKER_PRESETS[getattr(table, "tracker", "sam")])
    for k in s:
        v = getattr(args, k, None) if args is not None else None
        if v is not None:
            s[k] = v
    out, keep = filter_table(meta, table, hull_slack=None if s["hull_slack"] < 0 else s["hull_slack"],
                             min_len=s["min_len"])
    contacts = detect_contacts(out, min_steps=s["contact_min_steps"], merge_gap=s["contact_merge"])
    s["tracker"] = out.tracker
    return out, keep, contacts, s


def classify_all(*args, **kwargs):
    import torch
    with torch.no_grad():
        return _classify_all(*args, **kwargs)


def _classify_all(meta, table: TrackTable, video: str, weights: str | list[str], n_classes: int, size: int, pad: float,
                  device: str = "cuda", steps: set[int] | None = None, use_mask: bool = False):
    """Probabilités du classifieur pour chaque piste à chaque pas (ou seulement à `steps` ; les autres restent uniformes).
    Avec use_mask, les pixels hors du masque SAM de la piste sont mis en gris (comme dans build_track_crops.py).

    `weights` peut être une liste de poids : chaque découpe passe alors dans tous les modèles, et la vidéo n'est
    décodée qu'une fois (le décodage, et non le réseau, limite la vitesse). On reçoit une liste de résultats, un par
    modèle, chacun identique à ce que donnerait un appel séparé."""
    import torch
    import torchvision.transforms as T
    from PIL import Image
    from appearance_finetune import Net
    from goat_id.backbones import IMAGENET
    from goat_id.sam3_io import rle_decode
    x0, y0, _, _ = meta["crop_xywh"]
    ow, oh = meta["out_size"]
    sc = meta["scale"]
    ch_w, ch_h = int(round(ow / sc)), int(round(oh / sc))
    many = not isinstance(weights, str)
    nets = []
    for w in (weights if many else [weights]):
        net = Net(n_classes).to(device).eval()
        net.load_state_dict(torch.load(w, map_location=device))
        nets.append(net)
    tf = T.Compose([T.Resize((size, size)), T.ToTensor(), T.Normalize(*IMAGENET)])
    want = {f: t for t, f in enumerate(table.frames) if steps is None or t in steps}
    per_net: list[list[np.ndarray]] = [[np.full((len(o), n_classes), 1.0 / n_classes) for o in table.objs] for _ in nets]
    cap = cv2.VideoCapture(video)
    last = max(want)
    batch, index = [], []

    def flush():
        if not batch:
            return
        x = torch.stack(batch).to(device)
        for net, probs in zip(nets, per_net):
            with torch.autocast("cuda", dtype=torch.float16):
                p = torch.softmax(net(x)[0].float(), 1).cpu().numpy()
            for (t, j), pr in zip(index, p):
                probs[t][j] = pr
        batch.clear()
        index.clear()

    for fi in range(last + 1):
        ok = cap.grab()
        if not ok:
            break
        if fi not in want:
            continue
        _, im = cap.retrieve()
        t = want[fi]
        H, W = im.shape[:2]
        for probs in per_net:
            probs[t] = np.full((len(table.objs[t]), n_classes), 1.0 / n_classes)  # remplacé par le réseau si découpe valide
        rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        for j, box in enumerate(table.boxes[t]):
            x, y, w, h = to_full(meta, box)
            a0, b0 = int(max(0, x - pad * w)), int(max(0, y - pad * h))
            a1, b1 = int(min(W, x + w + pad * w)), int(min(H, y + h + pad * h))
            if a1 - a0 < 8 or b1 - b0 < 8:
                continue
            crop = rgb[b0:b1, a0:a1]
            if use_mask:
                rle = table.masks[t][j]
                if rle is None:
                    continue
                # projeter la fenêtre de découpe dans le masque de l'image du segment et ne redimensionner que cette fenêtre
                m = rle_decode(rle)
                cx0, cy0 = int(np.floor((a0 - x0) * sc)), int(np.floor((b0 - y0) * sc))
                cx1, cy1 = int(np.ceil((a1 - x0) * sc)), int(np.ceil((b1 - y0) * sc))
                win = np.zeros((max(cy1 - cy0, 1), max(cx1 - cx0, 1)), np.uint8)
                sy0, sx0 = max(cy0, 0), max(cx0, 0)
                sy1, sx1 = min(cy1, m.shape[0]), min(cx1, m.shape[1])
                if sy1 > sy0 and sx1 > sx0:
                    win[sy0 - cy0:sy1 - cy0, sx0 - cx0:sx1 - cx0] = m[sy0:sy1, sx0:sx1]
                win = cv2.resize(win, (a1 - a0, b1 - b0), interpolation=cv2.INTER_NEAREST)
                crop = np.where(win[..., None] > 0, crop, 127).astype(np.uint8)
            batch.append(tf(Image.fromarray(crop)))
            index.append((t, j))
            if len(batch) == 256:
                flush()
    flush()
    return per_net if many else per_net[0]


def schedule_mask(table: TrackTable, kind: str, sec: float, contacts) -> list[np.ndarray]:
    """Détermine quelles entrées (pas, piste) reçoivent un appel au classifieur."""
    hz = table.step_hz
    out = [np.zeros(len(o), bool) for o in table.objs]
    if kind == "every":
        stride = max(1, int(round(sec * hz)))
        # décalage de phase (multiple de 1 s) pour que les calendriers espacés n'échantillonnent pas exactement
        # les images annotées, situées à des minutes entières ; sinon le classifieur « verrait » toujours l'instant d'évaluation
        offset = (stride // 2) // 5 * 5
        for t in range(offset, table.T, stride):
            out[t][:] = True
        return out
    ev = contacts_by_step(contacts)
    tmax, delay = int(round(sec * hz)), int(round(2 * hz))
    pending: dict[int, set] = defaultdict(set)
    last: dict[int, int] = {}
    for t in range(table.T):
        for a, b in ev.get(t, []):
            pending[t].update((a, b))
            pending[t + delay].update((a, b))
        want = pending.pop(t, set())
        for j, o in enumerate(table.objs[t].tolist()):
            if o in want or o not in last or t - last[o] >= tmax:
                out[t][j] = True
                last[o] = t
    return out


def evaluate(meta, table: TrackTable, labels, ann: pd.DataFrame, goats: list[str], iou_thr: float = 0.3) -> dict:
    gi = {g: i for i, g in enumerate(goats)}
    pos = {f: t for t, f in enumerate(table.frames)}
    n = correct = labelled = matched = 0
    for vf, g in ann.groupby("video_frame"):
        if vf not in pos:
            continue
        t = pos[vf]
        sb = np.array([to_full(meta, b) for b in table.boxes[t]]).reshape(-1, 4)
        gb = g[["x", "y", "w", "h"]].to_numpy(float)
        iou = box_iou(gb, sb)
        hit = {}
        if iou.size:
            r, c = linear_sum_assignment(-iou)
            hit = {i: j for i, j in zip(r, c) if iou[i, j] >= iou_thr}
        for i, goat in enumerate(g.goat_id):
            n += 1
            if i not in hit:
                continue
            matched += 1
            lab = int(labels[t][hit[i]])
            labelled += lab >= 0
            correct += lab == gi[goat]
    return {"annotated_goats": n, "matched_to_track": matched, "accuracy": round(correct / n, 3),
            "precision": round(correct / max(labelled, 1), 3), "coverage": round(labelled / n, 3)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", required=True)
    ap.add_argument("--tracks", required=True)
    ap.add_argument("--range", default="40-59")
    ap.add_argument("--video", required=True)
    ap.add_argument("--ann", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, default=384)
    ap.add_argument("--pad", type=float, default=0.15)
    ap.add_argument("--mask", action="store_true", help="grise les pixels hors du masque de la piste (pistes SAM uniquement)")
    ap.add_argument("--schedules", default="every:0.2,every:1,every:5,every:10,every:30,every:60,event:30,event:60")
    ap.add_argument("--classify-every", type=float, default=0.0,
                    help="n'exécute le classifieur que toutes les k secondes (0 = à chaque pas) ; limite le calcul")
    add_track_args(ap)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    a, b = (int(v) for v in args.range.split("-"))
    meta, table = load_tracks(Path(args.chunks), Path(args.tracks), list(range(a, b + 1)))
    ann = pd.read_parquet(args.ann)
    goats = sorted(ann.goat_id.unique())
    cache = out / "probs.npz"
    t0 = time.time()
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        probs = list(z["probs"])
    else:
        steps = None
        if args.classify_every > 0:
            stride = max(1, int(round(args.classify_every * table.step_hz)))
            steps = set(range(0, table.T, stride)) | {table.frames.index(f) for f in ann.video_frame.unique()
                                                       if f in table.frames}
        probs = classify_all(meta, table, args.video, args.weights, len(goats), args.size, args.pad,
                             steps=steps, use_mask=args.mask)
        np.savez(cache, probs=np.array(probs, dtype=object))
    print(f"classifieur : {sum(len(p) for p in probs)} découpes en {time.time() - t0:.0f} s", flush=True)
    # le cache porte sur la table non filtrée, ce qui le garde valable quand on change les réglages
    table, keep, contacts, settings = prepare_tracks(meta, table, args)
    probs = [p[k] for p, k in zip(probs, keep)]
    (out / "settings.json").write_text(json.dumps(settings, indent=1))
    print(f"réglages : {settings} ; {np.mean([len(o) for o in table.objs]):.1f} pistes par pas, "
          f"{len(contacts) / (table.T / table.step_hz / 60):.0f} contacts par minute", flush=True)
    n = len(goats)
    rows = []

    # référence : décisions image par image, sans suivi
    lab_argmax = [p.argmax(1) if len(p) else np.zeros(0, int) for p in probs]
    lab_hung = []
    for p in probs:
        lab = np.full(len(p), -1)
        if len(p):
            r, c = linear_sum_assignment(-np.log(p + 1e-9))
            lab[r] = c
        lab_hung.append(lab)
    rows.append({"method": "per-frame argmax (no tracking)", "calls_per_goat_min": 300 / 1,
                 **evaluate(meta, table, lab_argmax, ann, goats)})
    rows.append({"method": "per-frame Hungarian (no tracking)", "calls_per_goat_min": 300 / 1,
                 **evaluate(meta, table, lab_hung, ann, goats)})
    minutes = table.T / table.step_hz / 60
    for kind, sec in [(s.split(":")[0], float(s.split(":")[1])) for s in args.schedules.split(",")]:
        mask = schedule_mask(table, kind, sec, contacts)
        for smoothing in ("forward_backward", "forward"):
            ev = Evidence(n)
            calls = 0
            for t in range(table.T):
                for j in np.flatnonzero(mask[t]):
                    ev.add(t, int(table.objs[t][j]), classifier_loglr(probs[t][j], settings["tau"]))
                    calls += 1
            params = AssignParams(smoothing=smoothing, p_swap=settings["p_swap"], accept=settings["accept"])
            labels, _, _ = identify(table, ev, n, params, contacts=contacts)
            n_tracks_avg = np.mean([len(o) for o in table.objs])
            rows.append({"method": f"HMM {smoothing}, classifier {kind} {sec:g}s",
                         "calls_per_goat_min": round(calls / minutes / max(n_tracks_avg, 1), 1),
                         **evaluate(meta, table, labels, ann, goats)})
            print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "e2e_results.csv", index=False)
    md = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    md += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    (out / "summary.md").write_text("\n".join(md) + "\n")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
