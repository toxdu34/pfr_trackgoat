"""Évaluation sur une autre heure (19 h–21 h), avec des règles fixées avant de recevoir les annotations.

Ce script ne demande ni carte graphique ni PyTorch : il relit les pistes et les probabilités du classifieur calculées
sur la machine de calcul (probs_heure.py pour 19 h et 20 h, caches d'e2e_identify.py pour 18 h).

Entrées
- --data : dossier du paquet rapatrié de la machine de calcul : chunks/, pistes/ (fichiers de segments sans les pixels
  des masques), probs_18h/, probs_19h_20h/ et l'annotation de 18 h.
- --ann : le ou les fichiers boites_completees_*.csv renvoyés par les annotateurs (format décrit dans
  preannotation_ch1_19h-21h/a_annoter/LISEZMOI.md). Séparateur et virgule décimale de la version française d'Excel
  acceptés.
- --contour : docs/reglages/parc_ch1.json (R8).
- --controle-18h : au lieu de 19 h–21 h, évalue le test de 18 h (minutes 40–59) avec l'annotation de 18 h et compare
  les exactitudes à docs/reglages/equilibrage_graines.csv. Sert à vérifier le script avant de l'utiliser pour de bon.

Lecture des annotations
- goat_id G01–G14 : chèvre du parc, comptée. « X » : pas une chèvre du parc. « ? » : identité incertaine pour
  l'annotateur, retirée du compte et signalée. Les boîtes X et ? participent quand même à l'appariement, pour ne pas
  laisser une autre chèvre prendre leur piste.
- Case vide : ligne non remplie. Le script s'arrête, sauf avec --accepter-incomplet.
- Image d'une ligne ajoutée : video_frame, sinon video + frame_index (minute × 300 images).
- Signalé : une chèvre deux fois sur une même image, une image sans ses 14 chèvres, une image manquante.

Mesure (comme e2e_identify.evaluate). À chaque image annotée, les boîtes annotées sont appariées aux boîtes des pistes
par IoU ≥ 0,3 (algorithme hongrois). Une chèvre est juste si l'étiquette de sa piste est la bonne.
Exactitude = justes / chèvres annotées ; précision = justes / chèvres qui ont reçu une étiquette.

Configurations
- Pistes YOLO-seg (préréglage « yoloseg ») et SAM 3.1 (préréglage « sam »), préréglages de TRACKER_PRESETS inchangés.
- Classifieurs : r1 (selftrain_r1, en place) ; masked (18 h seulement, avant l'auto-apprentissage : témoin, il n'a
  jamais vu 19 h–21 h) ; nobal_s1, bal_s0, bal_s1 (les autres graines de R7) ; ens4 (moyenne des probabilités des
  quatre classifieurs auto-entraînés). Sur SAM, r1 seulement.
- Filtres du parc : enveloppe actuelle (« actuel ») et contour tracé à la main (« contour », R8).
- Calendriers : classifieur toutes les 5, 10, 30 et 60 s avec lissage avant-arrière ; toutes les 1 s avec la passe
  avant seule (temps réel). Plus deux références sans suivi : classifieur seul sur l'image (argmax, puis hongrois).

Règles, écrites le 3 décembre 2026, avant de recevoir les annotations de 19 h–21 h. 19 h et 20 h sont réunies.
- R8 (journal_reglages.md) : sur YOLO-seg avec r1, on adopte le contour s'il ne perd aucune chèvre annotée et s'il fait
  au moins aussi bien que l'enveloppe actuelle en moyenne des exactitudes à 5, 10 et 30 s. Une chèvre est perdue si
  elle est rattachée à une piste avec l'enveloppe actuelle et ne l'est plus avec le contour (même définition que
  pen_polygon.py).
- E (ensemble) : avec le filtre retenu par R8, on remplace r1 par ens4 si ens4 dépasse r1 de plus d'une chèvre
  annotée en moyenne à 5, 10 et 30 s, et s'il n'est pas inférieur à r1 sur la validation de 18 h (minutes 34–39 et
  l'image de la minute 40, comme dans tout le journal ; même filtre).
- Tout le reste (témoin, graines seules, SAM, temps réel, détail par chèvre) est rapporté sans rien décider.

Utilisation : python evaluation_heures.py --data DONNEES --ann boites_completees_AB.csv [--ann ...] \
           --contour docs/reglages/parc_ch1.json --out resultats_19h-21h
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parent))

from e2e_identify import TRACKER_PRESETS, filter_table, load_tracks, schedule_mask, to_full  # noqa: E402
from goat_id import AssignParams, Evidence, classifier_loglr, detect_contacts, identify  # noqa: E402
from sam3_eval_chunks import box_iou  # noqa: E402

GOATS = [f"G{i:02d}" for i in range(1, 15)]
GI = {g: i for i, g in enumerate(GOATS)}
AUTO = ["r1", "nobal_s1", "bal_s0", "bal_s1"]  # classifieurs auto-entraînés, moyennés dans ens4
MODELES = {"yoloseg": ["r1", "masked", "nobal_s1", "bal_s0", "bal_s1", "ens4"], "sam": ["r1"]}
DOSSIER_18H = {"r1": "selftrain", "masked": "masked", "nobal_s1": "nobal_s1", "bal_s0": "bal_s0", "bal_s1": "bal_s1"}
CALENDRIERS = [("every", 5.0, "forward_backward"), ("every", 10.0, "forward_backward"),
               ("every", 30.0, "forward_backward"), ("every", 60.0, "forward_backward"), ("every", 1.0, "forward")]
REGLE = (5.0, 10.0, 30.0)  # exactitudes moyennées par les règles (lissage avant-arrière)
IOU = 0.3
ENS: dict = {}  # ensembles évalués, rempli avant la création des processus (hérité par fork)
POLY = None


# ---------------------------------------------------------------- annotations

def lire_csv(f: Path) -> pd.DataFrame:
    head = f.read_text(encoding="utf-8-sig").splitlines()[0]
    sep = ";" if head.count(";") > head.count(",") else ","
    df = pd.read_csv(f, sep=sep, dtype=str, encoding="utf-8-sig", keep_default_na=False)
    df.columns = [c.strip() for c in df.columns]
    for c in ("video", "boite", "goat_id"):
        if c not in df:
            df[c] = ""
    for c in ("frame_index", "video_frame", "x", "y", "w", "h"):
        col = df[c] if c in df else pd.Series("", index=df.index)
        df[c] = pd.to_numeric(col.astype(str).str.replace(",", ".").str.strip(), errors="coerce")
    df["fichier"] = f.name
    df["ligne"] = np.arange(len(df)) + 2  # numéro de ligne dans le fichier, en-tête = 1
    return df


def heure_de(video: str) -> str | None:
    m = re.search(r"_20250602(\d{2})0000_", str(video))
    return f"{m.group(1)}h" if m else None


def lire_annotations(fichiers: list[Path], step: int, accepter_incomplet: bool) -> tuple[pd.DataFrame, list[str]]:
    df = pd.concat([lire_csv(f) for f in fichiers], ignore_index=True)
    g = df.goat_id.astype(str).str.strip().str.upper().str.replace(r"^G(\d)$", r"G0\1", regex=True)
    df["goat_id"] = g
    df["heure"] = df.video.map(heure_de)
    df["video_frame"] = df.video_frame.fillna(df.frame_index * step)
    notes = []
    ou = lambda d: ", ".join(f"{a}:{b}" for a, b in zip(d.fichier, d.ligne))  # noqa: E731
    vides = df[g == ""]
    if len(vides):
        notes.append(f"{len(vides)} ligne(s) sans goat_id : {ou(vides)}")
        if not accepter_incomplet:
            raise SystemExit("\n".join(notes) + "\nCompléter ces lignes, ou relancer avec --accepter-incomplet.")
        df = df[g != ""]
    inconnus = df[~df.goat_id.isin(GOATS + ["X", "?"])]
    if len(inconnus):
        raise SystemExit(f"goat_id inattendu ({sorted(set(inconnus.goat_id))}) : {ou(inconnus)}")
    sans = df[df.heure.isna() | df.video_frame.isna() | df[["x", "y", "w", "h"]].isna().any(axis=1)]
    if len(sans):
        raise SystemExit(f"image ou boîte introuvable (video, frame_index/video_frame, x, y, w, h) : {ou(sans)}")
    df["video_frame"] = df.video_frame.astype(int)
    for (h, vf), im in df.groupby(["heure", "video_frame"]):
        chev = im[im.goat_id.isin(GOATS)].goat_id
        doubles = sorted(k for k, v in Counter(chev).items() if v > 1)
        manque = sorted(set(GOATS) - set(chev))
        if doubles:
            notes.append(f"{h} minute {vf // step} : en double {doubles}")
        if manque:
            notes.append(f"{h} minute {vf // step} : absente(s) {manque}")
    for h, d in df.groupby("heure"):
        mins = sorted(set(d.video_frame // step))
        notes.append(f"{h} : {len(mins)} image(s) (minutes {mins}), {int(d.goat_id.isin(GOATS).sum())} chèvres, "
                     f"{int((d.goat_id == 'X').sum())} X, {int((d.goat_id == '?').sum())} ?, "
                     f"{int((d.boite.astype(str).str.strip() == '').sum())} ligne(s) ajoutée(s)")
    return df, notes


# ---------------------------------------------------------------- ensembles évalués

def definir_ensembles(D: Path, ann: pd.DataFrame, ann18: pd.DataFrame, controle: bool) -> None:
    def p1921(h):
        return lambda tr, m: D / f"probs_19h_20h/{tr}_{h}_{m}/probs.npz"

    def p18(suf):
        return lambda tr, m: D / f"probs_18h/e2e_{tr}_{DOSSIER_18H[m]}_{suf}/probs.npz"

    if controle:
        ENS["18h_test"] = dict(chunks=D / "chunks/chunks_ch1_18h", minutes=range(40, 60),
                               pistes={"yoloseg": D / "pistes/yoloseg_ch1_18h", "sam": D / "pistes/sam3_ch1_18h"},
                               probs=p18("ch1_18h"), ann=ann18[ann18.frame_index.between(40, 59)])
    else:
        for h in sorted(ann.heure.unique()):
            ENS[h] = dict(chunks=D / f"chunks/chunks_ch1_{h}", minutes=range(0, 60),
                          pistes={"yoloseg": D / f"pistes/yoloseg_ch1_{h}", "sam": D / f"pistes/sam3_ch1_{h}"},
                          probs=p1921(h), ann=ann[ann.heure == h])
    # La dernière image du segment 39 est celle de la minute 40 : elle a toujours été comptée dans la validation
    # (98 chèvres, 7 images), et on garde cette définition pour rester comparable au journal des réglages.
    ENS["18h_val"] = dict(chunks=D / "chunks/chunks_ch1_18h", minutes=range(34, 40),
                          pistes={"yoloseg": D / "pistes/yoloseg_ch1_18h_val", "sam": D / "pistes/sam3_ch1_18h"},
                          probs=p18("val34_39"), ann=ann18[ann18.frame_index.between(34, 40)])


def apparier(meta, t, ann: pd.DataFrame):
    """Une entrée par boîte annotée : (pas, colonne de la piste ou -1, goat_id). Toutes les boîtes (X et ? compris)
    participent à l'appariement."""
    pos = {f: s for s, f in enumerate(t.frames)}
    rows = []
    for vf, g in ann.groupby("video_frame"):
        if vf not in pos:
            raise SystemExit(f"image {vf} absente des pistes")
        s = pos[vf]
        sb = np.array([to_full(meta, b) for b in t.boxes[s]]).reshape(-1, 4)
        iou = box_iou(g[["x", "y", "w", "h"]].to_numpy(float), sb)
        hit = {}
        if iou.size:
            r, c = linear_sum_assignment(-iou)
            hit = {i: j for i, j in zip(r, c) if iou[i, j] >= IOU}
        rows += [(s, hit.get(i, -1), goat) for i, goat in enumerate(g.goat_id)]
    return rows


def charger_probs(e, tracker, modele, table):
    noms = AUTO if modele == "ens4" else [modele]
    fs = [e["probs"](tracker, m) for m in noms]
    if not all(f.exists() for f in fs):
        return None
    arr = [list(np.load(f, allow_pickle=True)["probs"]) for f in fs]
    for a in arr:
        if len(a) != table.T or any(len(p) != len(o) for p, o in zip(a, table.objs)):
            raise SystemExit(f"probabilités non alignées sur les pistes : {fs}")
    return [np.mean([a[t] for a in arr], axis=0) for t in range(table.T)]


def tache(cfg):
    nom, tracker, filtre, modele = cfg
    e = ENS[nom]
    meta, table = load_tracks(e["chunks"], e["pistes"][tracker], list(e["minutes"]))
    table.masks = None
    probs = charger_probs(e, tracker, modele, table)
    if probs is None:
        return None
    s = TRACKER_PRESETS[table.tracker]
    meta_f = dict(meta, roi_hull=POLY) if filtre == "contour" else meta
    t2, keep = filter_table(meta_f, table, hull_slack=s["hull_slack"])
    p2 = [q[k] for q, k in zip(probs, keep)]
    con = detect_contacts(t2, min_steps=s["contact_min_steps"], merge_gap=s["contact_merge"])
    rows = apparier(meta, t2, e["ann"])
    occupees = defaultdict(set)  # pistes rattachées à une boîte annotée (chèvre, X ou ?)
    for st, j, _ in rows:
        if j >= 0:
            occupees[st].add(j)
    base = {"ensemble": nom, "pistes": tracker, "filtre": filtre, "modele": modele,
            "objets_par_pas": round(float(np.mean([len(o) for o in t2.objs])), 1)}
    rattache = {(st, i): j >= 0 for i, (st, j, g) in enumerate(rows) if g in GI}

    def noter(methode, labels):
        r = dict(base, methode=methode, annotees=0, rattachees=0, justes=0, etiquetees=0, fausses=0, incertaines=0,
                 prises_par_piste_non_annotee=0)
        par_chevre = Counter()
        for st, j, g in rows:
            if g not in GI:
                continue
            r["annotees"] += 1
            par_chevre[(g, "n")] += 1
            if j < 0:
                continue
            r["rattachees"] += 1
            lab = int(labels[st][j])
            r["etiquetees"] += lab >= 0
            if lab == GI[g]:
                r["justes"] += 1
                par_chevre[(g, "justes")] += 1
            elif lab >= 0:
                r["fausses"] += 1
            else:
                r["incertaines"] += 1
                autres = [k for k in range(len(labels[st])) if k not in occupees[st]]
                r["prises_par_piste_non_annotee"] += any(int(labels[st][k]) == GI[g] for k in autres)
        return r, par_chevre

    res, chevres = [], []
    pas = sorted({st for st, _, _ in rows})
    seule = [np.full(len(o), -1) for o in t2.objs]
    hong = [np.full(len(o), -1) for o in t2.objs]
    for st in pas:
        if len(p2[st]):
            seule[st] = p2[st].argmax(1)
            r_, c_ = linear_sum_assignment(-np.log(p2[st] + 1e-9))
            hong[st][r_] = c_
    for meth, lab in (("image seule (argmax)", seule), ("image seule (hongrois)", hong)):
        res.append(noter(meth, lab)[0])
    for kind, sec, lissage in CALENDRIERS:
        m = schedule_mask(t2, kind, sec, con)
        ev = Evidence(len(GOATS))
        for st in range(t2.T):
            for j in np.flatnonzero(m[st]):
                ev.add(st, int(t2.objs[st][j]), classifier_loglr(p2[st][j], s["tau"]))
        params = AssignParams(smoothing=lissage, p_swap=s["p_swap"], accept=s["accept"])
        labels, _, _ = identify(t2, ev, len(GOATS), params, contacts=con)
        meth = f"{'avant-arrière' if lissage == 'forward_backward' else 'avant seule'}, {sec:g} s"
        r, pc = noter(meth, labels)
        res.append(r)
        if sec == 10.0:
            chevres += [dict(base, chevre=g, annotees=pc[(g, "n")], justes=pc[(g, "justes")]) for g in GOATS]
    return res, chevres, {(nom, tracker, filtre, modele): rattache}


# ---------------------------------------------------------------- règles

def score(df, nom, tracker, filtre, modele):
    """Moyenne des exactitudes à 5, 10 et 30 s (None si la configuration n'a pas été calculée) et nombre de chèvres."""
    d = df[(df.ensemble == nom) & (df.pistes == tracker) & (df.filtre == filtre) & (df.modele == modele)]
    acc = []
    for s in REGLE:
        x = d[d.methode == f"avant-arrière, {s:g} s"]
        if x.annotees.sum() == 0:
            return None, 0
        acc.append(x.justes.sum() / x.annotees.sum())
    return float(np.mean(acc)), int(d[d.methode == "avant-arrière, 10 s"].annotees.sum())


def regles(df, rattache, cible: str) -> list[str]:
    out = []
    perdues = sum(1 for k, v in rattache[(cible, "yoloseg", "actuel", "r1")].items()
                  if v and not rattache[(cible, "yoloseg", "contour", "r1")].get(k, False))
    sa, n = score(df, cible, "yoloseg", "actuel", "r1")
    sc, _ = score(df, cible, "yoloseg", "contour", "r1")
    contour = perdues == 0 and sc >= sa
    out.append(f"R8 ({cible}, YOLO-seg, r1) : moyenne 5/10/30 s {sa:.2%} avec l'enveloppe actuelle, {sc:.2%} avec le "
               f"contour ; {perdues} chèvre(s) perdue(s) par le contour sur {n}. "
               f"Décision : {'ADOPTER le contour' if contour else 'garder l enveloppe actuelle'}.")
    f = "contour" if contour else "actuel"
    er, _ = score(df, cible, "yoloseg", f, "r1")
    ee, _ = score(df, cible, "yoloseg", f, "ens4")
    vr, _ = score(df, "18h_val", "yoloseg", f, "r1")
    ve, _ = score(df, "18h_val", "yoloseg", f, "ens4")
    if None in (er, ee, vr, ve):
        return out + ["E : non calculable (probabilités manquantes)."]
    ens = ee - er > 1 / n and ve >= vr
    out.append(f"E ({cible}, YOLO-seg, filtre {f}) : ens4 {ee:.2%} contre r1 {er:.2%} (écart {100 * (ee - er):+.2f} "
               f"points, une chèvre = {100 / n:.2f}) ; validation 18 h {ve:.2%} contre {vr:.2%}. "
               f"Décision : {'REMPLACER r1 par ens4' if ens else 'garder r1'}.")
    return out


def en_markdown(vue: pd.DataFrame) -> str:
    """Tableau markdown simple (sans dépendance à tabulate), pourcentages à une décimale."""
    noms = list(vue.index.names) + [str(c) for c in vue.columns]
    lignes = ["| " + " | ".join(noms) + " |", "|" + "---|" * len(noms)]
    for idx, r in vue.iterrows():
        idx = idx if isinstance(idx, tuple) else (idx,)
        lignes.append("| " + " | ".join([str(i) for i in idx] + ["" if pd.isna(v) else f"{100 * v:.1f}" for v in r]) + " |")
    return "\n".join(lignes)


# ---------------------------------------------------------------- programme

def main() -> None:
    global POLY
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--ann", action="append", type=Path, default=[])
    ap.add_argument("--contour", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--controle-18h", action="store_true")
    ap.add_argument("--accepter-incomplet", action="store_true")
    ap.add_argument("--processus", type=int, default=8)
    args = ap.parse_args()
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.max_rows", 500)
    POLY = json.loads(args.contour.read_text())["polygon"]
    args.out.mkdir(parents=True, exist_ok=True)
    ann18 = pd.read_parquet(next(args.data.glob("annotations_*18*0000_5x.parquet")))
    step = json.loads((args.data / "chunks/chunks_ch1_18h/meta.json").read_text())["step"]
    notes = []
    if args.controle_18h:
        ann = None
    else:
        if not args.ann:
            raise SystemExit("--ann est requis (ou --controle-18h)")
        ann, notes = lire_annotations(args.ann, step, args.accepter_incomplet)
    definir_ensembles(args.data, ann, ann18, args.controle_18h)
    cfgs = [(nom, tr, f, m) for nom in ENS for tr, ms in MODELES.items() for f in ("actuel", "contour") for m in ms]
    with Pool(args.processus) as pool:
        sorties = [s for s in pool.map(tache, cfgs, chunksize=1) if s is not None]
    df = pd.DataFrame([r for s in sorties for r in s[0]])
    ch = pd.DataFrame([r for s in sorties for r in s[1]])
    rattache = {k: v for s in sorties for k, v in s[2].items()}
    cibles = ["18h_test"] if args.controle_18h else [n for n in ENS if n != "18h_val"]
    if len(cibles) > 1:  # 19 h et 20 h réunies
        cle = ["pistes", "filtre", "modele", "methode"]
        num = ["annotees", "rattachees", "justes", "etiquetees", "fausses", "incertaines", "prises_par_piste_non_annotee"]
        tot = df[df.ensemble.isin(cibles)].groupby(cle, as_index=False)[num].sum()
        tot["ensemble"] = "+".join(cibles)
        tot["objets_par_pas"] = np.nan
        df = pd.concat([df, tot], ignore_index=True)
        tc = ch[ch.ensemble.isin(cibles)].groupby(["pistes", "filtre", "modele", "chevre"], as_index=False)[["annotees", "justes"]].sum()
        tc["ensemble"] = "+".join(cibles)
        ch = pd.concat([ch, tc], ignore_index=True)
        for k in {k[1:] for k in rattache if k[0] in cibles}:
            rattache[("+".join(cibles),) + k] = {(c, *a): v for c in cibles if (c,) + k in rattache
                                                 for a, v in rattache[(c,) + k].items()}
        cibles.append("+".join(cibles))
    df["exactitude"] = (df.justes / df.annotees).round(3)
    df["precision"] = (df.justes / df.etiquetees.clip(lower=1)).round(3)
    df.to_csv(args.out / "resultats.csv", index=False)
    ch.to_csv(args.out / "par_chevre_10s.csv", index=False)
    principal = cibles[-1]
    texte = ["# Évaluation " + ("de contrôle sur 18 h" if args.controle_18h else "sur 19 h–21 h"), ""]
    texte += ["## Annotations", ""] + [f"- {n}" for n in notes] + [""] if notes else []
    texte += (["## Règles (contrôle : calculées sur le test de 18 h, qui a servi aux réglages ; aucune valeur de "
               "décision)"] if args.controle_18h else ["## Règles"]) + [""]
    texte += [f"- {r}" for r in regles(df, rattache, principal)] + [""]
    vue = df[df.ensemble == principal].pivot_table(index=["pistes", "filtre", "modele"], columns="methode",
                                                    values="exactitude", sort=False)
    texte += [f"## Exactitude, {principal}", "", en_markdown(vue), ""]
    if args.controle_18h:
        ref = pd.read_csv(Path(__file__).resolve().parents[2] / "docs/reglages/equilibrage_graines.csv")
        nommer = {"selftrain_r1": "r1", "nobal_s1": "nobal_s1", "bal_s0": "bal_s0", "bal_s1": "bal_s1"}
        ecarts = []
        for r in ref.itertuples():
            ens = "18h_test" if r.ensemble == "test" else "18h_val"
            for s in (5, 10, 30):
                d = df[(df.ensemble == ens) & (df.pistes == "yoloseg") & (df.filtre == r.filtre) &
                       (df.modele == nommer[r.modele]) & (df.methode == f"avant-arrière, {s} s")]
                ecarts.append(abs(float(d.exactitude.iloc[0]) - getattr(r, f"acc{s}")))
        texte += [f"## Contrôle : écart maximal avec equilibrage_graines.csv ({len(ecarts)} valeurs) : {max(ecarts):.4f}", ""]
    (args.out / "resume.md").write_text("\n".join(texte))
    print("\n".join(texte))


if __name__ == "__main__":
    main()
