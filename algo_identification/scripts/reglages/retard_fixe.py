"""R9 — Temps réel : afficher l'identité avec quelques secondes de retard (lissage à retard fixe).

Question. En temps réel, on ne connaît pas l'avenir : le HMM n'a que la passe avant, et l'exactitude baisse par rapport
au calcul hors ligne (avant-arrière). Si l'affichage accepte un retard de L secondes, l'identité montrée à l'instant t
peut utiliser les indices jusqu'à t + L : c'est le lissage à retard fixe. Combien de retard faut-il pour retrouver
le hors ligne ?

Calcul (goat_id.assign.posteriors_lag). Passe avant normale (alpha_t), puis, pour chaque image évaluée, une passe
arrière qui part de t + L avec beta = 1 : gamma_t ∝ alpha_t · beta_t. L = 0 redonne la passe avant ; L au-delà de la fin redonne l'avant-arrière (les
deux identités sont vérifiées par le script). Même affectation par pas ensuite (algorithme hongrois, accept, exclusion).

Réglages fixes : pistes YOLO-seg et préréglage « yoloseg », classifieur r1 appelé toutes les 1 s (le calendrier du temps
réel), retards 0, 1, 2, 5, 10, 20, 30 et 60 s, filtre actuel et contour (R8).

Règle, écrite avant de lancer : on retient pour la démonstration le plus petit retard qui, sur le test de 18 h avec le
filtre en place, perd au plus une chèvre annotée par rapport à l'avant-arrière avec le même calendrier. La validation
est lue ensuite, pour vérifier que ce retard y tient aussi. Ce réglage ne change pas les chiffres hors
ligne : il ne concerne que l'affichage en temps réel.

Utilisation : python retard_fixe.py --data DONNEES --contour docs/reglages/parc_ch1.json --out DOSSIER
"""
import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import evaluation_heures as ev_h  # noqa: E402
from evaluation_heures import GI, GOATS, apparier, charger_probs, definir_ensembles  # noqa: E402
from e2e_identify import TRACKER_PRESETS, filter_table, load_tracks, schedule_mask  # noqa: E402
from goat_id import AssignParams, Evidence, classifier_loglr, detect_contacts, identify  # noqa: E402
from goat_id.assign import _assign_step, posteriors_lag  # noqa: E402

RETARDS_S = (0, 1, 2, 5, 10, 20, 30, 60)


def tache(cfg):
    nom, filtre = cfg
    e = ev_h.ENS[nom]
    meta, table = load_tracks(e["chunks"], e["pistes"]["yoloseg"], list(e["minutes"]))
    table.masks = None
    probs = charger_probs(e, "yoloseg", "r1", table)
    s = TRACKER_PRESETS[table.tracker]
    meta_f = dict(meta, roi_hull=ev_h.POLY) if filtre == "contour" else meta
    t2, keep = filter_table(meta_f, table, hull_slack=s["hull_slack"])
    p2 = [q[k] for q, k in zip(probs, keep)]
    con = detect_contacts(t2, min_steps=s["contact_min_steps"], merge_gap=s["contact_merge"])
    rows = apparier(meta, t2, e["ann"])
    pas = sorted({st for st, _, _ in rows})
    m = schedule_mask(t2, "every", 1.0, con)
    ev = Evidence(len(GOATS))
    for st in range(t2.T):
        for j in np.flatnonzero(m[st]):
            ev.add(st, int(t2.objs[st][j]), classifier_loglr(p2[st][j], s["tau"]))
    params = AssignParams(p_swap=s["p_swap"], accept=s["accept"])
    lags = [int(round(r * t2.step_hz)) for r in RETARDS_S] + [t2.T]
    gam = posteriors_lag(t2, ev, con, len(GOATS), lags, params, steps=pas)
    # contrôles : retard 0 = passe avant, retard ≥ T = avant-arrière
    ref = {}
    for lissage in ("forward", "forward_backward"):
        _, _, g = identify(t2, ev, len(GOATS), AssignParams(smoothing=lissage, p_swap=s["p_swap"], accept=s["accept"]),
                           contacts=con)
        ref[lissage] = g
    ecart_avant = max(float(np.abs(gam[0][t] - ref["forward"][t]).max()) for t in pas)
    ecart_aa = max(float(np.abs(gam[t2.T][t] - ref["forward_backward"][t]).max()) for t in pas)
    res = []
    for r_s, lag in zip(list(RETARDS_S) + ["hors ligne"], lags):
        lab = {t: _assign_step(gam[lag][t], len(t2.objs[t]), params)[0] for t in pas}
        n = justes = etiq = 0
        for st, j, g in rows:
            if g not in GI:
                continue
            n += 1
            if j >= 0:
                lj = int(lab[st][j])
                etiq += lj >= 0
                justes += lj == GI[g]
        res.append({"ensemble": nom, "filtre": filtre, "retard_s": r_s, "annotees": n, "justes": justes,
                    "exactitude": round(justes / n, 3), "precision": round(justes / max(etiq, 1), 3),
                    "controle_avant": ecart_avant, "controle_avant_arriere": ecart_aa})
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--contour", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    pd.set_option("display.width", 200)
    ev_h.POLY = json.loads(args.contour.read_text())["polygon"]
    ann18 = pd.read_parquet(next(args.data.glob("annotations_*18*0000_5x.parquet")))
    definir_ensembles(args.data, None, ann18, controle=True)
    with Pool(4) as pool:
        df = pd.DataFrame([r for s in pool.map(tache, [(n, f) for n in ev_h.ENS for f in ("actuel", "contour")]) for r in s])
    args.out.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out / "retard_fixe.csv", index=False)
    print(df.to_string(index=False))
    assert df.controle_avant.max() < 1e-9 and df.controle_avant_arriere.max() < 1e-6, "contrôle échoué"
    t = df[(df.ensemble == "18h_test") & (df.filtre == "actuel")].set_index("retard_s")
    hors = t.loc["hors ligne", "exactitude"]
    ok = [r for r in RETARDS_S if t.loc[r, "justes"] >= t.loc["hors ligne", "justes"] - 1]
    choix = min(ok) if ok else None
    v = df[(df.ensemble == "18h_val") & (df.filtre == "actuel")].set_index("retard_s")
    print(f"\nR9 : hors ligne {hors:.1%} sur le test ; retard retenu : {choix} s "
          f"(test {t.loc[choix, 'exactitude']:.1%}" if choix is not None else "\nR9 : aucun retard ne suffit", end="")
    if choix is not None:
        print(f", validation {v.loc[choix, 'exactitude']:.1%} contre {v.loc['hors ligne', 'exactitude']:.1%} hors ligne)")


if __name__ == "__main__":
    main()
