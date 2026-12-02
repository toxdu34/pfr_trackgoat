"""R8 (suite) — Contour du parc tracé à la main, comparé une seule fois au filtre actuel, sur le test et la validation.

Le contour (docs/reglages/parc_ch1.json) a été tracé sur l'image 0 de 18 h, avant toute évaluation : pied de la clôture
en haut, à droite et en bas, cornadis à gauche, élargi en haut à gauche pour contenir les centres annotés des
minutes 0–33. Tolérance : 20 px, celle du préréglage, non réglée.

Règle, écrite avant de lancer : on adopte le contour pour un traqueur si (1) il ne perd aucune chèvre annotée, ni sur
le test ni sur la validation (même nombre de chèvres rattachées à une piste qu'avec le filtre actuel), (2) sur le test,
la moyenne des exactitudes à 5, 10 et 30 s dépasse le filtre actuel de plus d'une chèvre (0,36 point), et (3) sur la
validation, elle n'est pas inférieure. Avant toute évaluation, le script vérifie que tous les centres annotés des
minutes 0–33 sont dans le contour (à la tolérance près) ; sinon il s'arrête.

Utilisation (machine de calcul) : GOAT_ROOT=/root/goat-id python pen_polygon.py docs/reglages/parc_ch1.json
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pen_filter  # noqa: E402
from pen_filter import ANN, R, SETS, raw, task  # noqa: E402

SLACK = 20.0

if __name__ == "__main__":
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    poly = json.loads(Path(sys.argv[1]).read_text())["polygon"]
    contour = np.array(poly, np.float32).reshape(-1, 1, 2)
    tr = ANN[ANN.frame_index <= 33]
    d = [cv2.pointPolygonTest(contour, (float(x + w / 2), float(y + h / 2)), True) for x, y, w, h in
         zip(tr.x, tr.y, tr.w, tr.h)]
    outside = int(np.sum(np.array(d) < -SLACK))
    print(f"centres annotés des minutes 0-33 hors du contour (tolérance {SLACK:g} px) : {outside} sur {len(d)} ; "
          f"distance minimale au bord : {min(d):.1f} px")
    if outside:
        sys.exit("contour à corriger avant toute évaluation")
    pen_filter.VARIANTS[:] = [pen_filter.VARIANTS[0], ("contour tracé à la main", poly, SLACK)]
    for k in SETS:
        raw(k)
    with Pool(8) as pool:
        df = pd.DataFrame(pool.map(task, [(k, v) for k in SETS for v in range(2)], chunksize=1))
    df["score"] = df[["acc5", "acc10", "acc30"]].mean(axis=1).round(4)
    df.to_csv(R / "logs/diag/pen_polygon.csv", index=False)
    print(df.to_string(index=False))
    for tr_ in ("yoloseg", "sam"):
        g = {(r.set, r.variant): r for r in df[df.tracker == tr_].itertuples()}
        cur, new = pen_filter.VARIANTS[0][0], "contour tracé à la main"
        keeps = all(g[(s, new)].matched >= g[(s, cur)].matched for s in ("test", "val"))
        gain = g[("test", new)].score - g[("test", cur)].score
        val_ok = g[("val", new)].score >= g[("val", cur)].score
        adopt = keeps and gain > 0.0036 and val_ok
        print(f"{tr_} : aucune chèvre perdue {keeps}, gain test {gain * 100:+.2f} points, validation "
              f"{g[('val', cur)].score:.4f} -> {g[('val', new)].score:.4f} : {'ADOPTER' if adopt else 'garder le filtre actuel'}")
