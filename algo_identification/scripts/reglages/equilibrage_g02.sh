#!/bin/bash
# R7 — G02 : échantillonnage équilibré des classes pour le classifieur auto-entraîné (mêmes pseudo-étiquettes que
# selftrain_r1). Plan 2 × 2 : sans équilibrage = selftrain_r1 (graine 0, déjà entraîné) + graine 1 ; équilibré =
# graines 0 et 1. Chaque modèle est ensuite évalué de bout en bout sur les pistes YOLO-seg (préréglage « yoloseg »),
# test 40–59 et validation 34–39. La règle de choix est appliquée par equilibrage_graines.py.
# Règle, écrite avant l'entraînement : score = moyenne des exactitudes à 5, 10 et 30 s sur le test. On adopte
# l'équilibrage seulement si (1) la moyenne des deux graines équilibrées dépasse celle des deux graines non
# équilibrées de plus d'une chèvre (0,36 point) ET de plus de l'écart entre graines d'une même condition, et (2) sur
# la validation, la moyenne équilibrée n'est pas inférieure. Sinon on garde selftrain_r1.
# Durée : environ 22 min d'entraînement par modèle et 2 min par évaluation sur une RTX 4090.
set -u
cd "${GOAT_ROOT:-/root/goat-id}"
export HF_HOME=$PWD/hf HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
C=code/algo_identification/scripts
ANN=data/annotations_interieur_ch1_main_20250602180000_20250602190000_5x.parquet
V18=data/CLEANED_5x/interieur_ch1_main_20250602180000_20250602190000_5x.mp4
S=every:1,every:5,every:10,every:30,every:60
etape() { echo "$(date +%T) == $1"; }
for run in bal_s0:"--balance --seed 0" bal_s1:"--balance --seed 1" nobal_s1:"--seed 1"; do
  name=${run%%:*}; opts=${run#*:}
  etape "entraînement $name ($opts)"
  .venv/bin/python $C/self_train.py --reuse-pseudo work/selftrain_r1 --base-track work/track_crops_ch1_18h \
    --out work/selftrain_$name $opts > logs/selftrain_$name.log 2>&1 || { echo "ÉCHEC $name"; tail -3 logs/selftrain_$name.log; continue; }
  grep -E '^\{' logs/selftrain_$name.log
done
for name in bal_s0 bal_s1 nobal_s1; do
  W=work/selftrain_$name/miewid_selftrain_masked.pt
  [ -f $W ] || continue
  for set in test:40-59:yoloseg_ch1_18h:ch1_18h val:34-39:yoloseg_ch1_18h_val:val34_39; do
    IFS=: read lab rng trk suf <<< "$set"
    etape "bout en bout $name, $lab"
    .venv/bin/python $C/e2e_identify.py --chunks work/chunks_ch1_18h --tracks work/$trk --range $rng --video $V18 --ann $ANN \
      --weights $W --mask --classify-every 1 --schedules $S --out results/e2e_yoloseg_${name}_$suf > logs/e2e_yoloseg_${name}_$suf.log 2>&1 \
      || { echo "ÉCHEC bout en bout $name $lab"; tail -3 logs/e2e_yoloseg_${name}_$suf.log; }
    grep -E "forward_backward" results/e2e_yoloseg_${name}_$suf/summary.md | cut -d"|" -f2,5,6,7,8
  done
done
etape "terminé"
