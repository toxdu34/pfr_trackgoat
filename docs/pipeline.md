# Pipeline d'identification

Objectif : pour chaque image de la vidéo, dire quelle chèvre (parmi les 14 du parc) se trouve dans chaque piste, ou « incertain ». Le suivi fournit les pistes ; l'identification leur attribue une identité.

```mermaid
flowchart LR
    V["Vidéo ch1 (5 images/s)"] --> P["prepare_chunks.py<br/>segments d'une minute, masque du parc"]
    P --> S["SAM 3.1<br/>sam3_track_chunks.py"]
    P --> Y["YOLO + BoT-SORT<br/>yolo_track_chunks.py"]
    S -- pseudo-étiquettes --> Y
    S --> C["build_track_crops.py<br/>découpes étiquetées le long des pistes"]
    C --> A["appearance_trackcrops.py<br/>classifieur 14 classes (MiewID)"]
    Y --> E["e2e_identify.py<br/>HMM + appariement hongrois"]
    A --> E
    E --> R["identité de chaque piste à chaque instant"]
```

Les commandes ci-dessous supposent que l'on est dans `algo_identification/`, avec les données dans `../data/` et un dossier de travail `../work/`. Aucun de ces dossiers n'est versionné.

## 0. Données attendues

- Vidéos accélérées 5× de la caméra ch1 : une image sur 5 de l'original, soit 5 images par seconde réelle. Exemple : `data/CLEANED_5x/interieur_ch1_main_20250602180000_20250602190000_5x.mp4`.
- Annotations au format parquet : une ligne par chèvre et par image annotée. Colonnes : `video`, `frame_index`, `video_frame`, `t_s`, `datetime`, `goat_id`, `x`, `y`, `w`, `h` (en pixels de l'image 2592×1944). Voir `protocole_annotation.md`.

Le pipeline utilise la caméra ch1 (fisheye au plafond, voir `resultats_2026-12-02.md`). La caméra ch2 filme le même parc en oblique (1280×720) ; elle n'est pas encore utilisée.

![Vue de la caméra ch2](images/vue_camera_ch2.jpg)

## 1. Découper en segments d'une minute

```bash
python scripts/prepare_chunks.py --video data/CLEANED_5x/<vidéo>_5x.mp4 --ann data/<annotations>.parquet --out work/chunks_ch1_18h
```

Chaque segment couvre 301 images (60 s). Deux segments consécutifs partagent une image, ce qui sert à raccorder les pistes. Le masque du parc est l'enveloppe convexe des boîtes annotées, élargie de 60 px : il cache les chèvres des parcs voisins.

## 2. Suivi avec SAM 3.1 (lent, précis)

SAM 3.1 demande un environnement séparé (Python 3.12, `numpy<2`, `setuptools<81`) et des poids à demander sur Hugging Face (`facebook/sam3.1`, accès validé à la main par Meta). Les poids ne sont pas dans le dépôt.

```bash
python scripts/sam3_track_chunks.py --chunks work/chunks_ch1_18h --ckpt <sam3.1_multiplex.pt> --out work/sam3_ch1_18h
```

Le script contourne deux points de SAM 3 sur une carte de 24 Go : FlashAttention 3 est désactivé (réservé aux GPU Hopper), et la détection se fait par lots de 4 images au lieu de 16. Compter environ 1 minute de calcul par minute de vidéo, avec un pic de 16,5 Go de mémoire GPU. Le format de sortie est décrit dans `format_sorties_sam3.md`.

## 3. Évaluer le suivi et propager les étiquettes

```bash
python scripts/sam3_eval_chunks.py --chunks work/chunks_ch1_18h --sam work/sam3_ch1_18h --ann data/<annotations>.parquet --out results/sam3_eval
python scripts/build_track_crops.py --video data/CLEANED_5x/<vidéo>_5x.mp4 --chunks work/chunks_ch1_18h --sam work/sam3_ch1_18h --labels results/sam3_eval/kept_labels.csv --out work/track_crops
```

Une piste qui porte la même chèvre au début et à la fin de la minute reçoit cette étiquette sur toute la minute. On en tire des découpes, une par seconde, en deux versions : avec arrière-plan (`box/`) et sans arrière-plan, grâce au masque SAM (`masked/`).

## 4. Classifieur d'apparence

```bash
python scripts/appearance_trackcrops.py --track work/track_crops --ann-crops work/annotated_ch1_18h --out results/apparence
```

Le classifieur est MiewID (EfficientNetV2-M), affiné en 14 classes. L'apprentissage se fait sur les minutes 0–33 et le test sur les minutes 40–59. Augmentations : recadrage, rotation quelconque (vue de dessus) ; pas de retournement horizontal, car les tontes ne sont pas symétriques.

## 5. Suivi rapide avec YOLO

```bash
python scripts/build_yolo_dataset.py --out work/yolo_ds --source work/chunks_ch1_18h,work/sam3_ch1_18h,0-29,30-33,h18 [--seg]
yolo detect train model=yolo11s.pt data=work/yolo_ds/data.yaml imgsz=1024 epochs=60 degrees=180
python scripts/yolo_track_chunks.py --chunks work/chunks_ch1_18h --weights <best.pt> --out work/yolo_ch1_18h --range 40-59
```

YOLO apprend sur les pseudo-étiquettes de SAM : seulement le début de chaque minute, avant que les masques se dégradent. Il tourne à environ 70 images/s. Avec `--seg`, on entraîne un modèle de segmentation, qui fournit aussi des masques.

## 6. Identification de bout en bout

```bash
python scripts/e2e_identify.py --chunks work/chunks_ch1_18h --tracks work/yolo_ch1_18h --range 40-59 --video data/CLEANED_5x/<vidéo>_5x.mp4 --ann data/<annotations>.parquet --weights <classifieur.pt> --out results/e2e [--mask]
```

Le classifieur est appelé sur chaque piste selon un calendrier : toutes les k secondes, ou sur événement. La couche d'affectation (`goat_id/assign.py`) combine ces indices avec le suivi :

- un HMM par chèvre, avec lissage avant-arrière ;
- à chaque pas, un appariement hongrois chèvres ↔ pistes ;
- une passe d'exclusion : quand 13 chèvres sont fixées, la dernière piste est la 14e.

## 7. Heures sans annotation

- `self_train.py` : étiquette les pistes d'une autre heure avec le classifieur et le HMM, garde les passages très sûrs (probabilité ≥ 0,95 pendant au moins 20 s) et réentraîne le classifieur.
- `consistency_report.py` : indicateurs sans vérité terrain (confiance du classifieur, part des pistes étiquetées, changements d'étiquette), pour comparer une heure non annotée à l'heure annotée.

## Tests et simulation

```bash
python -m pytest -q tests
python scripts/sim_experiment.py --out results/sim
```

Le simulateur (`goat_id/simulate.py`) sert à tester le code et le protocole ; ses chiffres ne disent rien des vraies chèvres.
