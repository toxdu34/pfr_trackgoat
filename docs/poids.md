# Poids des modèles entraînés

Les poids sont trop lourds pour l'historique git (1,3 Go en tout). Ils sont joints à la pré-publication GitHub
[poids-2026-12-03](https://github.com/toxdu34/pfr_trackgoat/releases/tag/poids-2026-12-03), faite depuis la branche
`ma-branche-Qiyue` : ce n'est pas une version de `main`.

Le script suivant les télécharge dans `work/poids/` (dossier ignoré par git) et vérifie leur empreinte SHA-256 :

```bash
python algo_identification/scripts/telecharger_poids.py                                     # tous
python algo_identification/scripts/telecharger_poids.py yolo11s-seg_ch1.pt miewid_r1.pt     # chaîne en place seulement
python algo_identification/scripts/telecharger_poids.py --liste
```

## Fichiers

Test B : 211 découpes prises au début de chaque segment, le long des pistes, sur les minutes 40–59 de 18 h (voir
[resultats_2026-12-02.md](resultats_2026-12-02.md)). Les découpes sans arrière-plan sont utilisées, sauf pour
`miewid_box_18h.pt`.

| Fichier | Modèle | Entraîné sur | Test B, par image | Rôle |
|---|---|---|---|---|
| `yolo11s-seg_ch1.pt` | YOLO11s-seg (boîtes et masques) | Masques de SAM 3.1 : 18 h, minutes 0–29 (validation 30–33) ; 19 h et 20 h en entier. Ni annotation ni identité | – | Pistes « yoloseg » de la chaîne en place, avec BoT-SORT |
| `miewid_r1.pt` | MiewID affiné, 14 classes | 11 849 découpes des pistes SAM de 18 h (minutes 0–33, étiquettes propagées), plus 19 141 pseudo-étiquettes de 19 h–21 h (R4) | 93,8 % | Classifieur en place (r1) |
| `miewid_nobal_s1.pt` | Idem | Mêmes données que r1, graine 1 (R7) | 94,8 % | Avec r1, bal_s0 et bal_s1 : moyenne ens4 (R10) |
| `miewid_bal_s0.pt` | Idem | Mêmes données, classes rééquilibrées, graine 0 (R7) | 91,5 % | Idem |
| `miewid_bal_s1.pt` | Idem | Mêmes données, classes rééquilibrées, graine 1 (R7) | 94,3 % | Idem |
| `miewid_masked_18h.pt` | Idem | Les 11 849 découpes de 18 h seulement, avant l'auto-apprentissage | 78,2 % | Témoin « masked » |
| `miewid_box_18h.pt` | MiewID affiné, découpes avec arrière-plan | Les mêmes découpes, avec arrière-plan | 70,1 % | Comparaison de `resultats_2026-12-02.md` |
| `yolo11s_ch1_18h.pt` | YOLO11s (boîtes seulement) | Boîtes de SAM 3.1 : 18 h, minutes 0–29 (validation 30–33) | – | Première version, remplacée par YOLO-seg |

La vidéo de 19 h–21 h a servi sans ses annotations : pseudo-étiquettes de SAM pour YOLO-seg, auto-apprentissage pour
les classifieurs. L'évaluation sur ces heures mesure donc la chaîne sur des images qu'elle a vues, mais sans jamais
avoir vu les identités annotées (voir [journal_reglages.md](journal_reglages.md)).

La pré-publication contient aussi `SHA256SUMS` et `metadonnees_entrainement.tar.gz` : paramètres et courbes
d'entraînement de YOLO (`args.yaml`, `results.csv`), résultats de chaque classifieur (`results.json`) et liste des
pseudo-étiquettes de r1 (`pseudo_crops.csv`).

## Utilisation

- YOLO : `yolo_track_chunks.py --weights work/poids/yolo11s-seg_ch1.pt`.
- MiewID : ce sont des `state_dict` du réseau `Net` (`appearance_finetune.py`), à passer à `e2e_identify.py --weights`
  ou `probs_heure.py --model NOM=chemin`. La construction du réseau charge d'abord MiewID-msv3 depuis Hugging Face
  (`download_models.py miewid`). Les classifieurs attendent des découpes sans arrière-plan (`--mask`), sauf
  `miewid_box_18h.pt`.

Modèles de départ : YOLO11 d'Ultralytics (licence AGPL-3.0) et `conservationxlabs/miewid-msv3` sur Hugging Face. Les
poids affinés restent soumis à leurs conditions.
