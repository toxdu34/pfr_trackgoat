# Format des sorties de suivi (SAM 3 ou YOLO)

Ce format permet à `algo_identification` de lire directement les pistes, qu'elles viennent de SAM 3 ou de YOLO. Si vous faites tourner SAM 3 de votre côté, enregistrez vos sorties ainsi et l'identification pourra les utiliser sans conversion.

## Un fichier JSONL par segment

Un fichier `chunk_XXX.jsonl` par segment d'une minute (voir `pipeline.md`, étape 1). Une ligne JSON par ligne de fichier.

**Première ligne : en-tête**

```json
{"type": "header", "video_fps": 5.0, "chunk": 12, "first": 3600, "last": 3900, "prompt": "goat"}
```

- `chunk` : numéro du segment ;
- `first`, `last` : numéros d'image du début et de la fin du segment, dans la vidéo accélérée 5× ;
- les autres champs (invite, poids utilisés, etc.) sont libres.

**Lignes suivantes : une par image**

```json
{"frame": 0, "objects": [
  {"obj_id": 3, "score": 0.92, "box_xywh": [0.41, 0.22, 0.12, 0.09],
   "mask_area": 5210, "mask_rle": {"size": [1008, 944], "counts": [123, 45, ...]}}
]}
```

- `frame` : indice de l'image dans le segment (0 à 300) ;
- `obj_id` : identifiant de piste. Il est stable dans le segment ; d'un segment à l'autre, les pistes sont raccordées sur l'image commune ;
- `score` : confiance de l'objet (`out_probs` de SAM 3) ;
- `box_xywh` : boîte normalisée entre 0 et 1 par la taille de l'image du segment, avec x, y au coin supérieur gauche ;
- `mask_rle` (facultatif, mais nécessaire pour les découpes sans arrière-plan) : masque en RLE non compressé de type COCO, lu colonne par colonne, les comptes commençant par les zéros.

## Produire ce format depuis SAM 3

```python
from goat_id import save_sam3_jsonl
# outputs_per_frame = {indice_image: response["outputs"], ...}  (propagate_in_video de SAM 3)
save_sam3_jsonl("chunk_012.jsonl", outputs_per_frame, video_fps=5.0, with_masks=True,
                meta={"chunk": 12, "first": 3600, "last": 3900, "prompt": "goat"})
```

`save_sam3_jsonl` lit directement les clés de SAM 3 : `out_obj_ids`, `out_probs`, `out_boxes_xywh`, `out_binary_masks`.

## À savoir

- SAM 3 rend des masques sans chevauchement. Pour repérer deux chèvres collées, il faut regarder les boîtes, pas l'IoU des masques : c'est ce que fait `goat_id/events.py`.
- Sur une minute, SAM 3.1 n'a échangé aucune identité dans nos essais, mais ses masques se dégradent vers la fin de la minute. Mieux vaut donc relancer SAM 3 sur des segments courts (une minute) qu'en une seule fois sur une heure.
