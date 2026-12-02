# SAM

Scripts SAM 3.1 utilisés pour l'identification (dans `algo_identification/scripts/`) :

- `prepare_chunks.py` : découpe la vidéo en segments d'une minute et masque les parcs voisins ;
- `sam3_track_chunks.py` : suivi SAM 3.1 avec l'invite « goat », segment par segment (réglages pour une carte de 24 Go) ;
- `sam3_eval_chunks.py` : comparaison avec les annotations et raccord des pistes entre segments.

Pour que l'identification lise directement vos propres sorties SAM 3, il suffit de les enregistrer au format décrit dans [docs/format_sorties_sam3.md](../../docs/format_sorties_sam3.md).
