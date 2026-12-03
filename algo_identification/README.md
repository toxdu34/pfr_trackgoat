# Identification des 14 chèvres

Ce dossier attribue à chaque piste de suivi, à chaque instant, l'une des 14 chèvres du parc (G01–G14) ou « incertain ». Les pistes viennent de SAM 3.1 ou d'un YOLO entraîné sur les pseudo-étiquettes de SAM 3.1.

- Étapes et commandes : [../docs/pipeline.md](../docs/pipeline.md)
- Format des pistes attendu (pour brancher votre SAM 3) : [../docs/format_sorties_sam3.md](../docs/format_sorties_sam3.md)
- Résultats du 2 décembre : [../docs/resultats_2026-12-02.md](../docs/resultats_2026-12-02.md)
- Réglages et leur justification : [../docs/journal_reglages.md](../docs/journal_reglages.md) (scripts des essais dans `scripts/reglages/`)
- Poids entraînés et téléchargement : [../docs/poids.md](../docs/poids.md)

## Contenu

| Dossier | Rôle |
|---|---|
| `goat_id/` | Bibliothèque : lecture des sorties SAM 3 (`sam3_io`), contacts entre chèvres (`events`), indices d'identité (`evidence`), affectation HMM + hongrois (`assign`), métriques, modèles préentraînés (`backbones`), simulateur |
| `scripts/` | Une étape par script : découpage en segments, suivi SAM 3.1 et YOLO, évaluation, propagation des étiquettes, apparence, bout en bout, auto-apprentissage, planches de correspondance |
| `tests/` | Tests unitaires de la bibliothèque |

## Principe de l'identification

1. **Pistes** : SAM 3.1 (précis, environ 5 images/s) ou YOLO + BoT-SORT (environ 70 images/s).
2. **Contacts** : quand deux boîtes se touchent puis se séparent, le suivi a pu échanger les deux chèvres.
3. **Indices** : un classifieur d'apparence à 14 classes (MiewID affiné, de préférence sur des découpes sans arrière-plan) ; plus tard, la lecture des marques de tonte.
4. **Affectation** : un HMM par chèvre (sur quelle piste se trouve-t-elle ?), lissage avant-arrière, puis à chaque pas un appariement hongrois chèvres ↔ pistes et une passe d'exclusion.

## Installation

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r algo_identification/requirements.txt
cd algo_identification && ../.venv/bin/python -m pytest -q tests
```

SAM 3.1 s'installe dans un environnement à part (voir `docs/pipeline.md`). Ses poids se demandent sur Hugging Face et ne sont pas versionnés.
