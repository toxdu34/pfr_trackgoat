# Résultats du 2 décembre 2026

Données : caméra ch1 (fisheye au plafond), 2 juin 2025, 18 h–19 h, 14 chèvres. Une image annotée par minute (60 images, chèvres G01–G14). Tous les tests séparent le temps : apprentissage sur les minutes 0–33, test sur les minutes 40–59, qui ne servent jamais à l'apprentissage.

![Vue de la caméra ch1 et masque du parc](images/vue_camera_ch1.jpg)

*Caméra ch1 : la zone claire est le parc traité ; les parcs voisins, en bord d'image, sont masqués.*

![Annotations G01–G14](images/annotations_G01-G14.jpg)

*Première image annotée : la numérotation G suit la position des chèvres (G01–G08 le long du cornadis).*

## 1. Suivi

### SAM 3.1 sur l'heure complète

Segments d'une minute, 5 images/s ; environ une minute de calcul par minute de vidéo sur une RTX 4090.

| Indicateur | Résultat |
|---|---|
| Chèvre-minutes restées sur la même piste pendant toute la minute | 79,2 % (sur 826) |
| Échanges d'identité | **0** |
| Chèvres annotées retrouvées (détection) | 89,3 % |
| Raccords corrects entre segments | 99,7 % |

SAM 3.1 ne confond jamais deux chèvres sur une minute, mais ses masques se dégradent au fil de la minute. En début de segment, il retrouve en moyenne 13,1 chèvres avec 2,5 fragments parasites ; en fin de segment, 11,9 chèvres avec 8,5 fragments.

![Sortie de SAM 3.1 et annotations](images/sam3_vs_annotations.jpg)

*Vert : annotations ; rouge : objets suivis par SAM 3.1 (identifiant et score).*

### YOLO11s + BoT-SORT

YOLO est entraîné sur les pseudo-étiquettes de SAM des minutes 0–33, en 3,5 minutes de calcul. Comparaison sur les minutes 40–58 (266 chèvre-minutes) :

| | SAM 3.1 | YOLO + BoT-SORT |
|---|---|---|
| Identité gardée sur la minute | 79,3 % | 78,6 % |
| Échanges d'identité | 0 % | 1,5 % |
| Pistes coupées | 0 % | 11,7 % |
| Détection | 89,3 % | 96,1 % |
| Objets en trop par image | 7,5 | 2,0 |
| Vitesse | environ 5 images/s | **68 images/s** |

YOLO garde l'identité aussi bien que SAM sur une minute et détecte mieux. Ses pistes se coupent plus souvent et il échange parfois deux chèvres, mais il est 13 fois plus rapide.

![Sortie de YOLO et annotations](images/yolo_vs_annotations.jpg)

## 2. Reconnaissance par l'apparence

Le test A reprend les 280 découpes annotées. Le test B utilise les 211 découpes prises au début de chaque segment, le long des pistes, avec les mêmes images en version avec et sans arrière-plan.

| Méthode | Test A, par image | Test A, appariement par image | Test B, par image | Test B, appariement par image |
|---|---|---|---|---|
| MiewID sans apprentissage (prototypes : 490 découpes annotées) | 63,2 % | 72,5 % | – | – |
| MiewID affiné sur ces 490 découpes | 60,7 % | 67,4 % | – | – |
| Affiné sur les découpes des pistes (11 849), avec arrière-plan | 65,0 % | 72,9 % | 70,1 % | 80,1 % |
| **Affiné sur les découpes des pistes, sans arrière-plan** | – | – | **78,2 %** | **86,3 %** |

- Supprimer l'arrière-plan grâce aux masques SAM est le gain le plus net : +8 points sur les mêmes images. Le modèle s'appuyait donc en partie sur le décor et l'emplacement habituel des chèvres.
- Les confusions restantes concernent surtout les Saanen blanches entre elles : G03 et G09 sont souvent prises pour G10.

![Découpes avec et sans arrière-plan](images/decoupes_masquees.jpg)

## 3. Identification de bout en bout et fréquence de ré-identification

> Chiffres du 2 décembre au matin, avec les pistes YOLO de détection et sans réglage. Les réglages faits depuis (pistes SAM, YOLO-seg, auto-apprentissage) et leurs résultats sont dans [journal_reglages.md](journal_reglages.md).

Sur les minutes 40–59, aucune étiquette humaine n'est utilisée. Le système combine les pistes YOLO, le classifieur avec arrière-plan et le HMM (lissage avant-arrière et appariement hongrois). Il est évalué sur les 280 chèvres annotées. Les instants où le classifieur est appelé sont décalés par rapport aux images d'évaluation.

| Appel du classifieur | Appels par chèvre et par minute | Chèvres bien identifiées | Étiquettes justes parmi celles données |
|---|---|---|---|
| Image par image, sans suivi | 300 | 65,4 % | 68,3 % |
| Toutes les secondes | 60 | 81,4 % | 96,6 % |
| **Toutes les 5 secondes** | **12** | **82,5 %** | **98,3 %** |
| Toutes les 10 secondes | 6 | 78,2 % | 98,6 % |
| Toutes les 30 secondes | 2 | 56,1 % | 95,7 % |
| Toutes les 60 secondes | 1 | 35,0 % | 96,1 % |

Avec le suivi et le classifieur actuels, il faut ré-identifier environ **toutes les 5 secondes**. À une fois toutes les 30 secondes, on tombe à 56 %. Quand le système donne une étiquette, elle est juste dans 96 à 99 % des cas : ses erreurs consistent surtout à répondre « incertain ».

## 4. Marques de tonte et correspondance avec le tableau

![Marques de tonte vues du dessus](images/marques_tonte.jpg)

*Vues du dessus, les tontes se lisent bien sur les Alpines brunes : carré (G07), triangle (G08), N (G13).*

Le parc contient très probablement le lot 2 (G07 = 24106, G08 = 24135, G13 = 24033). Les chèvres blanches sont G03, G05, G09, G10 et G11. La correspondance complète reste à confirmer : voir `protocole_annotation.md`.

## 5. Limites

- Tous les chiffres viennent d'une seule heure, filmée par une seule caméra. Il faut un jeu de test sur une autre heure (voir `protocole_annotation.md`).
- Le test ne porte que sur les images annotées, une par minute.
- Le simulateur (`goat_id/simulate.py`) a servi à mettre au point le code ; ses chiffres ne disent rien des vraies chèvres.

## 6. Pistes suivantes

- Apprentissage contrastif sur les co-occurrences : deux chèvres visibles sur la même image sont forcément différentes.
- Calibrer le classifieur avant de l'utiliser dans le HMM, et regrouper les indices par segment de piste.
- Tâches auxiliaires race / collier / tonte, une fois la correspondance confirmée.
- YOLO de segmentation entraîné sur les masques de SAM, pour avoir à la fois le suivi rapide et les découpes sans arrière-plan (en cours).
