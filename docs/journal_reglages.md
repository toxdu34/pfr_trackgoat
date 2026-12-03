# Journal des réglages de l'identification

Ce journal explique d'où vient chaque réglage de la chaîne d'identification : la question posée, les essais faits, la règle de choix, les résultats sur le test et sur la validation, et la décision. Il permet de vérifier qu'aucun réglage n'a été choisi pour flatter un chiffre, et de refaire les essais.

- Réglages en vigueur : `TRACKER_PRESETS` dans `algo_identification/scripts/e2e_identify.py`, un jeu par traqueur, choisi automatiquement d'après les fichiers de pistes.
- Scripts des essais : `algo_identification/scripts/reglages/`. Ils tournent sur la machine de calcul, à partir des probabilités du classifieur déjà calculées, et n'utilisent que le CPU.
- Tableaux bruts de chaque grille : `docs/reglages/*.csv`.

Toute modification d'une valeur de `TRACKER_PRESETS` ajoute une entrée ici, même quand l'essai ne donne rien.

## Protocole commun

**Données.** Caméra ch1, 2 juin 2025, 18 h–19 h, une image annotée par minute (chèvres G01–G14).

| Partie | Minutes | Chèvres annotées | Usage |
|---|---|---|---|
| Apprentissage | 0–33, plus la vidéo non annotée de 19 h–21 h pour l'auto-apprentissage | – | entraîner le classifieur et YOLO |
| Validation | 34–39 | 98 | vérifier un réglage déjà choisi ; ne sert jamais à choisir |
| Test | 40–59 | 280 | mesurer, et choisir les réglages |

**Mesures.**
- Exactitude : part des chèvres annotées qui reçoivent la bonne étiquette. Une chèvre « incertaine » ou non détectée compte comme une erreur.
- Précision : part des étiquettes justes parmi celles données.
- Plafond : part des chèvres annotées recouvertes par une piste (IoU ≥ 0,3). Aucun réglage de l'identification ne peut le dépasser.

Sauf mention contraire, les chiffres sont obtenus hors ligne (lissage avant-arrière du HMM), et les appels au classifieur sont décalés par rapport aux images évaluées.

**Ordre de grandeur du bruit.** Une chèvre vaut 0,36 point sur le test et 1,02 point sur la validation. Un écart d'une ou deux chèvres ne suffit pas à départager deux réglages.

**Règle de choix.** Avant de lancer une grille, on écrit dans le script la règle qui désignera le réglage retenu, en général la meilleure moyenne des exactitudes à 5, 10 et 30 s sur le test. La validation n'est lue qu'ensuite, pour le réglage retenu et pour le réglage en place. On ne change une valeur que si le gain dépasse le bruit et se retrouve sur la validation.

**Limites communes.**
- Tout est mesuré sur la même heure et la même caméra. La tenue sur une autre heure reste à vérifier, avec les annotations de 19 h–21 h demandées dans `protocole_annotation.md`.
- Le test a servi à choisir plusieurs fois (R2, R3, R5, R6) : ses chiffres sont un peu optimistes. La validation est petite et a été lue à chaque entrée.
- Les réglages R5 et R6 ont été choisis avec un seul classifieur auto-entraîné. Avec l'enveloppe actuelle, quatre entraînements sur les mêmes données donnent de 83,0 à 90,9 % de moyenne sur le test (R7).
- La validation compte aussi l'image de la minute 40, dernière image du segment 39 : 7 images et 98 chèvres, dont 14 appartiennent aussi au test. Toutes les entrées gardent cette définition, pour rester comparables.
- L'enveloppe du parc (R2) est calculée à partir des boîtes annotées de toute l'heure, test compris. Elle ne décrit que la géométrie fixe du parc, pas les identités ; sur un nouveau site, on la tracerait une fois à la main.

## Réglages en vigueur

| Paramètre | Rôle | SAM 3.1 | YOLO (détection) | YOLO-seg | Origine |
|---|---|---|---|---|---|
| `hull_slack` | tolérance autour de l'enveloppe du parc, en pixels | 20 | 20 | 20 | R2, a priori ; enveloppe remise en cause en R8 |
| `min_len` | durée minimale d'une piste, en pas (5 pas = 1 s) | 0 | 0 | 0 | R2 |
| `contact_merge` | séparation la plus longue qui ne met pas fin à un contact, en pas | 10 | 5 | 5 | R2, R3, R5 |
| `contact_min_steps` | durée minimale d'un contact, en pas | 5 | 5 | 5 | R2, R3, R5 |
| `p_swap` | probabilité d'échange à la fin d'un contact | 0,02 | 0,2 | 0,2 | R2, R3, R5 |
| `tau` | atténuation des indices du classifieur (1 = non atténués) | 0,3 | 0,3 | **1,0** | a priori ; R6 |
| `accept` | probabilité minimale pour donner une étiquette | 0,5 | 0,5 | **0,3** | a priori ; R6 |

Auto-apprentissage (`self_train.py`) : segments d'au moins 20 s avec une confiance moyenne ≥ 0,95, une découpe toutes les 4 s (R4, a priori).

## R1 — Raccord des identifiants SAM entre segments (2 décembre)

Ce n'est pas un réglage mais une correction, notée ici parce que toutes les entrées suivantes en dépendent. Chaque segment d'une minute est une session SAM indépendante, et ses identifiants de piste repartent de zéro. Sans raccord, les résultats de bout en bout étaient presque nuls. Les pistes sont désormais raccordées sur l'image commune à deux segments, par recouvrement des masques (appariement hongrois, IoU ≥ 0,5, seuil fixé a priori). Commit `ac2bd45`.

## R2 — SAM : filtre du parc, regroupement des contacts, p_swap (2 décembre)

**Constat.** Avec les pistes SAM raccordées et le classifieur sans arrière-plan, on n'obtient que 37,9 % avec un appel toutes les 5 s, et 1,1 % toutes les 30 s.

**Diagnostic** (`diag_tracks.py`).
- SAM suit 21,8 objets par pas pour 14 chèvres : la découpe déborde du parc, et SAM suit aussi les chèvres des parcs voisins.
- Les boîtes de deux chèvres couchées côte à côte se touchent et se séparent sans arrêt : 1 408 « contacts » par minute, contre 139 pour YOLO.
- Le HMM accorde 20 % de risque d'échange à chaque fin de contact, si bien que les identités se diluent.

**Essais** (`sweep_hmm.py`, minutes de test). Le choix a été fait sur le test, avant toute lecture de la validation.

| Réglage | Objets par pas | Contacts par min | 5 s | 10 s | 30 s |
|---|---|---|---|---|---|
| aucun filtre, p_swap 0,2 | 21,8 | 1 408 | 37,9 % | 15,0 % | 1,1 % |
| filtre du parc | 19,0 | 1 306 | 39,6 % | 16,8 % | 1,8 % |
| + séparations ≤ 1 s ignorées | 19,0 | 695 | 58,9 % | 32,1 % | 3,2 % |
| + contacts < 1 s ignorés | 19,0 | 264 | 81,4 % | 66,8 % | 27,9 % |
| filtre + p_swap 0,02, sans regroupement | 19,0 | 1 306 | 89,3 % | 84,3 % | 53,6 % |
| filtre + séparations ≤ 2 s + contacts < 1 s, p_swap 0,05 | 19,0 | 235 | 90,4 % | 89,3 % | 81,1 % |
| **filtre + séparations ≤ 2 s + contacts < 1 s, p_swap 0,02 (retenu)** | 19,0 | 235 | **91,1 %** | **90,0 %** | **90,4 %** |

Retirer en plus les pistes de moins de 10 s (`min_len` = 50) ne change rien : 87,5 / 81,4 / 35,0 % contre 87,5 / 81,4 / 34,6 % sans ce filtre, avec séparations ≤ 1 s et p_swap 0,05. `min_len` reste donc à 0.

**Pourquoi p_swap = 0,02.** Sur 826 chèvres-minutes, SAM n'a fait aucun échange d'identité (`resultats_2026-12-02.md`). Une probabilité d'échange de 0,2 par contact contredit cette observation ; 0,02 reste prudent sans être nul.

**Validation** (minutes 34–39, lue après le choix) : 89,8 % à 5 s, 90,8 % à 10 s, 78,6 % à 30 s, 35,7 % à 60 s, avec une précision de 100 %. Avec les anciens réglages, on avait 30,6 % à 5 s et 0 % à 30 s.

**Sensibilité** (`grid_hmm.py`, 27 réglages, calculée sur le test et sur la validation après le choix).
- À 5 s, tous les réglages se valent : 89,6–92,1 % sur le test, 88,8–90,8 % sur la validation.
- À 30 s, tout dépend de p_swap : 67,1–93,6 % sur le test, 46,9–86,7 % sur la validation. p_swap = 0,01 fait mieux que 0,02 sur les deux, par exemple 83,7–86,7 % contre 74,5–83,7 % sur la validation.

**Décision.** On garde 0,02. Passer à 0,01 maintenant reviendrait à choisir sur la validation, puisque cette grille a été lue après elle. À reprendre quand on disposera d'un test sur une autre heure.

## R3 — YOLO (détection) : contacts (2 décembre)

Mêmes essais sur les pistes YOLO + BoT-SORT, avec le classifieur avec arrière-plan, sur les minutes de test :

| Réglage | Contacts par min | 5 s | 10 s | 30 s |
|---|---|---|---|---|
| aucun | 139 | 82,5 % | 78,2 % | 56,1 % |
| filtre du parc | 139 | 82,5 % | 78,2 % | 56,1 % |
| + séparations ≤ 1 s ignorées | 123 | 83,2 % | 80,0 % | 64,3 % |
| **+ contacts < 1 s ignorés (retenu)** | 56 | 82,9 % | 80,0 % | 67,1 % |

p_swap reste à 0,2 : contrairement à SAM, YOLO échange parfois deux chèvres (1,5 % des chèvres-minutes). Ce traqueur n'a pas été validé, car YOLO-seg l'a remplacé ensuite ; il garde tau 0,3 et accept 0,5.

## R4 — Auto-apprentissage : seuils des pseudo-étiquettes (nuit du 2 au 3 décembre)

Seuils fixés a priori, sans réglage :
- on ne garde que les segments de piste d'au moins 20 s dont la confiance moyenne du HMM dépasse 0,95 ;
- on prélève une découpe toutes les 4 s.

Les études sur les pseudo-étiquettes recommandent des seuils très élevés, pour limiter les erreurs recopiées dans l'apprentissage.

Résultat : 19 141 découpes sur 19 h–21 h, et 93,8 % au lieu de 78,2 % en image seule sur le test B.

Un second tour n'a pas été lancé. Hors ligne, on atteint déjà le plafond de détection à 5–30 s ; un second tour risquerait de renforcer ses propres erreurs sans qu'on puisse le mesurer.

## R5 — YOLO-seg : raccord des pistes coupées et contacts (3 décembre)

**Hypothèse.** Les pistes YOLO-seg se coupent (11,7 % des chèvres-minutes). Ce serait la raison pour laquelle elles perdent l'identité quand les appels sont espacés : 83,9 % à 30 s contre 91,8 % à 5 s.

**Essais** (`yoloseg_tune.py`, 64 réglages sur le test).
- Raccord d'une piste qui se termine à une piste qui commence au plus 0, 2, 5 ou 10 s plus tard, à moins d'une taille de boîte.
- p_swap {0,02 ; 0,05 ; 0,1 ; 0,2}, regroupement des contacts {5, 10}, durée minimale {3, 5}.
- Règle : meilleure moyenne à 5, 10 et 30 s.

**Résultat : aucun effet.** Le raccord relie 47 à 102 paires de pistes (selon la fenêtre, 220 pistes deviennent 173 à 118). Pourtant, les 64 réglages donnent tous 88,4–88,8 % de moyenne, et 83,2–83,9 % à 30 s. La règle retient le préréglage existant, si bien que la validation ne change pas : 96,9 % à 5 s, 94,9 % à 10 s, 83,7 % à 30 s. On n'ajoute pas le raccord : il compliquerait la chaîne sans rien apporter.

**Analyse des erreurs** (test, préréglage, appel toutes les 5 s, 280 chèvres) : 257 justes, 3 non détectées, 1 fausse, 19 « incertaines ».
- 18 des « incertaines » sont sur des pistes longues (médiane 325 s, 65 appels du classifieur) : ce ne sont pas des pistes coupées. La dernière est une piste de 3 s qui n'a reçu aucun appel.
- Dix « incertaines » et la seule erreur concernent G02, la chèvre la moins représentée dans l'auto-apprentissage.
- À 30 s, on compte 41 « incertaines ». Par exemple, une piste de G04 longue de 8 min reste « incertaine » sur 8 images annotées, alors que le classifieur reconnaît G04 sur chacune.

La décision est donc trop prudente, d'où R6.

## R6 — Atténuation des indices (tau) et seuil d'étiquetage (accept) (3 décembre)

**Pourquoi ces deux réglages.** tau = 0,3 et accept = 0,5 avaient été fixés a priori lors de l'écriture de la bibliothèque, et jamais réglés sur des données.
- tau < 1 atténue les indices du classifieur, parce que des images consécutives d'une même chèvre ne sont pas des observations indépendantes.
- accept est la probabilité a posteriori en dessous de laquelle le système répond « incertain ».

**Essais** (`tau_accept.py`).
- tau {0,2 ; 0,3 ; 0,5 ; 0,7 ; 1,0} × accept {0,3 ; 0,4 ; 0,5 ; 0,6}, pour SAM et pour YOLO-seg, avec le classifieur auto-entraîné ; les contacts et p_swap sont ceux du préréglage.
- Règle écrite avant : sur le test, meilleure moyenne à 5, 10 et 30 s parmi les réglages dont la précision reste ≥ 98 % à chacun de ces calendriers ; en cas d'égalité, le plus petit tau.

**YOLO-seg.** La règle retient tau = 1,0 et accept = 0,3.

| | 5 s | 10 s | 30 s | 60 s | Précision |
|---|---|---|---|---|---|
| Test, avant (0,3 / 0,5) | 91,8 % | 90,7 % | 83,9 % | 81,4 % | 99,2–100 % |
| Test, après (1,0 / 0,3) | 91,8 % | 91,4 % | **89,6 %** | **88,6 %** | 98,8–100 % |
| Validation, avant | 96,9 % | 94,9 % | 83,7 % | 64,3 % | 100 % |
| Validation, après | 96,9 % | **96,9 %** | **91,8 %** | **90,8 %** | 100 % |

Plafond : 98,9 % sur le test, 96,9 % sur la validation.

- Le gain est net et se retrouve sur la validation. À 30 s, on gagne 16 chèvres sur le test (235 → 251) et 8 sur la validation (82 → 90) ; à 60 s, 26 sur la validation (63 → 89).
- Ce n'est pas un point isolé de la grille : les quatre réglages à tau = 1,0 sont les quatre meilleurs du test (90,2–90,9 % de moyenne).
- tau = 1,0 est au bord de la grille, mais c'est aussi une borne naturelle : à 1, on prend les indices du classifieur tels quels ; au-delà, on compterait chaque image plus d'une fois.
- accept = 0,3 est la plus petite valeur essayée ; on n'a pas testé en dessous. Avec 14 chèvres, 0,3 reste quatre fois au-dessus du hasard (1/14).
- Hypothèse sur l'écart avec SAM : chez YOLO-seg, chaque contact (46 par minute) fait perdre 20 % d'identité, et des indices plus forts compensent cette fuite. Chez SAM, p_swap n'est que de 0,02.
- Observé après coup, sans avoir servi au choix : le mode en ligne (passe avant seule) s'améliore aussi. Avec un appel par seconde, on passe de 88,6 à 92,9 % sur le test et de 80,6 à 96,9 % sur la validation ; toutes les 30 s, de 69,6 à 79,6 % et de 61,2 à 74,5 %. La précision reste entre 98,6 et 100 %.

**SAM.** La règle désigne tau = 0,2 et accept = 0,3, à égalité sur le test avec tau 0,3 et accept 0,3. Le gain sur le préréglage est de 0,36 point de moyenne, soit à peu près une chèvre, et la validation ne bouge pas : 90,8 / 89,8 / 88,8 % dans les deux cas, et 73,5 → 74,5 % à 60 s. Le gain reste dans le bruit : **SAM garde tau 0,3 et accept 0,5**.

**Mise en œuvre.** Nouveau préréglage `yoloseg` dans `TRACKER_PRESETS`, choisi automatiquement quand des pistes continues contiennent des masques. YOLO détection garde ses valeurs.

Vérifications :
- `e2e_identify.py`, relancé sur les probabilités en cache, redonne exactement les chiffres ci-dessus (`results/e2e_yoloseg_selftrain_*_r6`, sur la machine de calcul : `results/` n'est pas versionné) ; les résultats SAM sont inchangés ;
- les scripts de `scripts/reglages/` régénèrent à l'identique `yoloseg_grid_test.csv` et `tau_accept_test.csv`.

## R7 — G02 : rééquilibrage des classes, et variabilité d'une graine à l'autre (3 décembre)

**Question.** G02 est la chèvre la moins représentée dans l'auto-apprentissage (1 402 découpes, contre 1 817 à 2 683 pour les autres) et celle qui cumule le plus d'erreurs (R5). Un échantillonnage équilibré pendant l'entraînement, où chaque chèvre est tirée aussi souvent que les autres, l'aiderait-il ?

**Essais** (`equilibrage_g02.sh`, puis `equilibrage_graines.py`).
- Mêmes pseudo-étiquettes et mêmes hyperparamètres que selftrain_r1 (R4) ; seuls changent l'échantillonnage et la graine.
- Plan 2 × 2 : sans équilibrage, graine 0 (selftrain_r1, déjà entraîné) et graine 1 ; équilibré, graines 0 et 1. Deux graines par condition, pour savoir si un écart dépasse ce que donne un simple changement de graine.
- Évaluation de bout en bout sur les pistes YOLO-seg, préréglage `yoloseg` inchangé.
- Règle écrite avant l'entraînement : on adopte l'équilibrage si, sur le test, la moyenne des deux graines équilibrées dépasse celle des deux graines non équilibrées de plus d'une chèvre et de plus de l'écart entre deux graines d'une même condition, et si elle n'est pas inférieure sur la validation.

| Classifieur | Image seule, test B | G02, image seule | Test, moyenne 5/10/30 s | Validation | G02 sur le test (10 s) |
|---|---|---|---|---|---|
| Sans équilibrage, graine 0 (selftrain_r1, en place) | 93,8 % | non mesuré | 90,9 % | 95,2 % | 10/20 |
| Sans équilibrage, graine 1 | 94,8 % | 12/14 | 83,8 % | 95,2 % | 13/20 |
| Équilibré, graine 0 | 91,5 % | 11/14 | 83,0 % | 95,6 % | 13/20 |
| Équilibré, graine 1 | 94,3 % | 11/14 | 87,8 % | 95,6 % | 13/20 |

**Décision : non adopté, on garde selftrain_r1.** Sur le test, la moyenne des graines équilibrées est de 85,4 %, contre 87,4 % sans équilibrage (−2,0 points), alors que deux graines d'une même condition s'écartent déjà de 7,1 points. En image seule, l'équilibrage n'aide pas G02 non plus : 11 images sur 14 pour les deux graines équilibrées, 12 pour la graine 1 non équilibrée.

**Ce que l'essai révèle : avec l'enveloppe actuelle, le score de bout en bout dépend beaucoup de la graine.** À données et réglages identiques, la graine 1 sans équilibrage fait mieux que selftrain_r1 en image seule (94,8 contre 93,8 %), mais perd 7 points de bout en bout (83,8 contre 90,9 %). La précision reste d'au moins 98,7 % pour les quatre modèles : les points perdus sont des chèvres laissées « incertaines », pas des erreurs. Pour chacune, `equilibrage_graines.py` regarde si, au même instant, son identité est portée par une piste rattachée à aucune chèvre annotée.

| Test, appel toutes les 10 s | Incertaines | dont identité portée par une piste non annotée | Chèvres les plus touchées |
|---|---|---|---|
| selftrain_r1 | 19 | 12 | G02 (10) |
| Sans équilibrage, graine 1 | 40 | 36 | G11 (15), G04 (11), G02 (7) |
| Équilibré, graine 0 | 43 | 34 | G11 (15), G04 (11), G02 (7) |
| Équilibré, graine 1 | 29 | 23 | G11 (15), G02 (7) |

C'est le mécanisme de R8 : une piste qui n'est pas une chèvre du parc prend l'identité d'une chèvre du parc, et celle-ci reste « incertaine ». La victime change avec la graine : G02 pour selftrain_r1, G11 et G04 pour les autres.

Pour le vérifier, on a refait le calcul avec le contour tracé à la main de R8. Ce calcul a été fait après coup, pour comprendre ; il ne choisit rien.

| Moyenne 5/10/30 s | Test, enveloppe actuelle | Test, contour | Validation, enveloppe actuelle | Validation, contour |
|---|---|---|---|---|
| selftrain_r1 | 90,9 % | 93,9 % | 95,2 % | 94,9 % |
| Sans équilibrage, graine 1 | 83,8 % | 94,4 % | 95,2 % | 94,5 % |
| Équilibré, graine 0 | 83,0 % | 92,5 % | 95,6 % | 94,9 % |
| Équilibré, graine 1 | 87,8 % | 93,6 % | 95,6 % | 94,9 % |

- Sur le test, avec le contour, les identités prises par une piste non annotée tombent de 12–36 à 1–4 (appel toutes les 10 s) : les pistes en cause sont presque toutes hors du contour. L'écart entre les quatre classifieurs passe de 7,9 points (83,0–90,9 %) à 1,9 point (92,5–94,4 %).
- Sur la validation, aucune chèvre voisine ne prend d'identité, et les quatre classifieurs restent entre 95,2 et 95,6 %. Le contour y coûte 0,3 à 0,7 point pour chacun : à 30 s, une chèvre reçoit une mauvaise étiquette.
- Pour R8, la décision reste différée et la règle ne change pas. Ces chiffres montrent seulement que le gain du contour sur le test ne tient pas à un classifieur particulier.

**Conséquence pour les chiffres annoncés.** Avec l'enveloppe actuelle, les 90,9 % de moyenne sur le test (R6) sont ceux du meilleur des quatre classifieurs ; une autre graine aurait donné 83 à 88 %. selftrain_r1 n'a pas été choisi pour ce score, puisqu'il existait avant l'essai, mais ce chiffre ne doit pas être présenté comme stable. Les réglages de R5 et R6 ont été choisis avec ce seul classifieur.

Fichiers : `scripts/reglages/equilibrage_g02.sh` (entraînements et évaluations), `scripts/reglages/equilibrage_graines.py` (règle et diagnostic), `docs/reglages/equilibrage_entrainement.csv` (image seule, par chèvre), `docs/reglages/equilibrage_graines.csv` (bout en bout). Options `--reuse-pseudo`, `--balance` et `--seed` de `self_train.py`. Les quatre modèles sont dans `work/selftrain_*` sur la machine de calcul.

## R8 — Contour du parc : des chèvres du parc voisin passent le filtre (3 décembre)

**Constat.** En préparant la pré-annotation de 19 h–21 h, on a regardé les boîtes de YOLO-seg sur les minutes 40 et 50 de 18 h. Les 14 chèvres sont couvertes, mais il reste 4 à 6 boîtes en trop par image. Plusieurs reviennent aux mêmes endroits : ce sont des chèvres du parc voisin, couchées derrière la clôture du haut. À 18 h 50, l'une d'elles porte l'étiquette G02, et la vraie G02 reste « incertaine ».

**Cause.** Le filtre garde les objets dont le centre est dans l'enveloppe convexe des coins des boîtes annotées de toute l'heure (en jaune ci-dessous). En haut, la clôture est courbe sur l'image fisheye et les coins des boîtes la dépassent : l'enveloppe inclut une bande du parc voisin.

![Contour du parc](images/contour_parc_ch1.jpg)

*Jaune : enveloppe actuelle. Magenta : contour tracé à la main. Points rouges : centres annotés des minutes 0–33.*

**Premier essai** (`pen_filter.py`) : enveloppe convexe des centres annotés des minutes 0–33 seulement, tolérance 0, 20 ou 40 px. Règle écrite avant : sur le test, meilleure variante qui ne perd aucune chèvre annotée ; on l'adopte si elle gagne plus d'une chèvre sur le test sans faire moins bien sur la validation.
- La règle retient ±20 px : sur le test, YOLO-seg passe de 90,9 à 95,0 % de moyenne, et G02 de 10/20 à 20/20 avec un appel toutes les 5 s.
- Sur la validation, cette variante perd une chèvre annotée (une chèvre passe à un endroit où aucune n'était allée pendant les minutes 0–33) et descend de 95,2 à 92,9 %. **Non adoptée.**
- ±40 px fait mieux sur les deux (94,4 % et 95,9 %), mais on ne l'a remarqué qu'après avoir lu la validation : la choisir reviendrait à régler sur la validation.

**Second essai** (`pen_polygon.py`) : contour tracé à la main sur l'image 0 de 18 h, avant toute évaluation (`docs/reglages/parc_ch1.json`). Il suit le pied de la clôture en haut, à droite et en bas, le cornadis à gauche, et s'élargit en haut à gauche pour contenir tous les centres annotés des minutes 0–33. La tolérance reste celle du préréglage (20 px). Règle écrite avant : aucune chèvre perdue ni sur le test ni sur la validation, plus d'une chèvre gagnée sur le test, validation non inférieure.

| YOLO-seg, moyenne 5/10/30 s | Test | Validation | G02 sur le test (appel toutes les 10 s) |
|---|---|---|---|
| Enveloppe actuelle | 90,9 % | 95,2 % | 10/20 |
| Contour tracé à la main | **93,9 %** | 94,9 % | **19/20** |

- Aucune chèvre annotée n'est perdue, ni sur le test (277) ni sur la validation (95). Les objets par pas passent de 18,6 à 15,4 sur le test.
- La validation perd une chèvre à 30 s (91,8 → 90,8 %) et une à 60 s. C'est dans le bruit, mais la règle demandait « non inférieure » : **non adopté pour l'instant**.
- La validation ne contient pas le problème : G02 y est reconnue 5 fois sur 7 avec les deux filtres. Le test, lui, le contient, et le contour le corrige.
- SAM : aucun gain sur le test (93,5 % dans les deux cas), validation +0,3 point. Non adopté.

**Décision différée, règle fixée dès maintenant.** Quand les images annotées de 19 h–21 h seront disponibles, on comparera une seule fois les deux filtres sur YOLO-seg (classifieur et préréglage en place à ce moment-là). On adoptera le contour tracé à la main s'il ne perd aucune chèvre annotée et s'il fait au moins aussi bien que l'enveloppe actuelle en moyenne à 5, 10 et 30 s.

R7 a refait cette comparaison avec quatre classifieurs : le contour gagne de 3,0 à 10,6 points sur le test et en perd 0,3 à 0,7 sur la validation, chaque fois. Cela ne change ni la décision ni la règle.

## R9 — Temps réel : retard d'affichage (3 décembre)

**Question.** En temps réel, le HMM n'a que la passe avant. Si l'affichage accepte quelques secondes de retard, l'identité montrée à l'instant t peut tenir compte des indices jusqu'à t + L : c'est le lissage à retard fixe. Quel retard faut-il pour retrouver le calcul hors ligne ?

**Essai** (`scripts/reglages/retard_fixe.py`, fonction `posteriors_lag` de `goat_id/assign.py`). Pistes YOLO-seg, préréglage en place, classifieur r1 appelé toutes les secondes, c'est-à-dire le calendrier du temps réel. Retards de 0 à 60 s. Le script vérifie deux cas limites : un retard nul redonne la passe avant, et un retard plus long que la vidéo redonne l'avant-arrière (écarts inférieurs à 10⁻¹⁵).

**Règle écrite avant.** On retient le plus petit retard qui, sur le test avec le filtre en place, perd au plus une chèvre par rapport à l'avant-arrière avec le même calendrier. La validation n'est lue qu'ensuite.

| Retard | Test, enveloppe actuelle | Test, contour (R8) | Validation, les deux filtres |
|---|---|---|---|
| 0 s (passe avant) | 92,9 % (260) | 93,6 % (262) | 96,9 % |
| 2 s | 93,2 % | 94,3 % | 96,9 % |
| 10 s | 93,2 % | 94,6 % | 95,9 % |
| 30 s | 93,9 % | 95,0 % | 96,9 % |
| 60 s | 93,9 % | 95,4 % | 96,9 % |
| Hors ligne (avant-arrière) | 93,2 % (261) | 96,1 % (269) | 96,9 % |

- Avec le filtre en place, la passe avant ne perd qu'une chèvre sur le hors ligne : la règle retient **0 s**, et la validation est identique (96,9 %). Un appel au classifieur chaque seconde compte plus que le lissage : la passe avant seule à 1 s (92,9 %) fait mieux que l'avant-arrière avec un appel toutes les 10 s (91,4 %).
- Avec le contour, le retard compte davantage : 262 chèvres sans retard, 267 à 60 s, 269 hors ligne. Si R8 adopte le contour, il faudra refaire ce calcul avec lui ; aucun retard jusqu'à 60 s n'y perd alors moins de deux chèvres.
- Avec le calendrier à 1 s, le classifieur voit l'image évaluée elle-même, sans le décalage des autres calendriers. C'est bien ce qui se passe en temps réel, mais ce calendrier est avantagé par rapport aux chiffres hors ligne à 5–60 s.

**Décision.** La démonstration en temps réel (`scripts/demo_incrustation.py`) affiche les identités sans retard, avec un appel au classifieur par seconde. Les chiffres hors ligne ne changent pas.

Fichiers : `docs/reglages/retard_fixe.csv`.

## R10 — Moyenne des quatre classifieurs : règle fixée avant 19 h–21 h (3 décembre)

**Constat.** R7 a montré que le score varie fortement d'un entraînement à l'autre. Faire la moyenne des probabilités des quatre classifieurs auto-entraînés (« ens4 ») ne demande aucun entraînement de plus, et devrait rendre le résultat moins dépendant de la graine.

**Règle**, écrite dans `scripts/evaluation_heures.py` avant de recevoir les annotations de 19 h–21 h. Avec le filtre retenu par R8, on remplace r1 par ens4 si, sur 19 h–21 h, ens4 dépasse r1 de plus d'une chèvre annotée en moyenne à 5, 10 et 30 s, et s'il n'est pas inférieur à r1 sur la validation de 18 h.

**Chiffres de 18 h, pour information seulement** (moyenne à 5, 10 et 30 s, YOLO-seg). Ils ne décident rien : le test de 18 h a déjà servi à régler la chaîne.

| Classifieur | Test, enveloppe actuelle | Test, contour | Validation, enveloppe actuelle | Validation, contour |
|---|---|---|---|---|
| r1 (en place) | 90,95 % | 93,93 % | 95,24 % | 94,90 % |
| ens4 (moyenne des quatre) | 85,83 % | 94,76 % | 95,58 % | 95,24 % |
| masked (18 h seulement, avant l'auto-apprentissage) | 89,88 % | 92,02 % | – | – |

- Avec l'enveloppe actuelle, ens4 se place entre les graines (83,0–90,9 %) : la moyenne n'empêche pas une chèvre voisine de prendre une identité. Avec le contour, il fait mieux que chacune des quatre graines.
- Le classifieur d'avant l'auto-apprentissage n'est qu'un point en dessous de r1 de bout en bout, alors qu'il reconnaît bien moins de chèvres sur une image seule (74,3 % contre 90,0 % aux images annotées). Le HMM compense une bonne partie de l'écart.

## Préparation de l'évaluation sur 19 h–21 h (3 décembre)

- **Probabilités calculées d'avance** (`scripts/probs_heure.py`, machine de calcul) sur les heures entières de 19 h et 20 h. Pistes YOLO-seg : les cinq classifieurs r1, masked, nobal_s1, bal_s0 et bal_s1, en un seul décodage de la vidéo. Pistes SAM : r1. Sur la validation de 18 h, le script redonne exactement le cache d'`e2e_identify.py` (écart maximal 0).
- **Témoin.** r1 a vu la vidéo de 19 h–21 h, sans étiquettes, pendant l'auto-apprentissage : son score sur ces heures risque d'être optimiste. Le classifieur masked ne l'a jamais vue. L'écart entre les deux montrera ce que l'auto-apprentissage apporte réellement sur une autre heure.
- **Script d'évaluation** (`scripts/evaluation_heures.py`). Il lit les fichiers des annotateurs (G01–G14, `X`, `?`, lignes ajoutées), applique R8 et R10 une seule fois et rapporte le reste sans rien décider : témoin, graines seules, SAM, temps réel, détail par chèvre. Avant usage, il a été vérifié sur 18 h : il redonne exactement les 48 valeurs de `docs/reglages/equilibrage_graines.csv`.
- Il tourne sur un ordinateur sans carte graphique, à partir d'un paquet rapatrié de la machine de calcul (hors dépôt, environ 850 Mo). Le paquet contient les pistes sans les pixels des masques, les probabilités et l'annotation de 18 h. Pour SAM, on garde les masques de la première et de la dernière image de chaque segment, qui servent au raccord (R1).

## Questions ouvertes

1. **Autre heure.** Aucun réglage n'a été vérifié en dehors de 18 h–19 h. C'est la priorité dès que les annotations de 19 h–21 h existeront ; elles trancheront R8 et R10, avec les règles déjà écrites.
2. **p_swap 0,01 pour SAM** (R2) : meilleur à 30 s sur le test et sur la validation, à confirmer sur une autre heure.
3. **accept < 0,3** n'a pas été testé pour YOLO-seg.
4. **G02** : une bonne partie de ses erreurs vient des chèvres voisines qui prennent son identité (R8). Le rééquilibrage des classes n'aide pas (R7).
5. **Variabilité entre graines** (R7) : avec l'enveloppe actuelle, le score du test varie de 8 points selon la graine d'entraînement ; avec le contour tracé à la main, de 2 points. Un chiffre de bout en bout obtenu avec un seul entraînement est donc à prendre avec cette marge.
6. **Temps réel** : le lissage à retard fixe est écrit et mesuré (R9). Avec le filtre en place, il n'apporte rien ; à revoir avec le contour si R8 l'adopte.

## Ajouter une entrée

Copier ce modèle à la suite :

```
## Rn — <réglage> (<date>)
Question ou constat :
Données : test 40–59 pour choisir, validation 34–39 pour vérifier (sinon, préciser)
Essais : script, grille
Règle de choix (écrite avant de lancer) :
Résultats sur le test :
Validation (réglage retenu et réglage en place) :
Décision et raison :
Fichiers : script, CSV, commit
```
