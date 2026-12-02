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
- L'enveloppe du parc (R2) est calculée à partir des boîtes annotées de toute l'heure, test compris. Elle ne décrit que la géométrie fixe du parc, pas les identités ; sur un nouveau site, on la tracerait une fois à la main.

## Réglages en vigueur

| Paramètre | Rôle | SAM 3.1 | YOLO (détection) | YOLO-seg | Origine |
|---|---|---|---|---|---|
| `hull_slack` | tolérance autour de l'enveloppe du parc, en pixels | 20 | 20 | 20 | R2, a priori |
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

## Questions ouvertes

1. **Autre heure.** Aucun réglage n'a été vérifié en dehors de 18 h–19 h. C'est la priorité dès que les annotations de 19 h–21 h existeront.
2. **p_swap 0,01 pour SAM** (R2) : meilleur à 30 s sur le test et sur la validation, à confirmer sur une autre heure.
3. **accept < 0,3** n'a pas été testé pour YOLO-seg.
4. **G02** : le classifieur la reconnaît mal, faute de découpes. Piste : rééquilibrer les classes à l'entraînement.
5. **Temps réel** : seule la passe avant est disponible pour l'instant. Un lissage à retard fixe (afficher l'identité avec quelques secondes de retard) n'est pas encore écrit.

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
