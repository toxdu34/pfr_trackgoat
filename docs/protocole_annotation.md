# Protocole d'annotation

## Ce qui existe

L'heure 18 h–19 h de la caméra ch1 (2 juin 2025) est annotée : une image par minute, soit 60 images, avec les 14 chèvres numérotées G01 à G14. La numérotation G a été donnée selon la position des chèvres dans la première image : G01 à G08 le long du cornadis, de bas en haut, puis G09 à G14 autour du parc. Elle ne correspond pas à l'ordre du tableau de l'élevage.

## Ce dont on a besoin

### 1. Correspondance G01–G14 ↔ numéros du tableau

Les planches d'images, une page par chèvre, sont sur le Drive. Pour chaque G, indiquer le numéro de la chèvre, le lot, et ce qui a permis de la reconnaître : race, couleur du collier, forme de la tonte. Préciser aussi la certitude : sûre, probable ou incertaine.

Première proposition, à vérifier : le parc semble contenir le lot 2, avec G07 = 24106 (carré), G08 = 24135 (triangle) et G13 = 24033 (N, collier rouge).

### 2. Un jeu de test sur une autre heure

Il s'agit d'annoter une image toutes les 10 minutes entre 19 h et 21 h, soit environ 12 images.

- **Garder la numérotation G.** Les trois vidéos accélérées se suivent : en regardant à la suite depuis 18 h 59, on garde les mêmes G sans avoir à reconnaître les chèvres.
- **Même format que l'annotation existante** : une ligne par chèvre et par image, avec les colonnes `video`, `frame_index`, `video_frame`, `t_s`, `datetime`, `goat_id`, `x`, `y`, `w`, `h`. Les boîtes sont en pixels de l'image 2592×1944 de la vidéo accélérée 5×.
- **Boîtes serrées.** Près du cornadis, quand les chèvres sont collées, une boîte trop large englobe la voisine. Si une chèvre est trop cachée, mieux vaut la laisser sans boîte que de deviner.

Ce jeu de test est la seule façon de vérifier que la reconnaissance tient sur une autre heure. Aujourd'hui, tous nos chiffres viennent de la même heure.
