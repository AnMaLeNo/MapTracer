# Fausses cartes : une vérité exacte pour mesurer les erreurs (`tools/synth.py`, `tools/synth_eval.py`)

Sur la vraie carte, la vérité est une annotation : incomplète (la « précision » d'un modèle y est plafonnée par ce que
personne n'a annoté), approximative, et muette sur la cause d'une erreur. `tools/synth.py` dessine par programme une
carte dans le style de la carte Nexus et en garde **tout ce qu'il a dessiné** : le réseau au dixième de pixel, et chaque
signe autour. `tools/synth_eval.py` compare alors un tracé à cette vérité et rattache chaque erreur à sa cause.

Idée d'Antoine (2026-12-18), une fois la légende validée (`data/legend/`, voir `AGENT.md`) : si l'agent sait écrire la
légende, il sait dessiner une carte qui la respecte.

## Générer

```bash
python3 tools/synth.py out/synth --seed 1 --size 1600x1200
# → synth-001.jpg         la carte
#   synth-001.mapzones.json  la vérité de l'étage supérieur (maptracer-zones/1 : lue par oracle.py, trace.py, agent.py)
#   synth-001.truth.json     toute la vérité : les deux étages, les attributs des arêtes, chaque signe et sa place
```

Une graine donne toujours la même carte. Ce qui est dessiné, d'après la légende :

| signe | comment il est généré | dans la vérité |
|---|---|---|
| galerie | rues à deux directions dominantes et quelques diagonales, près de la moitié sinueuses (le cap dérive, avec des coudes) ; double trait gris, 3, 5 ou 8 px de large ; murs d'épaisseur et de gris inégaux, percés de rares petits trous | le graphe `upper`, largeur par arête ; objets `trou` |
| carrefour, cul-de-sac | croisements des rues ; bouts coupés court | nœuds de degré ≥ 3, nœuds `end` |
| rond-point | anneau de rayon 19,5 px, cercle noir et motif au centre | arêtes `ring`, objet `rond-point` |
| niche | petit décrochement de 5 à 8 px | petite arête `niche` en cul-de-sac |
| passage fermé | gros rectangle bleu foncé en travers, galerie barrée | réseau coupé, cul-de-sac de chaque côté |
| étage inférieur | galeries sinueuses à contour bleu, sous l'étage supérieur ; épis bleu clair si inondé | graphe `lower` (jamais dans `upper`) |
| passage entre étages | carré barré posé sur la galerie, à certains croisements des deux étages | objets `passage entre étages`, `croisement des étages` |
| puits | trois sortes, au bout de certains culs-de-sac | objet `puits` |
| plaque, étiquette, trait de rappel | tiret foncé le long du mur, texte à côté (placé de préférence hors des galeries), courbe noire entre les deux ; quelques noms de lieux en gros par-dessus | objets `plaque`, `étiquette` (boîte), `trait de rappel` (courbe) |
| quadrillage, aplat et taches bleu pâle, semis de points, front de taille, traits pâles de la surface | formes au hasard, dessinées sous le réseau | objets (polygones, courbes) |

Pas encore générés : les piliers dans une galerie, les salles, les encarts, les ossuaires et l'escalier de service. Le
rendu est sur-échantillonné 4 fois puis réduit, adouci, bruité et compressé en JPEG, pour avoir le grain d'un scan.

### Ce qu'Antoine en a dit

Première version (lot `synth-001-rendu`, 2026-12-18) : textes, culs-de-sac et carrefours « bien » ; mais des galeries
presque toutes droites, un fond presque uniforme (« comme si c'était beaucoup plus facile à lire que la vraie carte »),
des plaques posées en travers du mur au lieu de le longer, et des murs trop réguliers (« l'épaisseur du tracé de la vraie
carte n'est pas totalement homogène, et des fois il y a de petits trous »). Deuxième version : les quatre points sont
repris (lot `synth-001-rendu-2`). Comparée côte à côte à la vraie carte, elle reste moins nette, sans les niches
rectangulaires en créneaux ni l'écriture à la main des étiquettes.

## Mesurer

```bash
python3 tools/trace.py out/synth/synth-001.mapzones.json out/synth/synth-001.jpg --model models/v6-ft/model.pt --seed auto -o out/synth/v6ft
python3 tools/synth_eval.py out/synth/synth-001.truth.json out/synth/v6ft/trace_graph.json -o out/synth/v6ft   # un modèle
python3 tools/synth_eval.py out/synth/synth-001.truth.json --agent-sim 2.0 -o out/synth/agent                  # le moteur d'accrochage
python3 tools/synth_eval.py out/synth/synth-001.truth.json --cards synth-001-rendu                            # cartes pour l'humain
```

Le rapport (`synth_eval.json`, et `synth_eval.jpg` où chaque erreur est entourée et nommée) donne :

- **le tracé en trop, par cause** : galerie de l'étage inférieur suivie, trait de rappel suivi, front de taille suivi,
  passage fermé franchi, mauvaise bande d'un rond-point, tracé qui longe la galerie hors de son axe, dans le quadrillage,
  dans une étiquette, dans le vide ;
- **les arrêts, par cause** : là où le tracé s'arrête alors que la galerie continue, ce qu'il y a à cet endroit
  (étiquette posée sur la galerie, trait de rappel qui la croise, plaque, puits, carré barré, croisement avec l'étage
  inférieur, rond-point, niche, branche non vue à un carrefour, galerie large…), avec la longueur de réseau perdue
  derrière ;
- **les carrefours** retrouvés par sorte (ordinaire, de niche, de rond-point) et inventés, **les bouts** où le tracé
  s'arrête aussi, **les passages fermés** franchis.

`--agent-sim SIGMA` simule un agent qui lit parfaitement mais vise mal : il donne chaque galerie vraie par des points
bruités (écart-type SIGMA px) au moteur d'accrochage de `agent.py`. Aucune erreur de lecture n'y entre : ce qui reste est
la faute du moteur d'accrochage et des raccords. C'est son banc d'essai.

## Mesures (2026-12-18, deuxième version du générateur)

`v6-ft`, entraîné sur la vraie carte seulement, sur trois fausses cartes (graines 1 à 3, 78 649 px de galeries) :
**couverture 83,1 %, précision 95,7 %**, écart médian à l'axe 0,2 px. Par carte : 70,9 %, 90,2 % et 87,8 % de
couverture. Sur les holdouts de la vraie carte il couvre 97 à 99 % : la fausse carte lui est plus difficile, ou
simplement étrangère, on ne sait pas encore dans quelle proportion.

| là où il s'arrête | arrêts | réseau perdu derrière |
|---|---|---|
| galerie large (5 ou 8 px) | 11 | 3 537 px |
| une branche non vue à un carrefour | 30 | 2 297 px |
| jamais atteinte (aucun tracé n'y mène) | 2 | 1 866 px |
| rien de particulier (galerie simple) | 30 | 1 519 px |
| une étiquette posée sur la galerie | 13 | 1 493 px |
| dans le quadrillage | 13 | 745 px |
| un puits | 3 | 565 px |
| un trait de rappel qui croise la galerie | 3 | 375 px |
| un carré barré posé sur la galerie | 6 | 333 px |
| un croisement avec l'étage inférieur | 4 | 219 px |
| une niche | 33 | 151 px |
| une plaque | 2 | 34 px |

| ce qu'il trace en trop | fois | longueur |
|---|---|---|
| longe la galerie, hors de son axe | 102 | 1 377 px |
| une galerie de l'étage inférieur | 10 | 843 px |
| dans le quadrillage | 2 | 346 px |
| dans une étiquette | 8 | 320 px |
| un trait de rappel suivi comme une galerie | 12 | 263 px |
| le front de taille | 5 | 130 px |
| sortie par un trou du mur | 4 | 104 px |

Il **franchit 9 passages fermés sur 12**, ne s'arrête qu'à 252 culs-de-sac sur 519, retrouve 249 carrefours ordinaires
sur 295, 289 carrefours de niche sur 428, 20 de rond-point sur 24, et en invente 58.

Le moteur d'accrochage de l'agent, sur la carte de graine 1 (agent simulé, points à ± 2 px, lecture parfaite,
25 678 px) : **couverture 91,7 %, précision 95,1 %**, écart médian à l'axe 0,22 px. Ce qu'il rate n'est donc pas une
question de lecture :

- **les niches** : 65 carrefours de niche retrouvés sur 140, 67 fonds de niche sur 140 ;
- **des galeries simples** : 13 arrêts, 934 px, sans rien de particulier à l'endroit de l'arrêt — à examiner ;
- **l'axe** : 609 px de tracé à côté de la galerie (28 endroits), 537 px dans le vide (14 endroits) ;
- **les étiquettes posées sur la galerie** : 12 arrêts ; **les galeries larges** : 5 arrêts ;
- il ne franchit aucun des 4 passages fermés, retrouve 83 carrefours ordinaires sur 89 et 142 culs-de-sac sur 162.

C'est son banc d'essai : toute modification de `tools/snap.py` se mesure ici avant de servir sur la vraie carte.

La première version du générateur (galeries droites, fond presque vide) donnait 85,8 % / 97,7 % pour `v6-ft` et
91,8 % / 93,5 % pour le moteur d'accrochage : des chiffres voisins, mais des causes différentes (les étiquettes
posées sur les galeries y dominaient, parce qu'elles se plaçaient sans regarder le réseau).

À lire avec prudence : trois cartes, des écarts de 20 points d'une carte à l'autre ; la longueur « perdue derrière » un
arrêt dépend de ce qui se trouvait en aval ; et une fausse carte n'a que les difficultés qu'on a pensé à y mettre. Un
modèle se juge toujours, au bout du compte, sur les holdouts de la vraie carte.
