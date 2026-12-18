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
| galerie | rues à deux directions dominantes et quelques diagonales, coupées au hasard ; double trait gris, 3, 5 ou 8 px de large ; tracé légèrement ondulé | le graphe `upper`, largeur par arête |
| carrefour, cul-de-sac | croisements des rues ; bouts coupés court | nœuds de degré ≥ 3, nœuds `end` |
| rond-point | anneau de rayon 19,5 px, cercle noir et motif au centre | arêtes `ring`, objet `rond-point` |
| niche | petit décrochement de 5 à 8 px | petite arête `niche` en cul-de-sac |
| passage fermé | gros rectangle bleu foncé en travers, galerie barrée | réseau coupé, cul-de-sac de chaque côté |
| étage inférieur | galeries sinueuses à contour bleu, sous l'étage supérieur ; épis bleu clair si inondé | graphe `lower` (jamais dans `upper`) |
| passage entre étages | carré barré posé sur la galerie, à certains croisements des deux étages | objets `passage entre étages`, `croisement des étages` |
| puits | trois sortes, au bout de certains culs-de-sac | objet `puits` |
| plaque, étiquette, trait de rappel | tiret foncé contre le mur, texte à côté, courbe noire entre les deux ; quelques noms de lieux en gros par-dessus | objets `plaque`, `étiquette` (boîte), `trait de rappel` (courbe) |
| quadrillage, aplat et taches bleu pâle, semis de points, front de taille, traits pâles de la surface | formes au hasard, dessinées sous le réseau | objets (polygones, courbes) |

Pas encore générés : les piliers dans une galerie, les salles, les galeries courbes de l'étage supérieur, les encarts, les
ossuaires et l'escalier de service. Le rendu est sur-échantillonné 4 fois puis réduit, adouci et compressé en JPEG, pour
avoir le grain d'un scan.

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

## Premières mesures (2026-12-18)

`v6-ft`, entraîné sur la vraie carte seulement, sur trois fausses cartes (graines 1 à 3, 48 551 px de galeries) :
**couverture 85,8 %, précision 97,7 %**, écart médian à l'axe 0,19 px. Le style est donc assez proche du vrai pour que
le modèle s'y retrouve sans avoir jamais vu une fausse carte.

| là où il s'arrête | arrêts | réseau perdu derrière |
|---|---|---|
| une étiquette posée sur la galerie | 11 | 3 088 px |
| rien de particulier (galerie simple) | 38 | 2 148 px |
| galerie large (5 ou 8 px) | 15 | 563 px |
| une branche non vue à un carrefour | 6 | 424 px |
| dans le quadrillage | 1 | 300 px |
| une plaque | 2 | 179 px |
| une niche | 29 | 130 px |
| un rond-point | 2 | 43 px |

En trop : il suit le front de taille (2 fois, 691 px), il **franchit les 12 passages fermés sur 12**, et ne s'arrête
qu'à 33 culs-de-sac sur 78. Il retrouve 100 carrefours ordinaires sur 122, 207 carrefours de niche sur 267, 18 de
rond-point sur 24.

Le moteur d'accrochage de l'agent, sur la carte de graine 1 (agent simulé, points à ± 2 px, lecture parfaite) :
**couverture 91,8 %, précision 93,5 %**, écart médian à l'axe 0,19 px. Ce qu'il rate n'est donc pas une question de
lecture :

- **les niches** : 48 carrefours de niche retrouvés sur 95, 50 fonds de niche sur 95 ;
- **les étiquettes posées sur la galerie** : 20 arrêts, et le chemin les contourne par le vide (406 px « dans le vide ») ;
- **l'axe** : 573 px de tracé à côté de la galerie plutôt que dedans (31 endroits) ;
- **les galeries larges** : 6 arrêts, 254 px ;
- il ne franchit aucun des 4 passages fermés et retrouve les 8 carrefours de rond-point.

C'est son banc d'essai : toute modification de `tools/snap.py` se mesure ici avant de servir sur la vraie carte.

À lire avec prudence : trois cartes, un seul départ de suivi par composante ; la longueur « perdue derrière » un arrêt
dépend de ce qui se trouvait en aval ; et une fausse carte n'a que les difficultés qu'on a pensé à y mettre. Un modèle se
juge toujours, au bout du compte, sur les holdouts de la vraie carte.
