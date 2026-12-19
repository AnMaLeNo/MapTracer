# Fausses cartes : un générateur générique, et une vérité exacte pour mesurer les erreurs

`tools/synth.py` dessine une carte par programme et garde **tout ce qu'il a dessiné** : le réseau au dixième de pixel, et
chaque signe autour. `tools/synth_eval.py` compare un tracé à cette vérité et rattache chaque erreur à sa cause.

Sur une vraie carte, la vérité est une annotation : incomplète (la « précision » d'un modèle y est plafonnée par ce que
personne n'a annoté), approximative, et muette sur la cause d'une erreur. Une fausse carte sert donc à deux choses :
**mesurer** un modèle ou un annotateur de façon chirurgicale, et **fabriquer des données d'entraînement** dont la vérité
est sûre.

Idée d'Antoine (2026-12-18), une fois la légende de la carte Nexus validée (`data/legend/`, voir `AGENT.md`) : si l'agent
sait écrire la légende, il sait dessiner une carte qui la respecte. Le même jour, il a demandé que le générateur soit
**générique** : un outil qui puisse produire n'importe quel type de carte, au plus près de celle qu'on veut étudier.
C'est ce que fait la troisième version : rien de propre à une carte n'est écrit dans le programme, tout est dans un
**profil**.

## Générer

```bash
python3 tools/synth.py out/synth --profile nexus --seed 1            # une carte : nexus-001.jpg, .mapzones.json, .truth.json
python3 tools/synth.py out/synth --profile nexus --seed 1 --count 50 # cinquante cartes, graines 1 à 50
python3 tools/synth.py out/synth --profile plan-de-ville --seed 3 --size 2000x1500
python3 tools/synth.py --list                                        # les profils connus
```

| fichier | contenu |
|---|---|
| `<nom>.jpg` | la carte |
| `<nom>.mapzones.json` | la vérité du réseau à suivre (`maptracer-zones/1` : lue telle quelle par `oracle.py`, `train.py`, `trace.py`, `agent.py`) |
| `<nom>.truth.json` | toute la vérité (`maptracer-synth/2`) : chaque réseau, les attributs des arêtes, chaque signe et sa place, et le profil utilisé |

Une graine donne toujours la même carte. Les quantités d'un profil (nombre de rues, de taches…) valent pour sa taille de
référence et suivent la surface quand on change `--size`.

### Les profils fournis (`data/synth/profiles/`)

| profil | ce que c'est | réseau à suivre | leurres |
|---|---|---|---|
| `nexus` | la carte des catacombes : galeries à double trait fin sur un fond chargé. Écrit d'après la légende validée, **réglé sur les mesures de la vraie carte** | l'étage supérieur | l'étage inférieur (contour bleu), traits de rappel, lignes de surface, front de taille |
| `nexus-bordure` | variante de `nexus` : le quadrillage se tient à distance des galeries et se ferme par un double trait, comme en plusieurs endroits de la vraie carte. Sert en mélange avec `nexus` (voir [`LAB.md`](LAB.md)) | l'étage supérieur | les mêmes, plus ce double trait qui ressemble à une galerie fine |
| `plan-de-ville` | un plan de ville : rues à liseré de trois largeurs et couleurs, îlots bâtis, parcs, noms écrits le long des rues | les rues | une rivière, une voie ferrée en tirets |
| `croquis` | un relevé à main levée numérisé : un réseau en arbre d'un seul trait noir, papier jauni, flou et grain de scan | le trait noir | des courbes de niveau, un ruisseau en tirets |

Les deux derniers ne sont réglés sur aucune carte réelle : ils montrent que le moteur dessine autre chose que des
galeries, et servent de point de départ. `data/synth/profiles/essais/` garde les profils candidats comparés dans
[`LAB.md`](LAB.md) (ce qui a marché et ce qui n'a pas marché).

Depuis le 2026-12-19 le profil `nexus` en est à sa **quatrième version** : paragraphes de petit texte (gain mesuré sur
la vraie carte), étiquettes penchées et polices variées, puits posés aussi sur une galerie. Ces choix ne viennent plus
d'un jugement à l'œil mais d'entraînements comparés, jugés sur la vraie carte : c'est l'objet de `LAB.md`.

## Écrire un profil pour une autre carte

Un profil est un fichier JSON (`"format": "maptracer-synth-profile/1"`). Le plus simple est de copier celui qui ressemble
le plus à la carte visée. Il a quatre parties, dessinées dans cet ordre : `background`, `layers`, `signs`, puis `render`
pour les pixels.

**Une valeur** peut partout être fixe (`3`), tirée dans un intervalle (`[1.6, 2.3]` ; deux entiers donnent un entier,
écrire `3.0` pour un réel) ou tirée parmi des choix (`{"choice": [3, 5, 8], "weights": [0.8, 0.15, 0.05]}`).
**Une couleur** est `[r, v, b]`, un gris (`120`), un gris tiré (`{"gray": [92, 150]}`) ou un choix de couleurs.

### `layers` : les réseaux

Du dessous vers le dessus. Chaque réseau a un `name`, un `role` — `cible` (ce qu'il faut suivre ; un seul) ou `leurre`
(un réseau qui lui ressemble et qu'il ne faut pas suivre) —, un `layout`, un `style` et d'éventuelles `features`.

| `layout.type` | ce qu'il trace | principaux réglages |
|---|---|---|
| `streets` | des rues : deux directions dominantes, des diagonales, une part de rues sinueuses ; elles se croisent en carrefours | `tries` (nombre de rues tentées), `length`, `step`, `main_dirs` (part des rues dans les directions dominantes), `sinuous` (part des rues sinueuses), `drift`/`bend`/`bend_angle` (rues sinueuses : dérive du cap par pas, probabilité et angle d'un coude), `straight_drift`/`straight_bend`/`straight_bend_angle` (rues droites), `node_gap` (écart minimal entre deux carrefours), `parallel_gap` (écart minimal entre deux rues qui se longent), `min_cross_sin` (angle minimal d'un croisement) |
| `meanders` | quelques voies sinueuses indépendantes (étage inférieur, rivière, voie ferrée) | `count`, `step`, `steps`, `turn`, `from_border` (traverse la carte d'un bord à l'autre) |
| `tree` | un arbre : des troncs partis d'un bord, des branches qui s'en détachent et s'arrêtent avant de toucher une autre voie (grotte, rivière et affluents, sentiers) | `trunks`, `trunk_length`, `branches`, `branch_length`, `branch_angle`, `gap`, `turn` |

Réglages communs aux tracés, appliqués après coup : `drop` (part des tronçons retirés au hasard : c'est ce qui fait des
culs-de-sac), `min_component` (longueur minimale d'un morceau de réseau isolé), `stub` (moignon minimal), et la règle des
voies qui se frôlent :

- `min_cross_sin` : l'angle minimal d'un croisement (0,5 = 30°). Plus bas, les fourches très fermées gênent
  l'apprentissage (mesuré).
- `dead_end_gap` et `near_miss` : un cul-de-sac qui s'arrête à moins de `dead_end_gap` px d'une autre voie sans la
  rejoindre est, selon `near_miss`, prolongé jusqu'à elle s'il se dirige vers elle et raccourci sinon (`join`), toujours
  raccourci (`trim`), ou laissé tel quel (`allow`).

| `style.type` | dessin | réglages |
|---|---|---|
| `double` | deux traits (les murs, ou le liseré d'une rue) et un intérieur | `width` (largeur intérieure, tirée une fois par voie), `wall` (épaisseur du trait), `wall_color`, `fill`, `end_cap` (fond d'un cul-de-sac : `round`, `square`, `flat`), `rough` (trait irrégulier : `thickness`, `gray`, `every`), `holes` (petits trous dans le mur : `every`, `length`), `ticks` (épis de part et d'autre) |
| `stroke` | un seul trait | `width`, `color`, `dash` (`[plein, vide]`), `casing` (liseré) |

| `features[].type` | effet sur le réseau | réglages |
|---|---|---|
| `roundabout` | un carrefour devient un anneau où arrivent les voies | `max`, `r`, `ring` (attributs de l'anneau), `shape` (dessin du centre) |
| `closure` | la voie est coupée, un cul-de-sac de chaque côté, un signe dessus | `count`, `half_gap`, `shape` |
| `niche` | un petit décrochement perpendiculaire en cul-de-sac | `every` (un tous les N px), `depth`, `width`, `cap`, `traced` (`false` : dessinée mais absente de la vérité ; déconseillé, mesuré) |

### `signs` : les signes

Chaque signe a un `name` (c'est le nom qui apparaîtra dans les mesures), un `anchor` (où le poser), une `shape` (son
dessin) ou des `variants`, un rayon `r`, et éventuellement un `label`.

| `anchor.type` | où | réglages |
|---|---|---|
| `beside` | le long du mur d'une voie, jamais dans une autre voie ni contre un carrefour | `layer`, `every`, `gap`, `tilt` |
| `on` | sur l'axe d'une voie | `layer`, `every` |
| `end` | au bout d'un cul-de-sac, centré sur la voie | `layer`, `prob`, `offset` |
| `node` | sur un carrefour | `layer`, `prob`, `min_degree` |
| `crossing` | là où deux réseaux se croisent | `layer`, `with`, `prob` |
| `free` | n'importe où | `count` |

Sur un ancrage `on`, `end`, `node` ou `crossing`, `aside: {"prob": 0.5, "gap": 4.5}` pose le signe, une fois sur deux,
contre la voie plutôt que dessus. Des `variants` (chacune avec sa `shape` et un `weight`) font varier le dessin d'un
signe ou d'un rond-point ; le choix ne dépend que de l'endroit, il ne déplace rien d'autre sur la carte.

Une `shape` est une liste de formes simples dans le repère du signe (`u` le long de la voie, `v` en travers), en pixels :
`{"rect": [long, épais]}`, `{"circle": r}`, `{"line": [[u, v], [u, v]]}`, `{"poly": […]}`, avec `fill`, `color` ou
`outline`, `width` ou `ow`, et `at: [u, v]` pour décaler. Une longueur peut valoir `"full+3.5"` (largeur totale de la
voie, murs compris, plus 3,5 px) et une couleur `"wall"` (celle du mur de la voie).

Un `label` écrit un texte : `texts` (une liste, ou des listes dont on tire un mot chacune), `size`, `color`, `dist`
(distance au signe ; `0` : sur le signe), `two_lines`, `off_network` (chercher une place hors du réseau à suivre),
`leader` (trait de rappel courbe jusqu'au signe), `along: true` (écrit le long de la voie, avec `halo`), `angle` (texte
penché, en radians), `font_choice` (une police tirée par étiquette), `lines` et `words_per_line` (un paragraphe de
plusieurs lignes de mots tirés au hasard, `align`).

### `background` : le fond

`lines` (traits droits), `rects` (rectangles : îlots, bâtiments), `blobs` (taches et aplats), `hatch` (zones
quadrillées ou hachurées), `contours` (courbes fermées emboîtées), `front` (une limite sinueuse le long d'un bord, semis
de points derrière). Avec `"truth": "ligne"` ou `"zone"`, l'élément est gardé dans la vérité et devient une cause
d'erreur nommée (`name`) dans les mesures. `background_align: "<réseau>"` (à la racine du profil) fait suivre au fond
les directions des rues de ce réseau, et `align` au quadrillage. `hug` sur un quadrillage l'arrête avant les voies d'un
réseau et le ferme d'un trait qui longe leur mur (`gap`, `width`, `color`, `double` pour un trait double).

### `render` : les pixels

`supersample` (le dessin est fait plus grand puis réduit), `resample`, `blur`, `noise` (grain partout), `noise_ink`
(grain sur les traits), `paper_var` (papier inégal), `jpeg` (qualité), `subsampling` (`4:4:4` : couleurs nettes ;
`4:2:0` : franges de couleur autour des traits fins, comme la plupart des JPEG), `format` (`jpg` ou `png`).

Un tracé, un style, une feature, un fond ou un ancrage qui manque s'ajoute au moteur par une fonction et une ligne dans
le registre correspondant (`LAYOUTS`, `STYLES`, `FEATURES`, `BACKGROUNDS`, `anchors`).

## Régler un profil sur une vraie carte

```bash
python3 tools/synth.py --measure maps/nexus_alkhemia_2011.jpg --zones data/projects/nexus_alkhemia_2011-0202.maptracer.json
python3 tools/synth.py --measure out/synth/nexus-001.jpg --zones out/synth/nexus-001.mapzones.json
```

`--measure` dit ce qui se mesure sur une image de carte, vraie ou fausse : les pixels (netteté des bords, bruit,
compression, couleur du papier, part d'encre) et, avec une annotation du réseau (`--zones`, même partielle), le trait
(largeur intérieure, épaisseur et gris du mur, lus sur des coupes en travers des voies annotées) et la forme du réseau
(virages, carrefours et bouts par 1000 px). On le lance sur la vraie carte, puis sur une fausse : le profil est réglé
quand les deux colonnes se ressemblent.

C'est ce qui a été fait pour `nexus`, après la remarque d'Antoine sur la deuxième version (« j'ai l'impression que les
pixels de ta carte générée ne ressemblent pas à ceux de la carte originale ») :

| mesure | vraie carte | version 2 | version 3 (profil `nexus`) |
|---|---|---|---|
| JPEG : qualité estimée, couleurs | 99, 4:4:4 | 84, 4:2:0 | 97, 4:4:4 |
| raideur des bords (1 = net au pixel) | 0,80 | 0,73 | 0,88 |
| bruit sur les aplats | 0,53 | 0,93 | 0,34 |
| largeur intérieure d'une galerie (médiane) | 2,2 px | 3,2 px | 2,2 px |
| épaisseur du mur (médiane) | 1,8 px | 2,2 px | 1,5 px |
| gris du mur (médiane) | 154 | 120 | 143 |
| virage par pas de 18 px (90ᵉ centile) | 0,52 rad | 0,15 rad | 0,44 rad |
| carrefours pour 1000 px de réseau | 8,0 | 9,6 | 9,7 |

La vraie carte est un dessin net, sans bruit, enregistré presque sans perte ; la deuxième version lui prêtait à tort le
grain d'un scan, des franges de couleur (JPEG 4:2:0, et un gris de mur tiré séparément sur chaque couleur), des galeries
trop larges, des murs trop épais et trop foncés, et des tracés trop arrondis là où la vraie carte fait des coudes francs.

## Comparer deux variantes

`--set chemin=valeur` change une valeur du profil pour une génération ; un élément de liste se désigne par son rang ou
par son `name`, et `liste.+=…` en ajoute un. On peut ainsi fabriquer deux jeux de cartes qui ne diffèrent que d'une règle, entraîner un modèle sur
chacun, et juger sur la vraie carte laquelle lui ressemble le plus — idée d'Antoine pour ce dont il n'est pas sûr :

```bash
python3 tools/synth.py out/avec --seed 1 --count 20
python3 tools/synth.py out/sans --seed 1 --count 20 --set "layers.étage supérieur.layout.near_miss=allow"
```

## Mesurer

```bash
python3 tools/trace.py out/synth/nexus-001.mapzones.json out/synth/nexus-001.jpg --model models/v6-ft/model.pt --seed auto -o out/synth/v6ft
python3 tools/synth_eval.py out/synth/nexus-001.truth.json out/synth/v6ft/trace_graph.json -o out/synth/v6ft   # un modèle
python3 tools/synth_eval.py out/synth/nexus-001.truth.json --agent-sim 2.0 -o out/synth/agent                  # le moteur d'accrochage
python3 tools/synth_eval.py out/synth/nexus-001.truth.json --cards nexus-rendu                                 # cartes pour l'humain
```

`synth_eval.py` ne connaît aucun type de carte : les causes portent les noms que le profil a donnés à ses réseaux et à
ses signes. Le rapport (`synth_eval.json`, et `synth_eval.jpg` où chaque erreur est entourée et nommée) donne :

- **le tracé en trop, par cause** : suit un autre réseau (un leurre), suit un trait (trait de rappel, ligne du fond),
  franchit une fermeture, mauvaise bande d'un rond-point, longe la voie hors de son axe, sort par un trou du mur, dans
  une zone (texte, quadrillage), dans le vide ;
- **les arrêts, par cause** : là où le tracé s'arrête alors que la voie continue, ce qu'il y a à cet endroit (un signe
  devant, un texte dessus, un trait qui la croise, un croisement avec un autre réseau, une branche non vue à un
  carrefour, une voie large…), avec la longueur de réseau perdue derrière ;
- **les carrefours** retrouvés par sorte et inventés, **les bouts** où le tracé s'arrête aussi, **les fermetures**
  franchies.

`--agent-sim SIGMA` simule un agent qui lit parfaitement mais vise mal : il donne chaque voie vraie par des points
bruités (écart-type SIGMA px) au moteur d'accrochage de `agent.py`. Aucune erreur de lecture n'y entre : ce qui reste est
la faute du moteur d'accrochage et des raccords. C'est son banc d'essai. Il suppose des galeries à double trait : sur les
profils `plan-de-ville` et `croquis`, le moteur d'accrochage actuel n'a pas été essayé.

## Mesures (2026-12-18, troisième version, profil `nexus`, graines 1 à 3)

Ces mesures datent de la troisième version du profil, avec la vérité d'alors, qui débordait de l'image (jusqu'à 30 px
hors du cadre : du réseau y était compté « manqué » à tort ; la vérité est coupée au bord depuis le 2026-12-19). Les
comparaisons d'entraînements, plus solides, sont dans [`LAB.md`](LAB.md).

### La couverture d'un tracé en boucle dépend de la forme du réseau, pas seulement de la lecture

`trace.py --seed auto` part d'un point par morceau de réseau et s'arrête à chaque doute : sur un réseau peu maillé, un
seul arrêt sur une artère fait perdre tout ce qui est derrière. La troisième version a un réseau moins maillé que la
deuxième (les bâtonnets isolés ne sont plus sauvés, les culs-de-sac qui frôlaient une galerie sont réglés), et la
couverture de `v6-ft` y tombe à **49,0 %** (18,8 %, 69,4 % et 54,5 % selon la carte) contre 83,1 % sur la deuxième, avec
une précision de **97,9 %** (95,7 % avant). Ce n'est pas le dessin qui est devenu plus dur à lire. Trois mesures le
montrent :

1. **La même carte, sept variantes d'un seul réglage** (graine 2, même réseau sauf indication) : la couverture va de 31 %
   à 77 % alors que le nombre d'arrêts par longueur parcourue bouge peu.

   | variante | arrêts pour 1000 px parcourus | couverture |
   |---|---|---|
   | profil `nexus` | 3,5 | 69,4 % |
   | sans aucun signe (ni plaque, ni étiquette, ni puits) | 2,0 | 75,0 % |
   | virages de la deuxième version (arrondis, peu de coudes) | 2,2 | 77,3 % |
   | sans niches | 2,7 | 57,8 % |
   | trait de la deuxième version (large, épais, foncé ; donc sans niches) | 3,4 | 22,0 % |
   | pixels de la deuxième version (flou, grain, JPEG 4:2:0) | 3,5 | 32,7 % |
   | murs réguliers, sans trous | 3,6 | 70,6 % |
   | culs-de-sac et niches arrondis | 4,0 | 30,9 % |

   Ce qui arrête le modèle, ce sont donc les signes posés sur les galeries, les coudes francs et les niches ; le grain
   des pixels, la régularité des murs et la largeur du trait ne changent presque rien.

2. **Le nombre d'arrêts pour 1000 px parcourus** (ajouté au rapport de `synth_eval.py`) : 3,9 sur la troisième version,
   2,3 sur la deuxième.

3. **La lecture point par point**, sans boucle (`tools/audit.py` : le modèle rejoue chaque point de la vérité), en
   anomalies pour 1000 états :

   | | galerie non vue | branche inventée | cul-de-sac non vu |
   |---|---|---|---|
   | vraie carte (projet 0202, en partie vu à l'entraînement) | 0,6 | 12,3 (surtout des branches non annotées) | 1,5 |
   | deuxième version (3 cartes) | 9,3 | 8,6 | 6,6 |
   | troisième version (3 cartes) | 10,8 | 6,4 | 3,0 |

   Les deux versions se lisent à peu près aussi bien ; la troisième fait inventer moins de branches et le modèle y
   reconnaît deux fois mieux les culs-de-sac, maintenant fermés au carré comme sur la vraie carte. Les deux restent bien
   plus dures que la vraie carte pour un modèle qui n'a appris que sur elle (et la ligne « vraie carte » le flatte : une
   partie de ce projet a servi à l'entraîner).

Conséquence pour la suite : comparer deux réglages ou deux modèles sur le nombre d'arrêts et sur la lecture point par
point, pas sur la couverture en boucle.

### `v6-ft` sur les trois cartes (81 576 px de galeries)

| là où il s'arrête | arrêts | réseau perdu derrière |
|---|---|---|
| jamais atteinte (aucun tracé n'y mène) | 6 | 13 991 px |
| rien de particulier (galerie simple) | 42 | 7 587 px |
| sous une étiquette | 12 | 7 099 px |
| dans le quadrillage | 9 | 4 137 px |
| devant une plaque | 6 | 3 435 px |
| une branche non vue à un carrefour | 34 | 3 095 px |
| devant un puits | 10 | 731 px |
| devant un passage entre étages | 2 | 485 px |
| croisé par un trait de rappel | 4 | 355 px |
| croisé par une ligne de surface | 3 | 207 px |
| une niche | 31 | 130 px |

| ce qu'il trace en trop | fois | longueur |
|---|---|---|
| une galerie de l'étage inférieur | 3 | 467 px |
| dans une étiquette | 8 | 168 px |
| un trait de rappel suivi comme une galerie | 4 | 149 px |
| longe la galerie, hors de son axe | 13 | 134 px |
| une ligne de surface | 1 | 75 px |

Il **franchit 9 passages fermés sur 12**, s'arrête à 169 culs-de-sac sur 463, retrouve 176 carrefours ordinaires sur
370, 48 carrefours de niche sur 377, 9 de rond-point sur 22, et en invente 31. Ces comptes ne portent que sur la partie
du réseau qu'il a atteinte.

### Le moteur d'accrochage de l'agent (carte de graine 1, agent simulé, points à ± 2 px, 24 242 px)

**Couverture 92,1 %, précision 94,5 %**, écart médian à l'axe 0,23 px (91,7 % et 95,1 % sur la deuxième version). Aucune
erreur de lecture n'y entre :

- **les niches** : 20 carrefours de niche retrouvés sur 115, 30 fonds de niche sur 115. Elles sont maintenant des
  créneaux de 4 à 7 px, comme sur la vraie carte, et le moteur les lisse presque toutes ;
- **les puits** : 24 arrêts. Le puits est posé sur le bout de la galerie et le tracé s'arrête à son bord au lieu d'aller
  jusqu'à son centre ;
- **des galeries simples** : 13 arrêts, 499 px ; **sous une étiquette** : 18 arrêts, 372 px ;
- **l'axe** : 706 px de tracé à côté de la galerie (32 endroits), 177 px dans le vide ;
- il ne franchit aucun des 4 passages fermés (un tracé de 53 px déborde sur l'un d'eux sans le traverser), retrouve
  98 carrefours ordinaires sur 105, les 7 de rond-point, et 111 culs-de-sac sur 154.

À lire avec prudence : trois cartes ; la longueur « perdue derrière » un arrêt dépend de ce qui se trouvait en aval ; et
une fausse carte n'a que les difficultés qu'on a pensé à y mettre. Un modèle se juge toujours, au bout du compte, sur les
holdouts de la vraie carte.

## Ce qu'Antoine en a dit

**Première version** (lot `synth-001-rendu`) : textes, culs-de-sac et carrefours « bien » ; mais des galeries presque
toutes droites, un fond presque uniforme (« comme si c'était beaucoup plus facile à lire que la vraie carte »), des
plaques posées en travers du mur au lieu de le longer, et des murs trop réguliers (« l'épaisseur du tracé de la vraie
carte n'est pas totalement homogène, et des fois il y a de petits trous »).

**Deuxième version** (lot `synth-001-rendu-2` : 3 cartes justes, 2 fausses, 3 « pas sûr ») :

| sa remarque | ce qui a été fait |
|---|---|
| les pixels ne ressemblent pas à ceux de la vraie carte ; ce serait bien que ce soit réglable | la section `render` du profil, et `--measure` pour la régler sur la vraie carte (tableau plus haut) |
| deux galeries du même étage qui se frôlent sans se rejoindre : bizarre, sans en être sûr ; à rendre réglable, pour comparer un modèle entraîné avec et sans | `near_miss` et `dead_end_gap` ; le profil `nexus` les raccorde ou les raccourcit, `--set …near_miss=allow` les laisse |
| une plaque posée au milieu d'un chemin : impossible | un signe posé le long d'un mur ne l'est jamais dans une autre voie ni contre un carrefour |
| les culs-de-sac sont très arrondis ; à rendre réglable | `end_cap` ; le profil `nexus` les ferme au carré, comme la vraie carte, et les niches deviennent des créneaux |
| un puits qui n'est pas au-dessus d'un passage n'existe pas | le puits est centré sur le bout de la galerie (ou sur un carrefour), plus à côté |

Et sa demande d'ensemble : un générateur générique, qui serve à d'autres types de cartes.

**Troisième version** (lot `nexus-rendu-3` : 7 cartes justes, 1 « pas sûr ») : puits, plaque, passage fermé et rond-point
jugés justes. Deux précisions, reprises dans le profil `nexus` : le signe de passage entre étages n'est pas toujours
pile au milieu de la galerie, il peut être à côté, collé contre elle (`aside`) ; et un rond-point n'a pas forcément un
cercle noir au centre (trois `variants`). Antoine n'est sûr d'aucune des deux : ce sont des variations, pas des règles.
Les mesures ci-dessus datent d'avant cet ajustement : même réseau, mais plaques et étiquettes placées autrement.

## Ce qui manque encore

- Dans le profil `nexus` : les piliers dans une galerie, les salles, les encarts, les ossuaires, l'escalier de service,
  l'écriture à la main des étiquettes.
- Dans le moteur : des voies dont la largeur change en chemin, des places et des salles (surfaces où l'on circule), des
  réseaux à plusieurs cibles, une carte pivotée ou déformée comme une photo.
- `--measure` donne les chiffres ; reporter ces chiffres dans le profil se fait encore à la main.
