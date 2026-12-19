# Itérer seul : le banc d'expériences et la pipeline « axe »

Direction donnée par Antoine le 2026-12-19 : tout miser sur le générateur de fausses cartes (`tools/synth.py`, voir
[`SYNTH.md`](SYNTH.md)) et s'en servir pour produire des données en masse, entraîner et comparer des modèles, essayer des
pipelines — sans validation humaine à chaque pas. Quand un réglage est incertain, on ne demande pas : on fabrique deux
jeux de cartes, on entraîne deux modèles, on compare.

Deux outils en sont sortis :

- `tools/synth_lab.py` — le **banc d'expériences** : un jeu de fausses cartes, un entraînement du suiveur, une mesure,
  un tableau.
- `tools/seg.py` — la **pipeline « axe »** : un réseau qui colorie d'un coup l'axe de toutes les galeries d'une image,
  puis un graphe tiré de ce coloriage. Elle n'est possible qu'avec les fausses cartes.

## Deux juges, et ce que chacun vaut

Antoine a prévenu : son annotation manuelle de la vraie carte n'est pas la vérité absolue. Elle ne couvre qu'une partie
de la carte, il y a des cas qu'elle ne contient pas, des niches et de petits culs-de-sac qu'il n'a pas tracés, des
endroits peu précis. Un modèle peut voir plus et mieux que lui ; régler le générateur pour coller à cette annotation
serait du sur-apprentissage. D'où deux juges, qui ne mesurent pas la même chose :

| juge | ce qui y est fiable | ce qui ne l'est pas |
|---|---|---|
| **la vraie carte**, zones de validation jamais montrées à l'entraînement (`4200,3200,5800,3600` et `3000,2500,4100,2900`) | le **rappel** : une galerie annotée existe, un modèle qui ne la voit pas se trompe | ce que le modèle voit **en plus** : ce peut être une vraie niche non annotée. On le regarde à l'œil, on ne le pénalise pas |
| **des fausses cartes mises de côté** (idée d'Antoine), jamais vues à l'entraînement | tout : la vérité est exacte (précision, culs-de-sac, carrefours, niches) | elles ne contiennent que ce que le générateur sait dessiner : un modèle peut y être parfait et rater la vraie carte |

La seule zone de la vraie carte annotée presque entièrement est `3560,2500,4100,2830` (l'annotation d'Antoine, plus
celle de l'agent corrigée par ses marques : 3 643 px de galeries, 21 carrefours). La précision n'a de sens que là, et la
zone est petite : s'y régler au pixel serait encore du sur-apprentissage. Les images de diagnostic et les lots de
cartes de validation servent à regarder ailleurs.

## La pipeline « axe » (`tools/seg.py`)

Le suiveur (`oracle.py`, `train.py`, `trace.py`) avance pas à pas : un seul doute l'arrête, et tout ce qui est derrière
est perdu. La pipeline « axe » ne parcourt rien : un réseau entièrement convolutif (U-Net sur ResNet-18, avec une
branche à pleine résolution parce que les galeries font 2 à 3 px de large) marque chaque pixel qui est sur l'axe d'une
galerie à suivre ; le résultat est squelettisé, puis converti en graphe (carrefours, bouts, arêtes simplifiées) au
format `maptracer-zones/1`.

Elle demande une vérité pixel par pixel sur des images entières : impossible à annoter à la main, gratuite avec les
fausses cartes. Elle s'entraîne donc **sur des fausses cartes seulement** et n'a jamais vu la vraie carte.

```bash
python3 tools/synth.py out/lab/seg/maps --profile nexus --seed 5000 --count 96       # les cartes d'entraînement
python3 tools/seg.py train out/lab/seg/maps -o out/lab/seg/run1 --steps 8000 --blur-aug
python3 tools/seg.py predict out/lab/seg/run1/model.pt maps/nexus_alkhemia_2011.jpg --bbox 3560,2500,4100,2830 -o out/pred
python3 tools/seg.py eval out/lab/seg/run1/model.pt --synth out/lab/data/eval-nexus/maps --views out/vues
python3 tools/seg.py evalgraph trace_out/trace_graph.json          # un autre tracé (suiveur, agent), même mesure
python3 tools/seg.py cards out/lab/seg/run1/model.pt axe-1 -n 10    # un lot de cartes pour la page de validation
```

`predict` écrit `heat.png` (la probabilité « axe »), `graph.mapzones.json` et `view.jpg`. `eval` mesure à 3 px près le
rappel (part de l'axe vrai retrouvée) et la précision (part du squelette qui est sur un axe vrai), sur la vraie carte
et sur des fausses cartes mises de côté ; `--views` écrit les images de diagnostic (vert = juste, rouge = en trop ou
non annoté, bleu = manqué).

### Résultats

Tout est mesuré à 3 px près. « Zone complète » : la seule zone de la vraie carte annotée presque entièrement
(3 643 px de galeries, 21 carrefours). « Zone de texte » : un paragraphe de la vraie carte où il n'y a rien à suivre
(860 × 280 px) ; tout ce qui y est tracé est en trop.

**Face aux autres tracés, sur la zone complète :**

| tracé | a vu la vraie carte ? | rappel | précision | carrefours retrouvés | carrefours en plus |
|---|---|---|---|---|---|
| suiveur `v6-ft`, en boucle (`trace.py --seed auto --reseed 3`) | oui, entraîné dessus | 90,2 % | 91,6 % | 18 / 21 | 8 |
| annotation de l'agent à l'aveugle (`bench-ho2`, avant corrections) | — | 94,0 % | 94,9 % | 13 / 21 | 4 |
| pipeline « axe », 25 secondes d'entraînement sur 8 fausses cartes | non | 95,6 % | 78,2 % | | |
| pipeline « axe », profil `nexus` version 3, 8 000 pas (`run1`) | non | 96,5 % | 88,6 % | 21 / 21 | 31, dont 4 hors niches |
| **pipeline « axe », modèle final `axe-v1`** | non | **96,4 %** | **93,2 %** | 20 / 21 | 19, dont 3 hors niches |

La pipeline « axe » trace toute la vraie carte (6 307 × 6 307 px) en une dizaine de secondes. Sur les fausses cartes mises de côté,
elle retrouve plus de 99,9 % du réseau avec plus de 99,9 % de précision ; convertie en graphe et passée à
`synth_eval.py` sur une carte : 75 carrefours ordinaires sur 75, 7 de rond-point sur 7, 74 de niche sur 91, 102
culs-de-sac sur 107, 1 carrefour inventé. Tout l'écart restant est donc entre les fausses cartes et la vraie : c'est le
générateur qu'il faut améliorer, pas le réseau.

**Ce que chaque réglage du générateur change** (un entraînement de 8 000 pas par ligne, 96 cartes) :

| profil d'entraînement | zone complète : rappel | précision | carrefours en plus, hors niches | zone de texte : tracé à tort | fausses cartes `eval-nexus` : rappel |
|---|---|---|---|---|---|
| `nexus` version 3 (`run1`) | 96,5 % | 88,6 % | 4 | 1 863 px | 99,99 % |
| le même, autre graine (`run1b`) : **le bruit** | 96,3 % | 87,9 % | 6 | 2 066 px | 99,99 % |
| + **paragraphes de petit texte** | 96,0 % | **90,6 %** | 6 | **379 px** | 99,99 % |
| + quadrillage fermé d'un trait le long des galeries | 96,1 % | 88,0 % | 4 | 1 935 px | 99,4 % |
| + quadrillage tenu à distance, fermé d'un **double trait** | 94,1 % | **92,7 %** | 5 | 510 px | **93,1 %** |
| candidat c1 : étiquettes penchées, polices variées, étage inférieur varié, conduites pâles, fond aligné, créneaux denses, fourches, puits sur galerie | 96,8 % | 87,4 % | 6 | 1 782 px | 99,99 % |
| candidat c2 : quadrillage bordé + galeries larges (11 à 15 px) | 95,8 % | 85,4 % | 7 | 7 167 px | 98,7 % |
| candidat c3 : c2 + paragraphes | 96,3 % | 89,2 % | 3 | 285 px | 98,6 % |

Lecture, au bruit près (0,3 point de rappel, 0,7 de précision, 200 px de texte) :

- **Les paragraphes de texte** sont le seul ajout franchement gagnant : la vraie carte est couverte de textes
  explicatifs que le générateur ne dessinait pas, et le modèle traçait l'intérieur des lettres fermées.
- **Le candidat c1 n'apporte rien** : huit idées « plausibles » d'un coup, aucun effet. Deviner ce qui manque ne
  marche pas ; il faut regarder les erreurs sur la vraie carte, puis tester une chose à la fois.
- **Les galeries larges nuisent** : la vraie carte n'en a pas (les bandes blanches larges qui longent certaines
  galeries n'en sont pas, d'après l'annotation), et le modèle se met à voir un couloir dans tout espace blanc entre deux
  traits.
- **Le double trait** est un vrai dilemme de la carte elle-même : le long de certaines galeries, le quadrillage se
  ferme par deux traits parallèles écartés de 2 px, qui ressemblent trait pour trait à une galerie fine. L'apprendre
  enlève ces fausses galeries (précision + 4 points) mais fait aussi rejeter de vraies galeries fines (rappel − 2,4
  points, et 7 % de galeries perdues sur les fausses cartes sans cette bordure). Le modèle final est entraîné sur un
  mélange des deux conventions pour qu'il apprenne à trancher par le contexte.

**Le modèle final `axe-v1`** : 384 fausses cartes (144 du profil `nexus`, 144 de `nexus-bordure`, et 96 cartes aux
traits et aux culs-de-sac variés pour la robustesse), 20 000 pas.

Sur la zone complète de la vraie carte : rappel 96,4 %, précision 93,2 %, 20 carrefours sur 21, et 78 px tracés à
tort dans la zone de texte (1 863 px au départ). Sur les trois jeux de fausses cartes mises de côté : plus de 99,98 %
en rappel comme en précision. Le mélange a donc donné la précision du double trait sans en payer le rappel.

Le même entraînement refait avec un autre tirage (`axe-v1b`) donne 96,2 % de rappel, 92,2 % de précision, 21 carrefours
sur 21 et 88 px dans la zone de texte : le résultat tient, à un point de précision près.

Le modèle est versionné dans `models/axe-v1/` (27 Mo, recette et limites dans son `NOTES.md`). Le lot `axe-1` de la
page de validation présente douze fenêtres de la vraie carte prises au hasard avec son tracé : les marques qu'Antoine y
posera sont des faits sur la carte, et serviront à juger les modèles suivants ailleurs que sur la seule zone complète.

### Ce qu'elle ne sait pas faire

- Les **encarts** (salles redessinées à plus grande échelle, larges espaces gris) : elle n'y trouve que des miettes. Le
  générateur n'en dessine pas.
- Elle trace les **niches** comme de petites branches (le générateur les met dans la vérité) : chaque niche fait un
  carrefour de plus. C'est voulu, mais c'est une convention à trancher, et `to_graph(prune=…)` peut les retirer.
- Les motifs en cercles autour de certains ronds-points et quelques galeries de l'étage inférieur sont encore tracés à
  tort.
- Le graphe sort tel quel du squelette : pas encore de raccord des petites coupures (sous une plaque, un signe).

## Le banc d'expériences (`tools/synth_lab.py`)

```bash
python3 tools/synth_lab.py real                                  # une fois : états de la vraie carte (train + validation)
python3 tools/synth_lab.py data base --profile nexus --maps 24   # un jeu de fausses cartes et ses états (≈ 160 000, 1 min)
python3 tools/synth_lab.py data sans-regle --set "layers.étage supérieur.layout.near_miss=allow"
python3 tools/synth_lab.py train s-base --data base              # suiveur entraîné sur les fausses cartes seules
python3 tools/synth_lab.py train m-base --data base --real --init models/v6-ft/model.pt     # mêlé au vrai, affinage
python3 tools/synth_lab.py eval v6-ft models/v6-ft/model.pt      # un modèle existant, mêmes mesures
python3 tools/synth_lab.py fails s-base -n 48                    # planche des états réels les plus ratés
python3 tools/synth_lab.py table                                 # tous les résultats
python3 tools/synth_lab.py clean base                            # rendre la place (4 Go par jeu de 24 cartes)
```

Tout est rangé dans `out/lab/` (non versionné). Les jeux d'évaluation sur fausses cartes sont listés dans
`out/lab/evalsets.json`. Un fichier `out/lab/deadline` (heure Unix) interdit de lancer ou de prolonger un calcul sur la
carte graphique après cette heure : la carte sert aussi à autre chose sur cette machine.

Chaque entraînement est jugé par les deux juges. Sur la vraie carte : `R` (rappel des directions annotées), le rappel
aux carrefours, les états où il **manque** une direction annotée (fiable) et ceux où le modèle en voit une **en trop**
(à regarder à l'œil). `fails` range les états ratés par sorte et en fait une planche : c'est là qu'on voit ce que les
fausses cartes n'apprennent pas.

### Résultats

Suiveur (ResNet-18, 32 directions), 24 fausses cartes par jeu (≈ 160 000 exemples), 6 époques, jugé sur les 9 603
états des deux zones de validation de la vraie carte (dont 45 culs-de-sac seulement : cette colonne-là n'est pas
donnée, trop bruitée) et sur 6 fausses cartes mises de côté (`eval-nexus`). `s-…` : entraîné sur les fausses cartes
seules, sans avoir vu la vraie carte.

| essai | vraie carte : états où il manque une galerie annotée, pour 1000 | « en trop », pour 1000 | rappel | rappel aux carrefours | fausses cartes : F1 | culs-de-sac | carrefours |
|---|---|---|---|---|---|---|---|
| `v6-ft` (entraîné sur la vraie carte) | 33,3 | 15,3 | 96,6 % | 85,1 % | 0,936 | 88 % | 77 % |
| `m-base` (`v6-ft` affiné sur vraie carte + fausses cartes) | 33,3 | 18,8 | 96,7 % | 85,1 % | 0,973 | 86 % | 91 % |
| `r-ft` (`v6-ft` affiné sur la vraie carte seule : témoin) | 34,6 | 15,0 | 96,5 % | 84,0 % | 0,935 | 89 % | 76 % |
| `s-base2` (profil `nexus`, autres cartes) | 37,3 | 50,3 | 96,2 % | 83,3 % | 0,980 | 85 % | 93 % |
| `s-puits-on` (+ puits posés sur une galerie) | 37,6 | 58,1 | 96,2 % | 83,7 % | 0,983 | 91 % | 94 % |
| `s-virages-v2` (virages arrondis de la version 2) | 38,0 | 51,4 | 96,1 % | 83,3 % | 0,982 | 93 % | 94 % |
| `s-pixels-v2` (flou, grain, JPEG 4:2:0 de la version 2) | 38,7 | 63,2 | 96,0 % | 82,8 % | 0,983 | 91 % | 94 % |
| `s-align` (fond et quadrillage dans le sens des galeries) | 38,7 | 58,2 | 96,0 % | 82,6 % | 0,983 | 92 % | 95 % |
| **`s-base` (profil `nexus`)** | 38,9 | 54,1 | 96,0 % | 83,7 % | 0,984 | 91 % | 95 % |
| `s-cap-round` (culs-de-sac et niches arrondis) | 39,7 | 42,0 | 96,0 % | 84,2 % | 0,982 | 95 % | 94 % |
| `s-base-g1` (profil `nexus`, autre graine d'entraînement) | 41,9 | 48,9 | 95,7 % | 81,0 % | 0,978 | 89 % | 93 % |
| `s-sans-fond` (aucun fond) | 42,6 | 49,4 | 95,5 % | 79,8 % | 0,980 | 89 % | 93 % |
| `s-nm-allow` (galeries qui se frôlent laissées telles quelles) | 44,2 | 48,0 | 95,4 % | 79,1 % | 0,977 | 93 % | 91 % |
| `s-sans-niches` (aucune niche) | 44,3 | 15,4 | 95,4 % | 80,0 % | 0,965 | 86 % | 86 % |
| `s-creneaux` (niches trois fois plus denses, hors de la vérité) | 46,7 | 7,3 | 95,3 % | 77,8 % | 0,956 | 88 % | 80 % |
| `s-fourches` (croisements jusqu'à 17° au lieu de 30°) | 47,0 | 40,3 | 95,0 % | 78,0 % | 0,974 | 77 % | 90 % |
| `s-niche-nt` (niches dessinées mais hors de la vérité) | 48,7 | 9,5 | 95,2 % | 78,1 % | 0,956 | 85 % | 81 % |
| `s-sans-signes` (ni plaque, ni étiquette, ni puits) | 48,8 | 50,8 | 95,0 % | 80,1 % | 0,971 | 89 % | 92 % |
| `s-trait-v2` (trait de la version 2 : large, épais, foncé) | 83,9 | 7,0 | 91,5 % | 72,4 % | 0,934 | 93 % | 72 % |

**Le bruit** : les trois essais du profil `nexus` (deux graines d'entraînement, deux jeux de cartes) donnent 37,3, 38,9
et 41,9 états manqués pour 1000. Un écart de moins de 5 ne dit donc rien.

Ce que le tableau dit :

- **Un suiveur qui n'a jamais vu la vraie carte la lit presque aussi bien que celui qui a été entraîné dessus** : 39
  états manqués pour 1000 contre 33. En boucle sur les deux zones de validation (`trace.py --seed auto --reseed 3`),
  `s-base` couvre 99,5 % et 96,8 % du réseau annoté ; `v6-ft` 97,2 % et 98,6 %.
- **Ce qu'il voit « en trop » sur la vraie carte, ce sont des niches** : le même modèle entraîné sans niches
  (`s-sans-niches`) en voit 15 pour 1000, exactement comme `v6-ft`, contre 50 avec. L'annotation humaine ne trace pas
  les niches ; ce n'est pas une faute du modèle.
- **Le trait compte plus que tout le reste** : avec le trait de la deuxième version (galeries de 3,2 px au lieu de 2,2,
  murs épais et foncés), le modèle manque deux fois plus de galeries. Le réglage du profil sur les mesures de la vraie
  carte (`synth.py --measure`) était le bon investissement.
- **Comptent aussi** : les signes posés autour des galeries, et les niches **dans la vérité** (les dessiner sans les
  tracer apprend au modèle à ignorer les petites branches, y compris des vraies).
- **Ne comptent pas, à ce bruit près** : le grain des pixels, les virages arrondis ou francs, la forme des culs-de-sac,
  l'alignement du fond, les puits sur les galeries. La règle des galeries qui se frôlent (question d'Antoine) penche
  pour « les raccorder » (39 contre 44), sans que l'écart dépasse le bruit.
- **Mêler fausses cartes et vraie carte** (`m-base`) ne change rien sur la vraie carte et rend le modèle bien meilleur
  sur les fausses (F1 0,973 contre 0,936, carrefours 91 % contre 77 %) : plus robuste, pas meilleur là où il était
  déjà entraîné.

## Ce que ces essais ont changé dans le générateur

- La vérité est **coupée au bord de l'image** : ce qui est dessiné hors du cadre n'y est plus (les mesures comptaient à
  tort du réseau « manqué » hors de l'image).
- `niche.traced: false` dessine les niches sans les mettre dans la vérité (pour comparer les deux conventions).
- `background_align` et `align` (quadrillage) : le plan du fond suit les directions des galeries.
- Étiquettes : `angle` (texte penché) et `font_choice` (polices variées).
- `--set liste.+=…` ajoute un élément à une liste du profil (un signe de plus, par exemple).
