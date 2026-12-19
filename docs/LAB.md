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

RESULTATS_AXE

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

RESULTATS_BANC

## Ce que ces essais ont changé dans le générateur

- La vérité est **coupée au bord de l'image** : ce qui est dessiné hors du cadre n'y est plus (les mesures comptaient à
  tort du réseau « manqué » hors de l'image).
- `niche.traced: false` dessine les niches sans les mettre dans la vérité (pour comparer les deux conventions).
- `background_align` et `align` (quadrillage) : le plan du fond suit les directions des galeries.
- Étiquettes : `angle` (texte penché) et `font_choice` (polices variées).
- `--set liste.+=…` ajoute un élément à une liste du profil (un signe de plus, par exemple).
