# axe-v1 — pipeline « axe » (`tools/seg.py`), entraînée sur des fausses cartes seulement

Un U-Net sur ResNet-18 qui marque, pour chaque pixel, s'il est sur l'axe d'une galerie de l'étage supérieur ; le graphe
est tiré du squelette de ce coloriage. **Il n'a jamais vu la vraie carte** : toute sa vérité vient du générateur
(`tools/synth.py`). Détail de la méthode et des comparaisons : [`docs/LAB.md`](../../docs/LAB.md).

## Recette

384 fausses cartes de 1600 × 1200 px : 144 du profil `nexus` (graines 8000 à 8143), 144 de `nexus-bordure` (mêmes
graines), 48 au trait varié (profil `nexus` version 3, largeur 2,6 à 7 px, murs 1,2 à 2,3 px, gris 80 à 150, flou et
JPEG 4:2:0) et 48 aux culs-de-sac ronds ou carrés et aux murs clairs (profil d'essai `nexus-c1`). 20 000 pas, lots de
24 fenêtres de 256 px, quarts de tour et miroirs, gigue de luminosité, 30 % d'exemples légèrement floutés
(`--blur-aug`), axe appris sur 3 px de large. 52 minutes sur RTX 3080. Poids en demi-précision (27 Mo).

```bash
python3 tools/seg.py train <les quatre dossiers de cartes> -o out/axe-v1 --steps 20000 --blur-aug
python3 tools/seg.py predict models/axe-v1/model.pt maps/nexus_alkhemia_2011.jpg -o out/carte      # toute la carte : 8 s
```

## Résultats (à 3 px près)

| | rappel | précision | carrefours |
|---|---|---|---|
| vraie carte, zone annotée presque entièrement (`3560,2500,4100,2830`, 3 643 px) | **96,4 %** | **93,2 %** | 20 / 21 retrouvés, 19 en plus dont 16 départs de niche |
| vraie carte, un paragraphe de texte où il n'y a rien à suivre | — | 78 px tracés à tort (1 863 px avec le profil de la veille) | |
| fausses cartes mises de côté, trois dessins différents | 99,99 % | 99,98 % et plus | |

Sur la même zone de la vraie carte, le suiveur `v6-ft` (entraîné sur la vraie carte) en boucle : rappel 90,2 %,
précision 91,6 %, 18 carrefours sur 21, 8 en plus.

Le même entraînement refait avec un autre tirage : rappel 96,2 %, précision 92,2 %, 21 carrefours sur 21, 88 px dans la
zone de texte. Le résultat tient, à un point de précision près.

## Limites

- La mesure sur la vraie carte ne porte que sur une zone de 540 × 330 px, la seule annotée presque entièrement. Ailleurs
  on ne juge qu'à l'œil ; le lot de cartes `axe-1` de la page de validation sert à faire juger des fenêtres au hasard.
- Les **encarts** (salles redessinées à plus grande échelle, larges couloirs gris) ne sont pas tracés correctement : le
  générateur n'en dessine pas. De même le titre, le cadre, la rose des vents.
- Les niches sont tracées comme de petites branches. C'est le choix du générateur (les dessiner sans les tracer fait
  rater de vraies branches, voir `docs/LAB.md`) ; `to_graph(prune=…)` peut les retirer.
- Pas encore de raccord des petites coupures du graphe (sous une plaque, un signe).
