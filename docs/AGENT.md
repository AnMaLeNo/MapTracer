# Annotation par un agent IA (`tools/agent.py`)

L'app d'annotation est faite pour une personne : un clic au pixel, une vue qui suit le curseur. Ce document décrit
l'autre entrée du pipeline : un agent IA (Claude, dans une session Claude Code) qui annote lui-même, contrôle son travail,
et ne demande à l'humain que ce qu'il ne peut pas trancher. Il s'adresse d'abord à l'agent qui reprend le travail.

## Ce que l'agent sait faire, mesuré

Essai du 2026-12-18 sur la carte Nexus 2011, session `bench-ho2` : une zone de 540 × 330 px du holdout 2
(`3560,2500,4100,2830`, hachures et lavis bleu) annotée **sans voir l'annotation humaine**, puis comparée (`bench`).

| mesure | valeur |
|---|---|
| ce que l'agent retrouve de l'annotation humaine (couverture à 3 px) | 89,3 % (2 021 px de référence) |
| écart entre son tracé et celui de l'humain, là où ils coïncident | médiane 0,34 px, 9 points sur 10 à moins de 0,93 px |
| carrefours de l'humain retrouvés | 10 sur 17 |
| tracé de l'agent absent de l'annotation humaine | 1 379 px sur 3 142 |

Deux lectures. **La géométrie est réglée** : l'agent donne des points à 2–7 px près (mesuré : médiane 2 px, maximum
7 px en lisant une tuile ×4), le moteur d'accrochage les ramène au milieu de la galerie, et le résultat se superpose au
tracé humain à moins d'un pixel. **Le sens ne l'est pas tout seul** : les 1 379 px « en plus » suivent des galeries
dessinées que l'humain n'avait pas parcourues (cette zone n'est annotée que le long d'un itinéraire), mais seul l'humain
peut le confirmer ; les carrefours manquants sont de petites niches et des passages que l'humain a jugés fermés par un
gros tiret. Ce sont les cartes du lot `bench-ho2-1`.

Effet sur la mesure des modèles : le suivi de `v6-ft` sur cette zone a une précision de 62,8 % contre l'annotation
humaine seule, et de **94,0 % contre l'annotation humaine complétée par celle de l'agent**. Les « erreurs » du modèle
étaient surtout des galeries non annotées. À l'inverse, le modèle ne couvre que 84 % de ce que l'agent a tracé : le
reste, ce sont des exemples qui lui manquent.

## Principe

```
voir      view, next     une tuile agrandie, coordonnées carte en marge, une croix tous les 20 px
dire      path           des points approximatifs → un tracé centré dans la galerie, raccordé à l'existant
vérifier  (image), check, audit, bench
demander  flag, cards → app/review.html → review, marks
livrer    export         un fichier maptracer-zones/1, lu tel quel par oracle.py et trace.py
```

L'agent ne pose pas de points : il **désigne** une galerie par quelques points grossiers, dans l'ordre. `tools/snap.py`
lit l'image autour (traits foncés = murs, traits pâles = hachures et symboles, couloirs = clair pris entre deux
traits, axe = squelette du couloir) et cherche le chemin le moins coûteux du premier au dernier point, en restant dans
un tube de 7 px autour de la ligne donnée : presque gratuit sur l'axe d'un couloir à murs foncés, cher dans le vide,
très cher à travers un mur. Le chemin est lissé puis simplifié en polyligne.

Ce qui se raccorde tout seul : un bout donné à ≤ 6 px d'un tracé existant s'y pose exactement ; la partie d'un chemin
qui repasse sur un tracé existant n'est pas dupliquée ; un croisement crée un carrefour ; deux carrefours à moins de
5 px sont fusionnés ; un bout qui frôle un autre tracé sans trait foncé entre les deux y est relié ; un moignon de
moins de 6 px est retiré. `path` dit tout ce qu'il a fait.

## La boucle de travail

```bash
A="python3 tools/agent.py"
$A new sud-ouest --note "ce que couvre la session et pourquoi"
$A plan sud-ouest --bbox x0,y0,x1,y1          # découpe la zone en tuiles de 260×190 px qui se recouvrent
$A next sud-ouest                             # rend la prochaine tuile → lire l'image
```

Pour chaque tuile :

1. **Lire la tuile** rendue par `next`. Repérer chaque galerie (double trait, intérieur clair), d'où elle vient, où
   elle va, où elle en croise une autre. Dans le doute sur un détail, `view --bbox … --zoom 9`.
2. **Tracer** chaque galerie par 3 à 8 points lus sur la grille, d'un bout à l'autre, avec `--no-view` :
   `$A path sud-ouest 3820,2564 3850,2553 3880,2542 3910,2535`. Pour partir d'une galerie déjà tracée ou y arriver,
   donner le point dessus. `--end1` si le dernier point est un cul-de-sac.
3. **Regarder le résultat** : `$A view sud-ouest --bbox … --ids`, puis les passages courbes ou serrés à `--zoom 6` au
   moins : à ×4, un tracé qui longe la galerie à 3 px dans les hachures passe pour juste (c'est arrivé dans `bench-ho2`
   en (3705,2647), vu seulement sur la carte de validation à ×6). Un tracé qui zigzague, coupe à travers les
   hachures ou longe une galerie au lieu d'être dedans est faux : presque toujours un point donné trop loin (voir les
   avertissements de `path` : « écart des points donnés », « px dans un couloir bordé de traits pâles »). Corriger :
   `undo`, ou `rm --box x0,y0,x1,y1` puis retracer avec des points lus à un zoom plus fort.
4. `$A next sud-ouest --done N` quand la tuile est juste.

À la fin de la zone :

```bash
$A check sud-ouest --open        # défauts mesurables ; chaque bout ouvert est à prolonger, à fermer (end), ou à justifier
$A audit sud-ouest --model v6-ft # le modèle rejoue l'annotation : ses désaccords sont des endroits à revoir
$A flag sud-ouest 3926,2526 "question précise, à laquelle on répond par juste / faux"
$A cards sud-ouest --sample 12   # les questions + 12 fenêtres tirées au hasard → app/review.html
$A review sud-ouest              # réponses de l'humain, taux d'erreur avec son intervalle de confiance
$A marks sud-ouest --apply --render   # ses marques : appliquer ce qui est mécanique, regarder le reste
$A export sud-ouest              # → data/zones/…_agent_<date>.mapzones.json
```

Puis la suite habituelle : `oracle.py` (avec les projets et les autres zones), `train.py --init models/v6-ft/model.pt`,
`trace.py` sur les deux holdouts (voir `docs/GUIDE.md`).

Autres commandes : `end nN|x,y` (cul-de-sac ; `--open` pour rouvrir), `link a b`, `rm nN…` / `--edge a b` /
`--between a b` / `--box`, `undo [-n k]`, `retrace` (rejoue tous les chemins avec le moteur courant, après l'avoir
amélioré), `bench --ref <projet ou zones> --bbox …`, `status`. `view - --bbox …` rend la carte sans session.

## La validation humaine

La vision de l'agent est le maillon fragile ; l'humain en est le juge, mais son temps est compté. Quatre filets, du
moins cher au plus cher :

1. **L'agent se relit.** Chaque ajout est rendu en image ; un tracé hors galerie se voit.
2. **Les contrôles mesurables** (`check`) : trait foncé franchi, raccord manqué, carrefours collés. Un trait pâle
   franchi (hachure, cercle d'un symbole) n'est qu'un signalement : ils croisent souvent une galerie sans la fermer.
3. **Un autre lecteur** : le modèle (`audit`) et, là où elle existe, l'annotation humaine (`bench`). Quand le modèle et
   l'agent tracent indépendamment la même galerie, c'est un indice fort ; quand ils divergent, c'est un endroit à voir.
4. **L'humain**, sur un lot de cartes (`cards`) : les questions que l'agent se pose (`flag`), les désaccords avec une
   annotation de référence (`--bench out/agent/<session>/bench.json`), et des fenêtres **tirées au hasard** dans ce que
   l'agent a tracé. Ce tirage donne un taux d'erreur avec son intervalle de confiance : c'est lui qui dit si un lot
   entier peut entrer à l'entraînement sans que l'humain ait tout relu.

La page `http://<serveur>/app/review.html` montre une carte à la fois : un extrait de la carte où l'on se déplace et
zoome, le tracé de l'agent dessiné par-dessus, et un cadre pointillé qui dit sur quoi porte la question. L'humain répond
d'une touche (`J` tout est juste, `F` à corriger, `S` je ne sais pas) ou, mieux, **pose des marques** : dire que c'est
faux ne suffit pas à l'agent, il lui faut savoir quoi et où.

| outil | geste | ce que la marque affirme | ce que l'agent en fait (`marks --apply`) |
|---|---|---|---|
| Cul-de-sac `C` | appuyer au fond, glisser vers le côté par où la galerie arrive ; largeur réglable | la galerie s'arrête ici, elle vient du côté ouvert du U | coupe le tracé au fond du U et pose le cul-de-sac côté ouvert ; s'il n'y a pas de tracé, trace la petite galerie du fond jusqu'au tracé voisin côté ouvert |
| Ça continue `A` | glisser dans le sens où la galerie continue | il y a une galerie, elle continue par là | à tracer à l'œil |
| Carrefour `X` | un clic | plusieurs galeries se rejoignent ici | à raccorder à l'œil |
| Galerie manquante `G` | trait à main levée, d'un bout à l'autre | une galerie relie ces deux bouts | trace la galerie : le trait de l'humain sert de points donnés (respectée dès que le tracé relie les deux bouts) |
| Hors galerie `H` | passer sur le tracé magenta fautif | cette partie du tracé n'est pas sur une galerie | la retire |
| Passage fermé `M` | un trait en travers de la galerie | on ne passe pas | coupe le tracé là, cul-de-sac de chaque côté |
| Remarque `N` | un clic, puis du texte | une information sur cet endroit | rien : à lire |

Chaque marque porte une **confiance** (sûr, plutôt sûr, pas sûr) et un **commentaire**. `Espace` masque le tracé de
l'agent, `R` l'annotation de référence, `P` les marques posées ailleurs (autres cartes, autres lots : elles restent
visibles partout où elles tombent). Tout s'enregistre au fil de l'eau dans `<dossier des lots>/<lot>.review.json`, en
px carte ; le lot garde aussi le tracé de l'agent tel qu'il était quand la carte a été montrée (`graph`).

Les marques ne sont pas des commentaires sur un lot : ce sont des **faits sur la carte**, que toute session doit
respecter ensuite. `marks <session>` les confronte au tracé courant, tous lots confondus (`✓` respectée, `✗` à faire) ;
`--apply` fait ce qui est mécanique (les marques « pas sûr » sont laissées, sauf `--doubt` ; sur un dessin serré comme
un rond-point le résultat est à reprendre à la main : `rm --near`, `path --tube 3`, `link`) ; `--render` rend une image
par marque à faire ; `view --marks` les dessine sur une tuile (étiquettes `H<n>`). `check` signale chaque marque non
respectée et `export` refuse tant qu'il en reste. Là où l'humain a coupé ou retiré du tracé, plus aucun raccord
automatique ne s'applique.

Les images des cartes sont dans `<dossier des lots>/<lot>/` (non versionnées, régénérées par `cards`). Le dossier des
lots est `data/agent/reviews/` ; quand la page est servie par une installation de production, la variable
`MAPTRACER_REVIEWS` désigne le sien, et l'agent la règle de la même façon avant `cards`, `review` et `marks` (voir
« Running it as a service » dans le README). Un lot terminé se copie dans `data/agent/reviews/` du dépôt pour être
versionné avec la session.

Règle : une réponse de l'humain sur une **convention** (voir ci-dessous) s'écrit dans ce document, pour ne pas être
redemandée.

## Lire cette carte : la légende

Ce que l'agent croit savoir de la carte est écrit dans `data/legend/<carte>.legend.json` : pour chaque signe, ce
qu'il voit, ce qu'il en fait en annotant, d'où il le tient (légende imprimée, annotations existantes, marque d'Antoine,
hypothèse) et à quel point il en est sûr, avec un ou deux exemples pris sur la carte. C'est ce fichier qu'un agent lit
avant d'annoter, et qu'il corrige quand l'humain le reprend.

```bash
$A legend                                   # la liste, avec les réponses de l'humain sous chaque signe
$A legend --sheet out/agent/legende.png     # une planche d'images, à lire d'un coup d'œil
$A legend --cards legende-1                 # un lot de cartes à valider, une par exemple
```

État au 2026-12-18, après la validation du lot `legende-1` par Antoine (23 signes : 18 sûrs, 3 probables, 2 en doute) :

- **il n'y a que deux étages** (Antoine, sans en être tout à fait sûr) : la galerie ordinaire *est* l'« étage supérieur »
  de la légende imprimée ; le contour bleu est l'étage inférieur, à annoter plus tard comme un tracé **distinct**, pas
  prioritaire ;
- **le passage entre deux étages** (carré ou cercle barré d'une croix) est à **noter** quand on annotera l'étage
  inférieur : c'est lui qui distingue une galerie inférieure qui passe sous une autre d'une galerie qui lui est reliée ;
- **le petit tiret foncé sur un mur est une plaque indicative**, sans effet sur le tracé ; **le gros rectangle bleu
  foncé en travers d'une galerie est probablement un passage fermé** (Antoine le pense sans en être sûr : plus gros
  qu'une plaque, autre couleur, sans texte) : cul-de-sac devant ;
- **les petits traits bleu clair en épi = galerie inondée** (on y marche souvent quand même) : elle se trace ;
- **les masses noires dans une galerie = des piliers**, pas des murs : la galerie se trace en passant à côté ;
- **un trait noir courbe qui part d'un texte** est un trait de rappel, pas un mur (l'agent en a suivi un sur 50 px à
  côté de « escalier ») ; une niche est une petite galerie en cul-de-sac ;
- **les encarts d'agrandissement** sont laissés de côté, à annoter séparément plus tard ;
- **inconnu d'Antoine aussi** : le quadrillage (peut-être des bâtiments en surface), l'aplat et les taches bleu pâle.
  On ne trace pas dedans, c'est tout ce qu'il faut savoir pour l'instant ;
- **les traits gris très pâles du fond** sont bien le plan des rues en surface, à ignorer (lot `legende-2`) ;
- **un rond-point** se trace dans sa bande extérieure, pas contre le cercle noir : l'agent s'y était trompé de 5 px
  (le moteur d'accrochage préfère la bande étroite bordée de noir ; `path --tube 3` avec des points serrés). Reste à
  savoir si l'on entre à l'intérieur du cercle noir : Antoine y avait dessiné un petit anneau et des passages, puis a dit
  qu'il ne savait pas. Rien n'y est tracé, et ces dix marques sont écartées (`marks --waive`, `data/agent/marks-waived.json`).

Les marques d'Antoine sont approximatives, pas au pixel (il l'a précisé) : c'est prévu, `marks` juge avec de la marge
et le moteur d'accrochage recentre. Lui demander plus de précision seulement si une marque est ambiguë entre deux
galeries.

## Fichiers

```
tools/agent.py                 la ligne de commande
tools/snap.py                  le moteur d'accrochage (seuils et coûts en tête de fichier)
app/review.html                la page de validation ; server.py : /api/review
data/agent/<nom>.agent.json    une session : journal d'événements rejouable (maptracer-agent/1)
data/agent/reviews/*.json      les lots de cartes et les réponses de l'humain (maptracer-review/2)
data/legend/<carte>.legend.json  la légende telle que l'agent lit la carte (maptracer-legend/1)
deploy/maptracer.service       l'unité systemd de la production
out/agent/                     images rendues (non versionné)
```

Une session garde les points **donnés** par l'agent (`way`) à côté du tracé calculé (`runs`) : quand le moteur
s'améliore, `retrace` recalcule tout sans rien redemander à personne. Les raccords, fusions et retraits automatiques
sont marqués `auto` et recalculés eux aussi.

## Limites connues

- Une seule carte, un seul style de dessin : les seuils de gris de `snap.py` (205 et 170) sont réglés dessus.
- Les salles et galeries larges n'ont pas d'axe : le chemin y va droit (`path --raw` pour l'imposer), et deux
  annotateurs n'y passent pas au même endroit — une partie des 10,7 % de « non retrouvé » vient de là.
- Une galerie sous une étiquette n'est suivie que si le texte ne la bouche pas entièrement ; `path` le signale
  (« px de trait foncé traversés »).
- L'agent annote ce qu'il regarde : compter 2 à 4 images lues par tuile de 260 × 190 px. La carte entière fait
  environ 1 000 tuiles ; on annote là où le modèle échoue (mode Auto, `audit`), pas partout.
- La zone `bench-ho2` est dans le holdout 2 : son export sert à mesurer, pas à entraîner.
