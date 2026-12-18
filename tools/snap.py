"""Accrochage : des points approximatifs (± 8 px) deviennent un tracé centré dans la galerie.

Pensé pour un annotateur dont le regard comprend la carte mais vise mal au pixel (un agent IA qui lit des tuiles
agrandies : écart médian 2 px, jusqu'à 7 px, pour des galeries de 3 px de large). L'annotateur donne l'intention —
« cette galerie passe par ici, ici et ici » — et ce module calcule la géométrie :

  1. lecture locale de l'image, à deux seuils de gris : les traits foncés (murs de galerie) et tous les traits
     (hachures, cercles de symbole compris) ; `étroit` = clair pris entre deux traits (il disparaît à l'ouverture
     morphologique) ; `axe` = squelette de l'étroit, le milieu des couloirs ;
  2. chaque point donné est ramené sur l'axe le plus proche (≤ `snap` px), sinon gardé tel quel et signalé ;
  3. entre deux points consécutifs, chemin de moindre coût : presque gratuit sur l'axe, cher dans le vide (hors
     galerie), très cher à travers un mur — il suit donc la galerie, et ne traverse un trait (flèche d'une étiquette,
     texte posé sur le réseau) que s'il n'y a pas d'autre moyen ;
  4. le chemin au pixel est simplifié (Douglas-Peucker) en une polyligne dont les sommets sont aux virages.

Rien ici n'est une vérité : le résultat se regarde (agent.py dessine chaque ajout) et chaque tronçon porte ses
mesures (`wall` = pixels de trait foncé traversés, `pale` = de trait pâle, `open` = pixels dans le vide, `soft` = pixels
dans un couloir bordé de traits pâles seulement, `snap` = déplacement des bouts).
"""
import math

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from skimage.graph import MCP_Geometric
from skimage.morphology import skeletonize

WALL_GRAY = 205        # gris < seuil = trait, quel qu'il soit (mur pâle ~170, hachure ~185, texte ~30 ; ligne de rue ~230 : non)
HARD_GRAY = 170        # gris < seuil = trait foncé : les murs des galeries le sont, les hachures et les cercles de symbole non
NARROW_R = 5           # rayon de l'ouverture : un vide clair plus étroit que ~2·R px est une « galerie »
# coût d'un pixel pour le chemin : l'axe d'un couloir bordé de traits foncés est presque gratuit ; l'axe d'un couloir
# bordé de traits pâles (cellule de hachure, entre-deux) coûte plus ; le vide coûte cher ; un trait foncé très cher
COST_AXIS, COST_AXIS_SOFT, COST_NARROW, COST_NARROW_SOFT, COST_OPEN, COST_PALE, COST_WALL = 1.0, 2.5, 3.0, 4.0, 6.0, 9.0, 40.0
THIN_HALF, THIN_BONUS = 2.5, 0.6   # au-delà de cette demi-largeur, l'axe coûte THIN_BONUS de plus par px
TUBE_R, TUBE_COST = 7.0, 3.0       # au-delà de TUBE_R px de la polyligne donnée, chaque px d'écart coûte TUBE_COST
END_LAMBDA = 3.0                   # choix d'un bout : 1 px d'écart au point donné vaut END_LAMBDA px de chemin sur l'axe
SOFT_SNAP = 3.0                    # accrochage : un axe pâle doit être plus près de SOFT_SNAP px qu'un axe foncé pour gagner


def disk(r):
    y, x = np.ogrid[-r:r + 1, -r:r + 1]
    return x * x + y * y <= r * r


class Raster:
    """Lecture d'une fenêtre de la carte. Coordonnées carte (x, y) ↔ indices (ligne, colonne) = (y − oy, x − ox)."""

    def __init__(self, img, bbox, margin=24, wall_gray=WALL_GRAY, hard_gray=HARD_GRAY, narrow_r=NARROW_R):
        W, H = img.size
        x0, y0, x1, y1 = bbox
        self.ox, self.oy = max(0, int(math.floor(x0)) - margin), max(0, int(math.floor(y0)) - margin)
        ex, ey = min(W, int(math.ceil(x1)) + margin), min(H, int(math.ceil(y1)) + margin)
        rgb = np.asarray(img.crop((self.ox, self.oy, ex, ey)).convert('RGB'), dtype=np.int16)
        self.gray = rgb.sum(2) // 3
        self.shape = self.gray.shape
        self.wall = self.gray < wall_gray                      # tout trait
        self.hard = self.gray < hard_gray                      # trait foncé
        d = disk(narrow_r)

        def corridors(wall):                                   # clair qui ne survit pas à une ouverture : pris entre deux traits
            light = ~wall
            return light & ~ndi.binary_opening(light, structure=d, border_value=1)
        self.narrow_soft = corridors(self.wall)
        self.narrow = corridors(self.hard) & ~self.wall        # couloir entre traits foncés, hors de tout trait
        self.axis = skeletonize(self.narrow)
        self.axis_soft = skeletonize(self.narrow_soft) & ~self.axis
        self.half = ndi.distance_transform_edt(~self.hard)     # demi-largeur : distance au trait foncé le plus proche
        thin = THIN_BONUS * np.clip(self.half - THIN_HALF, 0, None)
        cost = np.full(self.shape, COST_OPEN)
        cost[self.narrow_soft] = COST_NARROW_SOFT
        cost[self.axis_soft] = COST_AXIS_SOFT
        cost[self.narrow] = COST_NARROW
        cost[self.axis] = (COST_AXIS + thin)[self.axis]
        cost[self.wall] = COST_PALE
        cost[self.hard] = COST_WALL
        self.cost = cost
        self._regions = None

    def tube(self, pts):
        """Distance (px) de chaque pixel à la polyligne `pts` (points carte)."""
        yy, xx = np.mgrid[0:self.shape[0], 0:self.shape[1]]
        X, Y = xx + self.ox + 0.5, yy + self.oy + 0.5
        best = np.full(self.shape, np.inf)
        for (ax, ay), (bx, by) in zip(pts, pts[1:]) if len(pts) > 1 else [(pts[0], pts[0])]:
            vx, vy = bx - ax, by - ay; L2 = vx * vx + vy * vy
            t = np.clip(((X - ax) * vx + (Y - ay) * vy) / L2, 0, 1) if L2 else 0.0
            best = np.minimum(best, np.hypot(ax + t * vx - X, ay + t * vy - Y))
        return best

    def rc(self, x, y):
        r = min(self.shape[0] - 1, max(0, int(math.floor(y)) - self.oy))
        c = min(self.shape[1] - 1, max(0, int(math.floor(x)) - self.ox))
        return r, c

    def xy(self, r, c):
        return c + self.ox + 0.5, r + self.oy + 0.5

    def snap_point(self, x, y, radius=9):
        """Pixel d'axe proche de (x, y) à ≤ radius px : ((x', y'), déplacement) ou ((x, y), None) s'il n'y en a pas.
        Préférences : un couloir bordé de traits foncés plutôt que pâles, une galerie fine plutôt qu'un entre-deux large
        (l'autre ne gagne que s'il est nettement plus près)."""
        r, c = self.rc(x, y)
        r0, r1, c0, c1 = max(0, r - radius), min(self.shape[0], r + radius + 1), max(0, c - radius), min(self.shape[1], c + radius + 1)
        anyaxis = (self.axis | self.axis_soft)[r0:r1, c0:c1]
        rr, cc = np.nonzero(anyaxis)
        if not len(rr):
            return (x, y), None
        d = np.hypot(rr + r0 + self.oy + 0.5 - y, cc + c0 + self.ox + 0.5 - x)
        score = d + 1.5 * np.clip(self.half[rr + r0, cc + c0] - THIN_HALF, 0, None) + SOFT_SNAP * ~self.axis[rr + r0, cc + c0]
        score[d > radius] = np.inf
        i = int(score.argmin())
        if not np.isfinite(score[i]):
            return (x, y), None
        return self.xy(int(rr[i]) + r0, int(cc[i]) + c0), float(d[i])

    def guided_cost(self, guide, tube_r=None):
        r = TUBE_R if tube_r is None else tube_r
        return self.cost + TUBE_COST * np.clip(self.tube(guide) - r, 0, None) if guide is not None else self.cost

    def best_end(self, cost, src, raw, radius=9):
        """Bout du chemin : parmi les pixels d'axe à ≤ radius px du point donné `raw`, celui qui coûte le moins à joindre
        depuis `src` tout en restant près de `raw`. Le pixel d'axe le plus proche est souvent sur un éperon (cellule de
        hachure, niche) : le chemin y ferait un crochet ; ici le bout reste sur la galerie par laquelle on arrive."""
        r, c = self.rc(*raw)
        r0, r1, c0, c1 = max(0, r - radius), min(self.shape[0], r + radius + 1), max(0, c - radius), min(self.shape[1], c + radius + 1)
        rr, cc = np.nonzero((self.axis | self.axis_soft)[r0:r1, c0:c1])
        if not len(rr):
            return raw, None
        rr, cc = rr + r0, cc + c0
        d = np.hypot(rr + self.oy + 0.5 - raw[1], cc + self.ox + 0.5 - raw[0])
        cum, _ = MCP_Geometric(cost, fully_connected=True).find_costs([self.rc(*src)])
        score = cum[rr, cc] + END_LAMBDA * (d + SOFT_SNAP * ~self.axis[rr, cc])
        score[d > radius] = np.inf
        i = int(score.argmin())
        if not np.isfinite(score[i]):
            return raw, None
        return self.xy(int(rr[i]), int(cc[i])), float(d[i])

    def route(self, a, b, guide=None, cost=None):
        """Chemin de moindre coût de a à b (points carte) : liste de (x, y) au pixel, et ce qu'il a traversé.
        `guide` (polyligne approximative) : le chemin paie pour s'en écarter de plus de TUBE_R px."""
        cost = self.guided_cost(guide) if cost is None else cost
        m = MCP_Geometric(cost, fully_connected=True)
        m.find_costs([self.rc(*a)], [self.rc(*b)])
        idx = np.array(m.traceback(self.rc(*b)))
        at = lambda k: int(k[idx[:, 0], idx[:, 1]].sum())
        return [self.xy(int(r), int(c)) for r, c in idx], {'px': len(idx), 'wall': at(self.hard), 'pale': at(self.wall & ~self.hard),
                                                         'open': at(~self.narrow & ~self.narrow_soft & ~self.wall),
                                                         'soft': at(self.narrow_soft & ~self.narrow & ~self.wall)}

    def crossing(self, a, b):
        """Traits que le segment a→b franchit de part en part : il quitte une région claire, marche sur du sombre, et
        ressort dans une *autre* région claire. Frôler un mur (ressortir du même côté) ne compte pas. Renvoie le gris le
        plus sombre de chaque trait franchi : un trait pâle (hachure, cercle d'un symbole, lavis) croise souvent une
        galerie sans la fermer ; un trait foncé est un mur ou une lettre."""
        if self._regions is None:
            self._regions, _ = ndi.label(~self.wall, structure=np.ones((3, 3), int))
        n = max(2, int(math.dist(a, b) * 3))
        t = np.linspace(0, 1, n)
        rr = np.clip(np.floor(a[1] + (b[1] - a[1]) * t).astype(int) - self.oy, 0, self.shape[0] - 1)
        cc = np.clip(np.floor(a[0] + (b[0] - a[0]) * t).astype(int) - self.ox, 0, self.shape[1] - 1)
        lab = self._regions[rr, cc]; gray = self.gray[rr, cc]
        cur, crossed, dark, changes = 0, False, 255, []
        for v, gv in zip(lab.tolist(), gray.tolist()):
            if v == 0:
                crossed = cur != 0; dark = min(dark, gv)
            else:
                if crossed and v != cur:
                    changes.append(int(dark))
                cur, crossed, dark = v, False, 255
        return changes

    def debug_image(self, zoom=4):
        """Ce que le moteur voit : trait foncé noir, trait pâle gris, couloir foncé vert et son axe rouge, couloir pâle
        jaune et son axe orange, vide blanc."""
        h, w = self.shape
        im = np.full((h, w, 3), 255, np.uint8)
        im[self.narrow_soft] = (250, 240, 170)
        im[self.axis_soft] = (255, 150, 0)
        im[self.narrow] = (190, 235, 190)
        im[self.wall] = (175, 175, 175)
        im[self.hard] = (50, 50, 50)
        im[self.axis] = (230, 0, 0)
        return Image.fromarray(im).resize((w * zoom, h * zoom), Image.NEAREST)


def smooth(pts, k=2):
    """Moyenne glissante sur 2k+1 pixels (bouts conservés) : efface l'escalier du chemin au pixel, sans quoi chaque marche
    devient un « virage serré » pour l'oracle."""
    P = np.asarray(pts, float)
    if len(P) < 3:
        return [tuple(map(float, p)) for p in P]
    out = P.copy()
    for i in range(1, len(P) - 1):
        r = min(k, i, len(P) - 1 - i)
        out[i] = P[i - r:i + r + 1].mean(0)
    return [tuple(map(float, p)) for p in out]


def simplify(pts, tol=1.0):
    """Douglas-Peucker : garde les sommets dont l'écart à la corde dépasse tol px."""
    if len(pts) < 3:
        return list(pts)
    P = np.asarray(pts, float)
    keep = np.zeros(len(P), bool); keep[0] = keep[-1] = True
    stack = [(0, len(P) - 1)]
    while stack:
        i, j = stack.pop()
        if j <= i + 1:
            continue
        a, b = P[i], P[j]; v = b - a; L = math.hypot(*v)
        q = P[i + 1:j] - a
        d = np.abs(q[:, 0] * v[1] - q[:, 1] * v[0]) / L if L else np.hypot(q[:, 0], q[:, 1])
        k = int(d.argmax())
        if d[k] > tol:
            keep[i + 1 + k] = True
            stack += [(i, i + 1 + k), (i + 1 + k, j)]
    return [tuple(map(float, p)) for p in P[keep]]


def trace_path(img, waypoints, snap=9, margin=40, raster=None, fixed=(False, False), tube_r=None):
    """Points approximatifs → chemin au pixel centré dans la galerie.

    Le premier et le dernier point sont ramenés sur un axe proche (best_end), sauf ceux marqués `fixed` (un bout posé
    sur un tracé existant : il y reste) ; les points intermédiaires ne sont pas des passages obligés mais un guide : le
    chemin va du premier au dernier en restant dans un tube autour de la polyligne donnée. Renvoie {'pixels': [(x, y)…],
    'stats': {px, wall, pale, open, soft}, 'ends': [(x, y), (x, y)], 'snap': [d0, d1], 'off': écart de chaque point
    donné au chemin final}."""
    xs = [p[0] for p in waypoints]; ys = [p[1] for p in waypoints]
    R = raster or Raster(img, (min(xs), min(ys), max(xs), max(ys)), margin=margin)
    w0, w1, mid = tuple(waypoints[0]), tuple(waypoints[-1]), [tuple(p) for p in waypoints[1:-1]]
    cost = R.guided_cost([w0] + mid + [w1], tube_r)      # tube_r : rayon du tube (défaut TUBE_R ; plus serré pour un trait fiable)
    a0 = w0 if fixed[0] else R.snap_point(*w0, snap)[0]   # départ provisoire, pour choisir l'arrivée
    b, db = (w1, 0.0) if fixed[1] else R.best_end(cost, a0, w1, snap)
    a, da = (w0, 0.0) if fixed[0] else R.best_end(cost, b, w0, snap)     # puis le départ, vu de l'arrivée
    pixels, st = R.route(a, b, cost=cost)
    P = np.asarray(pixels)
    off = [float(np.hypot(P[:, 0] - x, P[:, 1] - y).min()) for x, y in waypoints]
    return {'pixels': pixels, 'stats': st, 'ends': [a, b], 'snap': [da, db], 'off': off}
