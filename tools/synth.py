#!/usr/bin/env python3
"""Fausse carte de galeries, dessinée par programme dans le style de la carte Nexus, avec sa vérité exacte.

Sur une vraie carte, la « vérité » est une annotation : incomplète, approximative, et muette sur la cause d'une erreur.
Ici le programme sait tout ce qu'il a dessiné : chaque galerie, carrefour et cul-de-sac au dixième de pixel, mais aussi
chaque plaque, étiquette, trait de rappel, passage fermé, puits, galerie de l'étage inférieur, quadrillage… On peut donc
mesurer un modèle ou un annotateur de façon chirurgicale (tools/synth_eval.py) : non seulement « il manque 12 % du
réseau », mais « 7 arrêts devant une étiquette posée sur la galerie, 3 traits de rappel suivis comme des galeries ».

Les signes viennent de la légende validée par Antoine (data/legend/nexus_alkhemia_2011.legend.json) :
galerie à double trait foncé, carrefour, rond-point (anneau dans la bande extérieure), niche (petite galerie en
cul-de-sac), étage inférieur en contour bleu (parfois inondé : épis bleu clair), passage entre deux étages (carré barré),
puits, plaque indicative et son étiquette reliée par un trait de rappel, gros rectangle bleu foncé (passage fermé),
quadrillage, aplats et taches bleu pâle, semis de points et front de taille, traits pâles de la surface.

    python3 tools/synth.py out/synth --seed 1 --size 1600x1200          # → synth-001.jpg, .mapzones.json, .truth.json

Le fichier .mapzones.json est la vérité de l'étage supérieur, lu tel quel par oracle.py, trace.py et agent.py.
"""
import argparse, json, math, os, random, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from PIL import Image, ImageDraw, ImageFilter, ImageFont

S = 4                                    # sur-échantillonnage du dessin (réduit ensuite : traits adoucis comme un scan)
NAVY = (22, 28, 58)
FONTS = ['/usr/share/fonts/truetype/liberation/LiberationSansNarrow-Bold.ttf',
         '/usr/share/fonts/truetype/dejavu/DejaVuSansCondensed-Bold.ttf', '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf']
NAMES = ['rue', 'avenue', 'allée', 'chemin', 'boulevard', 'impasse', 'passage', 'carrefour']
WORDS = ['du midi', 'de l\'est', 'des morts', 'saint jacques', 'de montrouge', 'du couchant', 'dareau', 'de la tombe',
         'du puits', 'des carriers', 'de gentilly', 'du levant', 'boulard', 'lalande', 'daguerre', 'du nord', 'humboldt',
         'de la santé', 'sarrette', 'des piliers', 'du champ', 'neuve', 'basse', 'de sceaux', 'cassini', 'leclerc']
PLACES = ['SALLE Z', 'LE CELLIER', 'CABINET', 'LA PLAGE', 'ABRI', 'GALERIE DES PROMOS', 'LE BUNKER', 'OSSUAIRE', 'LA FORGE']


def font(size):
    for p in FONTS:
        if os.path.isfile(p):
            return ImageFont.truetype(p, int(size))
    return ImageFont.load_default()


def seg_inter(p, q, a, b):
    d1, d2 = (q[0] - p[0], q[1] - p[1]), (b[0] - a[0], b[1] - a[1])
    den = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(den) < 1e-9:
        return None
    t = ((a[0] - p[0]) * d2[1] - (a[1] - p[1]) * d2[0]) / den
    u = ((a[0] - p[0]) * d1[1] - (a[1] - p[1]) * d1[0]) / den
    return (t, u) if 0 <= t <= 1 and 0 <= u <= 1 else None


class Net:
    """Un réseau : nœuds {id: [x, y]}, arêtes {(a, b): attributs}."""

    def __init__(self):
        self.xy, self.e, self.n = {}, {}, 0
        self.kind = {}                    # nœud → 'end' (cul-de-sac voulu) ; les autres se déduisent du degré
        self.open = set()                 # bouts qui sortent de la carte

    def node(self, x, y):
        self.n += 1; self.xy[self.n] = [float(x), float(y)]
        return self.n

    def edge(self, a, b, **at):
        if a != b:
            self.e[(min(a, b), max(a, b))] = at

    def adj(self):
        A = {n: set() for n in self.xy}
        for a, b in self.e:
            A[a].add(b); A[b].add(a)
        return A

    def split(self, a, b, t):
        """Coupe l'arête a-b à la fraction t (depuis a) ; renvoie le nouveau nœud."""
        k = (min(a, b), max(a, b)); at = self.e.pop(k)
        (ax, ay), (bx, by) = self.xy[a], self.xy[b]
        m = self.node(ax + (bx - ax) * t, ay + (by - ay) * t)
        self.edge(a, m, **at); self.edge(m, b, **at)
        return m

    def length(self, a, b):
        return math.dist(self.xy[a], self.xy[b])

    def to_dict(self, extra=lambda n: {}):
        A = self.adj()
        return {'nodes': [{'id': n, 'x': round(p[0], 2), 'y': round(p[1], 2),
                           'kind': 'intersection' if len(A[n]) >= 3 else ('end' if len(A[n]) == 1 and n not in self.open else 'normal'),
                           'open': n in self.open} | extra(n) for n, p in self.xy.items() if A[n]],
                'edges': [[a, b] for a, b in self.e]}


def streets(rng, W, H):
    """Tracé de rues : deux directions dominantes à peu près perpendiculaires et quelques diagonales, chacune coupée à
    une longueur au hasard. Une rue qui créerait un carrefour trop près d'un autre, ou trop en biais, est refusée."""
    th = rng.uniform(0, math.pi)
    cand = []
    for k, base in enumerate((th, th + math.pi / 2 + rng.uniform(-0.25, 0.25))):
        off = -max(W, H)
        while off < max(W, H):
            off += rng.uniform(70, 150)
            cand.append((base + rng.gauss(0, 0.03), off, k))
    for _ in range(4):
        cand.append((rng.uniform(0, math.pi), rng.uniform(-max(W, H) / 2, max(W, H) / 2), 2))
    rng.shuffle(cand)
    out, nodes = [], []
    for ang, off, k in cand:
        d, n = (math.cos(ang), math.sin(ang)), (-math.sin(ang), math.cos(ang))
        c = (W / 2 + n[0] * off, H / 2 + n[1] * off)
        ts = []                                         # la droite coupée au cadre élargi
        for t in range(-2 * max(W, H), 2 * max(W, H), 4):
            x, y = c[0] + d[0] * t, c[1] + d[1] * t
            if -30 <= x <= W + 30 and -30 <= y <= H + 30:
                ts.append(t)
        if len(ts) < 60:
            continue
        t0, t1 = ts[0], ts[-1]
        if rng.random() < 0.6:                          # la plupart ne traversent pas toute la carte
            L = rng.uniform(180, (t1 - t0) * 0.8)
            t0 = rng.uniform(t0, t1 - L); t1 = t0 + L
        p, q = (c[0] + d[0] * t0, c[1] + d[1] * t0), (c[0] + d[0] * t1, c[1] + d[1] * t1)
        hits, ok = [], True
        for (a, b, _) in out:
            r = seg_inter(p, q, a, b)
            if r:
                x, y = p[0] + (q[0] - p[0]) * r[0], p[1] + (q[1] - p[1]) * r[0]
                da = math.atan2(b[1] - a[1], b[0] - a[0]) - ang
                if abs(math.sin(da)) < 0.45 or any(math.dist((x, y), m) < 26 for m in nodes + hits):
                    ok = False; break
                hits.append((x, y))
        if ok and all(math.dist(e, m) > 22 for e in (p, q) for m in nodes):
            out.append((p, q, k)); nodes += hits + [p, q]
    return out


def build_upper(rng, W, H):
    g = Net()
    st = streets(rng, W, H)
    style = []
    for p, q, k in st:
        w = rng.choices([3.0, 5.0, 8.0], [0.72, 0.2, 0.08])[0]
        style.append({'w': w, 'wall': rng.uniform(1.6, 2.2), 'gray': rng.randint(105, 168)})
    cuts = [[0.0, 1.0] for _ in st]
    for i in range(len(st)):
        for j in range(i + 1, len(st)):
            r = seg_inter(st[i][0], st[i][1], st[j][0], st[j][1])
            if r:
                cuts[i].append(r[0]); cuts[j].append(r[1])
    at_xy = {}

    def nid(x, y):
        k = (round(x, 1), round(y, 1))
        if k not in at_xy:
            at_xy[k] = g.node(x, y)
        return at_xy[k]
    for (p, q, _), ts, sty in zip(st, cuts, style):
        ts = sorted(set(ts))
        ids = [nid(p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t) for t in ts]
        for a, b in zip(ids, ids[1:]):
            g.edge(a, b, **sty)
    A = g.adj()
    for n in list(g.xy):                                # bouts de rue : coupés court, retirés, ou sortant de la carte
        if len(A[n]) == 1:
            x, y = g.xy[n]; m = next(iter(A[n]))
            if not (8 < x < W - 8 and 8 < y < H - 8):
                g.open.add(n); continue
            L = g.length(n, m)
            if len(A[m]) >= 3 and rng.random() < 0.35:
                del g.e[(min(n, m), max(n, m))]; continue
            keep = min(L, rng.uniform(18, 90))
            mx, my = g.xy[m]
            g.xy[n] = [mx + (x - mx) * keep / L, my + (y - my) * keep / L]
    for k in list(g.e):                                 # quelques tronçons retirés : culs-de-sac et îlots irréguliers
        if rng.random() < 0.1 and g.length(*k) > 40:
            del g.e[k]
    A = g.adj()
    comp, best = {}, []                                 # on garde la plus grande composante
    for s in g.xy:
        if s in comp or not A[s]:
            continue
        stack, c = [s], []
        comp[s] = s
        while stack:
            u = stack.pop(); c.append(u)
            for w_ in A[u]:
                if w_ not in comp:
                    comp[w_] = s; stack.append(w_)
        if len(c) > len(best):
            best = c
    keep = set(best)
    g.e = {k: v for k, v in g.e.items() if k[0] in keep}
    g.open &= keep
    return g


def add_roundabouts(rng, g, W, H, objects, n_max=2, R=19.5):
    A = g.adj()
    cands = [n for n in g.xy if len(A[n]) >= 3 and all(g.length(n, m) > 55 for m in A[n])
             and 60 < g.xy[n][0] < W - 60 and 60 < g.xy[n][1] < H - 60 and all(g.e[(min(n, m), max(n, m))]['w'] <= 5 for m in A[n])]
    rng.shuffle(cands)
    done = []
    for c in cands:
        if len(done) >= n_max or any(math.dist(g.xy[c], g.xy[d]) < 120 for d in done):
            continue
        A = g.adj()                                     # le rond-point précédent a changé les arêtes
        if len(A[c]) < 3:
            continue
        cx, cy = g.xy[c]
        ring = []
        for m in list(A[c]):
            at = g.e.pop((min(c, m), max(c, m)))
            ang = math.atan2(g.xy[m][1] - cy, g.xy[m][0] - cx)
            r = g.node(cx + R * math.cos(ang), cy + R * math.sin(ang))
            g.edge(m, r, **at); ring.append((ang, r))
        for k in range(18):                             # l'anneau : un point tous les 20°, plus les arrivées des galeries
            ang = -math.pi + k * math.radians(20)
            if all(abs((ang - a + math.pi) % (2 * math.pi) - math.pi) > math.radians(9) for a, _ in ring):
                ring.append((ang, g.node(cx + R * math.cos(ang), cy + R * math.sin(ang))))
        ring.sort()
        for (_, a), (_, b) in zip(ring, ring[1:] + ring[:1]):
            g.edge(a, b, w=3.0, wall=1.7, gray=150, ring=True)
        done.append(c)
        objects.append({'type': 'rond-point', 'xy': [round(cx, 1), round(cy, 1)], 'r': R})
    return done


def add_niches(rng, g, objects):
    total = sum(g.length(*k) for k in g.e)
    for _ in range(int(total / 170)):
        k = rng.choice([k for k, at in g.e.items() if at['w'] <= 3 and not at.get('ring') and not at.get('niche') and g.length(*k) > 30])
        a, b = k
        at = dict(g.e[k])
        L = g.length(a, b)
        m = g.split(a, b, rng.uniform(10, L - 10) / L)
        (ax, ay), (bx, by) = g.xy[a], g.xy[b]
        nx, ny = -(by - ay) / L, (bx - ax) / L
        s = rng.choice((-1, 1)); depth = rng.uniform(5.5, 8.5)
        e = g.node(g.xy[m][0] + s * nx * depth, g.xy[m][1] + s * ny * depth)
        g.edge(m, e, w=3.0, wall=at['wall'], gray=at['gray'], niche=True)
        objects.append({'type': 'niche', 'xy': [round(v, 1) for v in g.xy[e]]})


def add_closures(rng, g, objects, n=4):
    ks = [k for k, at in g.e.items() if not at.get('ring') and not at.get('niche') and g.length(*k) > 70]
    rng.shuffle(ks)
    for a, b in ks[:n]:
        at = g.e.pop((a, b)); L = g.length(a, b)
        t = rng.uniform(0.35, 0.65)
        (ax, ay), (bx, by) = g.xy[a], g.xy[b]
        ux, uy = (bx - ax) / L, (by - ay) / L
        px, py = ax + (bx - ax) * t, ay + (by - ay) * t
        e1, e2 = g.node(px - ux * 2.5, py - uy * 2.5), g.node(px + ux * 2.5, py + uy * 2.5)
        g.edge(a, e1, **at); g.edge(e2, b, **at)
        objects.append({'type': 'passage fermé', 'xy': [round(px, 1), round(py, 1)], 'dir': [round(ux, 3), round(uy, 3)],
                        'w': at['w'], 'wall': at['wall'], 'gray': at['gray']})


def wobble(rng, g):
    """Une galerie n'est pas tirée à la règle : points intermédiaires légèrement décalés."""
    for (a, b) in list(g.e):
        at = g.e[(a, b)]
        L = g.length(a, b)
        if at.get('ring') or at.get('niche') or L < 50:
            continue
        del g.e[(a, b)]
        (ax, ay), (bx, by) = g.xy[a], g.xy[b]
        nx, ny = -(by - ay) / L, (bx - ax) / L
        k = int(L / 38); prev = a
        for i in range(1, k + 1):
            t = i / (k + 1); o = rng.gauss(0, 1.1)
            m = g.node(ax + (bx - ax) * t + nx * o, ay + (by - ay) * t + ny * o)
            g.edge(prev, m, **at); prev = m
        g.edge(prev, b, **at)


def build_lower(rng, W, H):
    """Étage inférieur : quelques galeries sinueuses, sans rapport avec le tracé des rues."""
    g = Net()
    for _ in range(rng.randint(2, 4)):
        x, y = rng.uniform(80, W - 80), rng.uniform(80, H - 80)
        h = rng.uniform(0, 2 * math.pi)
        prev = g.node(x, y); flooded = rng.random() < 0.4
        for _ in range(rng.randint(12, 34)):
            h += rng.gauss(0, 0.28)
            x, y = x + 22 * math.cos(h), y + 22 * math.sin(h)
            if not (20 < x < W - 20 and 20 < y < H - 20):
                break
            n = g.node(x, y); g.edge(prev, n, w=4.0, flooded=flooded); prev = n
    return g


# ---- dessin ------------------------------------------------------------------------------------------------------------
def P(p):
    return (p[0] * S, p[1] * S)


def blob(rng, cx, cy, r, k=14, rough=0.35):
    pts = []
    for i in range(k):
        a = 2 * math.pi * i / k
        rr = r * (1 + rng.uniform(-rough, rough))
        pts.append((cx + rr * math.cos(a), cy + rr * math.sin(a)))
    return pts


def in_poly(p, poly):
    x, y = p; inside = False
    for (x1, y1), (x2, y2) in zip(poly, poly[1:] + poly[:1]):
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            inside = not inside
    return inside


def draw_net(dr, g, outline, fill, extra=0.0):
    """Double trait : d'abord toutes les galeries en trait épais couleur mur, puis en trait clair par-dessus. Les
    carrefours s'ouvrent tout seuls, les culs-de-sac se ferment d'un demi-cercle."""
    A = g.adj()
    for (a, b), at in g.e.items():
        wd = (at['w'] + 2 * at.get('wall', 1.3) + extra) * S
        c = outline(at)
        dr.line([P(g.xy[a]), P(g.xy[b])], fill=c, width=int(round(wd)))
        for n in (a, b):
            x, y = P(g.xy[n]); r = wd / 2
            dr.ellipse([x - r, y - r, x + r, y + r], fill=c)
    for (a, b), at in g.e.items():
        wd = at['w'] * S
        c = fill(at)
        pa, pb = g.xy[a], g.xy[b]
        for n, o in ((a, b), (b, a)):                    # une galerie qui sort de la carte reste ouverte au bord
            if n in g.open:
                L = g.length(a, b) or 1
                ext = [g.xy[n][0] + (g.xy[n][0] - g.xy[o][0]) / L * 30, g.xy[n][1] + (g.xy[n][1] - g.xy[o][1]) / L * 30]
                dr.line([P(g.xy[n]), P(ext)], fill=c, width=int(round(wd)))
        dr.line([P(pa), P(pb)], fill=c, width=int(round(wd)))
        for n in (a, b):
            x, y = P(g.xy[n]); r = wd / 2
            dr.ellipse([x - r, y - r, x + r, y + r], fill=c)


def rect(dr, c, d, length, thick, fill, outline=None, ow=0):
    """Rectangle centré en c, long de `length` dans la direction d, épais de `thick`."""
    n = (-d[1], d[0]); hl, ht = length / 2, thick / 2
    pts = [(c[0] + d[0] * a * hl + n[0] * b * ht, c[1] + d[1] * a * hl + n[1] * b * ht) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    dr.polygon([P(p) for p in pts], fill=fill, outline=outline, width=int(ow * S) if outline else 0)


def circle(dr, c, r, color, width):
    x, y = P(c)
    dr.ellipse([x - r * S, y - r * S, x + r * S, y + r * S], outline=color, width=max(1, int(round(width * S))))


def generate(seed, W, H):
    rng = random.Random(seed)
    objects = []
    up = build_upper(rng, W, H)
    add_roundabouts(rng, up, W, H, objects)
    add_closures(rng, up, objects)
    wobble(rng, up)
    add_niches(rng, up, objects)
    low = build_lower(rng, W, H)

    im = Image.new('RGB', (W * S, H * S), (255, 255, 255))
    dr = ImageDraw.Draw(im)

    # 1. le fond : plan de surface en filigrane
    th = rng.uniform(0, math.pi)
    for _ in range(rng.randint(26, 40)):
        a = th + rng.choice((0, math.pi / 2)) + rng.gauss(0, 0.05)
        cx, cy = rng.uniform(0, W), rng.uniform(0, H); L = rng.uniform(150, 900)
        p, q = (cx - math.cos(a) * L / 2, cy - math.sin(a) * L / 2), (cx + math.cos(a) * L / 2, cy + math.sin(a) * L / 2)
        g_ = rng.randint(222, 236)
        dr.line([P(p), P(q)], fill=(g_, g_, g_), width=int(1.3 * S))
        objects.append({'type': 'surface', 'pts': [[round(v, 1) for v in p], [round(v, 1) for v in q]]})
    for _ in range(rng.randint(20, 40)):                 # îlots et bâtiments
        cx, cy = rng.uniform(0, W), rng.uniform(0, H); a = th + rng.gauss(0, 0.05)
        d = (math.cos(a), math.sin(a))
        rect(dr, (cx, cy), d, rng.uniform(20, 90), rng.uniform(15, 60), None, outline=(230, 230, 230), ow=1.2)
    # 2. aplats et taches bleu pâle
    for _ in range(rng.randint(3, 6)):
        poly = blob(rng, rng.uniform(0, W), rng.uniform(0, H), rng.uniform(40, 130))
        dr.polygon([P(p) for p in poly], fill=(224, 238, 245))
        objects.append({'type': 'aplat bleu', 'poly': [[round(v) for v in p] for p in poly]})
    for _ in range(rng.randint(40, 80)):
        poly = blob(rng, rng.uniform(0, W), rng.uniform(0, H), rng.uniform(3, 9), k=8)
        dr.polygon([P(p) for p in poly], fill=(214, 232, 242), outline=(196, 214, 226))
    # 3. quadrillage
    for _ in range(rng.randint(2, 4)):
        poly = blob(rng, rng.uniform(100, W - 100), rng.uniform(100, H - 100), rng.uniform(90, 220), k=10, rough=0.3)
        mask = Image.new('L', im.size, 0)
        ImageDraw.Draw(mask).polygon([P(p) for p in poly], fill=255)
        hat = Image.new('RGB', im.size, (255, 255, 255)); hd = ImageDraw.Draw(hat)
        a = rng.uniform(0, math.pi / 2); step = rng.uniform(4.6, 5.6)
        xs = [p[0] for p in poly]; ys = [p[1] for p in poly]
        c = ((min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2); R = max(max(xs) - min(xs), max(ys) - min(ys))
        for ang in (a, a + math.pi / 2):
            d, n = (math.cos(ang), math.sin(ang)), (-math.sin(ang), math.cos(ang))
            o = -R
            while o < R:
                hd.line([P((c[0] + n[0] * o - d[0] * R, c[1] + n[1] * o - d[1] * R)), P((c[0] + n[0] * o + d[0] * R, c[1] + n[1] * o + d[1] * R))],
                        fill=(186, 186, 186), width=int(0.9 * S))
                o += step
        im.paste(hat, (0, 0), mask)
        dr = ImageDraw.Draw(im)
        dr.line([P(p) for p in poly + poly[:1]], fill=(170, 170, 170), width=int(1.0 * S))
        objects.append({'type': 'quadrillage', 'poly': [[round(v) for v in p] for p in poly]})
    # 4. masse calcaire : semis de points derrière un front de taille
    side = rng.choice(('l', 'r'))
    front, o, v = [], 0.0, 0.0                           # un bord sinueux : marche au hasard lissée
    for y in range(-20, H + 30, 6):
        v = 0.9 * v + rng.gauss(0, 0.55); o = max(-45, min(45, o + v))
        front.append((W * (0.1 if side == 'l' else 0.9) + o, y))
    for _ in range(int(W * H / 9000)):
        x = rng.uniform(0, W * 0.1) if side == 'l' else rng.uniform(W * 0.9, W)
        y = rng.uniform(0, H)
        if rng.random() < 0.5:
            dr.ellipse([x * S - 3.5, y * S - 3.5, x * S + 3.5, y * S + 3.5], fill=(90, 90, 90))
    dr.line([P(p) for p in front], fill=(18, 22, 48), width=int(2.6 * S), joint='curve')
    objects.append({'type': 'front de taille', 'pts': [[round(v_, 1) for v_ in p] for p in front[::3]]})

    # 5. étage inférieur (dessous), parfois inondé
    draw_net(dr, low, lambda at: (104, 136, 176), lambda at: (232, 241, 248))
    for (a, b), at in low.e.items():
        if at.get('flooded') and rng.random() < 0.7:
            (ax, ay), (bx, by) = low.xy[a], low.xy[b]; L = low.length(a, b)
            ux, uy = (bx - ax) / L, (by - ay) / L
            for t in (0.25, 0.75):
                for s in (-1, 1):
                    px, py = ax + (bx - ax) * t, ay + (by - ay) * t
                    ex, ey = px + (ux * 0.5 + s * -uy) * 6.5, py + (uy * 0.5 + s * ux) * 6.5
                    dr.line([P((px, py)), P((ex, ey))], fill=(120, 196, 228), width=int(1.6 * S))
    # 6. étage supérieur
    draw_net(dr, up, lambda at: (at['gray'],) * 3, lambda at: (255, 255, 255))
    # 7. passages fermés : la galerie est barrée, un gros rectangle bleu foncé posé dessus
    for o in objects:
        if o['type'] == 'passage fermé':
            n = (-o['dir'][1], o['dir'][0]); full = o['w'] + 2 * o['wall']
            rect(dr, o['xy'], n, full, 5.0, (o['gray'],) * 3)
            rect(dr, o['xy'], n, full + 3.5, 3.6, (26, 52, 170), outline=(10, 12, 30), ow=0.8)
    # 8. ronds-points : le cercle noir et le motif du centre
    for o in objects:
        if o['type'] == 'rond-point':
            circle(dr, o['xy'], 16.6, (150, 150, 150), 1.2); circle(dr, o['xy'], 11.2, (12, 12, 16), 2.2)
            circle(dr, o['xy'], 8.0, (190, 190, 190), 0.9); circle(dr, o['xy'], 3.6, (175, 175, 175), 1.0)
    # 9. passages entre deux étages : un carré barré, posé sur la galerie supérieure là où l'inférieure passe dessous
    cross = []
    for (a, b) in up.e:
        for (c, d) in low.e:
            r = seg_inter(up.xy[a], up.xy[b], low.xy[c], low.xy[d])
            if r:
                cross.append((up.xy[a][0] + (up.xy[b][0] - up.xy[a][0]) * r[0], up.xy[a][1] + (up.xy[b][1] - up.xy[a][1]) * r[0], a, b))
    for x, y, a, b in cross:
        linked = rng.random() < 0.4
        objects.append({'type': 'croisement des étages', 'xy': [round(x, 1), round(y, 1)], 'relié': linked})
        if linked:
            L = up.length(a, b) or 1; d = ((up.xy[b][0] - up.xy[a][0]) / L, (up.xy[b][1] - up.xy[a][1]) / L)
            rect(dr, (x, y), d, 11, 11, (255, 255, 255), outline=(10, 10, 14), ow=1.7)
            n = (-d[1], d[0])
            for s in (-1, 1):
                dr.line([P((x - d[0] * 5.5 - s * n[0] * 5.5, y - d[1] * 5.5 - s * n[1] * 5.5)), P((x + d[0] * 5.5 + s * n[0] * 5.5, y + d[1] * 5.5 + s * n[1] * 5.5))],
                        fill=(10, 10, 14), width=int(1.4 * S))
            objects.append({'type': 'passage entre étages', 'xy': [round(x, 1), round(y, 1)]})
    # 10. puits : au bout de certains culs-de-sac, ou à côté d'une galerie
    A = up.adj()
    for n in [n for n in up.xy if len(A[n]) == 1 and n not in up.open]:
        m = next(iter(A[n]))
        if up.e[(min(n, m), max(n, m))].get('niche') or rng.random() > 0.3:
            continue
        L = up.length(n, m) or 1
        c = (up.xy[n][0] + (up.xy[n][0] - up.xy[m][0]) / L * 10.5, up.xy[n][1] + (up.xy[n][1] - up.xy[m][1]) / L * 10.5)
        kind = rng.choice(('sans échelons', 'ancien', 'à échelons'))
        if kind == 'sans échelons':
            circle(dr, c, 7.0, (10, 10, 14), 1.9); circle(dr, c, 3.6, (10, 10, 14), 1.3)
        elif kind == 'ancien':
            circle(dr, c, 6.5, (150, 185, 210), 1.6)
        else:
            circle(dr, c, 7.0, (10, 10, 14), 2.6); circle(dr, c, 2.8, (10, 10, 14), 1.1)
            for a in range(4):
                an = math.pi / 4 + a * math.pi / 2
                dr.line([P((c[0] + 4.2 * math.cos(an), c[1] + 4.2 * math.sin(an))), P((c[0] + 8.4 * math.cos(an), c[1] + 8.4 * math.sin(an)))], fill=(255, 255, 255), width=int(1.3 * S))
        objects.append({'type': 'puits', 'sorte': kind, 'xy': [round(v, 1) for v in c], 'r': 7.0})
    # 11. plaques indicatives, étiquettes et traits de rappel
    ks = [k for k, at in up.e.items() if not at.get('ring') and not at.get('niche') and up.length(*k) > 18]
    total = sum(up.length(*k) for k in up.e)
    boxes = []
    for _ in range(int(total / 190)):
        a, b = rng.choice(ks); at = up.e[(a, b)]
        L = up.length(a, b); t = rng.uniform(0.2, 0.8)
        (ax, ay), (bx, by) = up.xy[a], up.xy[b]
        u = ((bx - ax) / L, (by - ay) / L); n = (-u[1], u[0]); s = rng.choice((-1, 1))
        off = at['w'] / 2 + at['wall'] + 1.6
        pc = (ax + (bx - ax) * t + s * n[0] * off, ay + (by - ay) * t + s * n[1] * off)
        da = rng.uniform(-0.5, 0.5)
        pd = (n[0] * math.cos(da) - n[1] * math.sin(da), n[0] * math.sin(da) + n[1] * math.cos(da))
        rect(dr, pc, pd, 5.2, 2.1, (16, 26, 72))
        text = f'{rng.choice(NAMES)} {rng.choice(WORDS)}'
        if rng.random() < 0.5:
            text = text.replace(' ', '\n', 1)
        f = font(rng.uniform(13, 17) * S)
        tb = dr.multiline_textbbox((0, 0), text, font=f, align='center', spacing=0)
        tw, th_ = (tb[2] - tb[0]) / S, (tb[3] - tb[1]) / S
        best = None
        for _ in range(24):                              # l'étiquette cherche une place libre près de sa plaque, côté plaque
            dist = rng.uniform(34, 85); an = math.atan2(s * n[1], s * n[0]) + rng.uniform(-1.1, 1.1)
            cx, cy = pc[0] + dist * math.cos(an), pc[1] + dist * math.sin(an)
            box = [cx - tw / 2, cy - th_ / 2, cx + tw / 2, cy + th_ / 2]
            if box[0] < 4 or box[1] < 4 or box[2] > W - 4 or box[3] > H - 4:
                continue
            clash = sum(1 for o in boxes if not (box[2] < o[0] or o[2] < box[0] or box[3] < o[1] or o[3] < box[1]))
            if best is None or clash < best[0]:
                best = (clash, box, (cx, cy))
            if clash == 0:
                break
        if best is None:
            continue
        _, box, (cx, cy) = best
        boxes.append(box)
        dr.multiline_text(P((box[0], box[1])), text, fill=NAVY, font=f, align='center', spacing=0)
        # le trait de rappel : une courbe du bord de l'étiquette à la plaque
        sx = min(max(pc[0], box[0]), box[2]); sy = min(max(pc[1], box[1]), box[3])
        start = (sx + (sx - cx) * 0.08, sy + (sy - cy) * 0.08)
        mid = ((start[0] + pc[0]) / 2, (start[1] + pc[1]) / 2)
        d = math.dist(start, pc) or 1; k = rng.uniform(-0.3, 0.3) * d
        ctrl = (mid[0] - (pc[1] - start[1]) / d * k, mid[1] + (pc[0] - start[0]) / d * k)
        curve = [((1 - t_) ** 2 * start[0] + 2 * (1 - t_) * t_ * ctrl[0] + t_ ** 2 * pc[0],
                  (1 - t_) ** 2 * start[1] + 2 * (1 - t_) * t_ * ctrl[1] + t_ ** 2 * pc[1]) for t_ in [i / 14 for i in range(15)]]
        curve = curve[:-1]                               # s'arrête juste avant la plaque
        dr.line([P(p) for p in curve], fill=(12, 12, 18), width=int(1.7 * S), joint='curve')
        objects.append({'type': 'plaque', 'xy': [round(v, 1) for v in pc]})
        objects.append({'type': 'étiquette', 'box': [round(v, 1) for v in box], 'texte': text.replace('\n', ' ')})
        objects.append({'type': 'trait de rappel', 'pts': [[round(v, 1) for v in p] for p in curve]})
    # 12. noms de lieux, en gros, posés par-dessus tout
    for _ in range(rng.randint(2, 4)):
        text = rng.choice(PLACES); f = font(rng.uniform(24, 34) * S)
        tb = dr.textbbox((0, 0), text, font=f)
        tw, th_ = (tb[2] - tb[0]) / S, (tb[3] - tb[1]) / S
        x, y = rng.uniform(10, W - tw - 10), rng.uniform(10, H - th_ - 10)
        dr.text(P((x, y)), text, fill=NAVY, font=f)
        objects.append({'type': 'étiquette', 'box': [round(x, 1), round(y, 1), round(x + tw, 1), round(y + th_ * 1.25, 1)], 'texte': text, 'gros': True})

    out = im.resize((W, H), Image.LANCZOS).filter(ImageFilter.GaussianBlur(0.45))
    return out, up, low, objects


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('out', help='dossier de sortie')
    ap.add_argument('--seed', type=int, default=1); ap.add_argument('--size', default='1600x1200')
    ap.add_argument('--name', help='nom de la carte (défaut synth-<graine sur 3 chiffres>)')
    ap.add_argument('--quality', type=int, default=90, help='qualité JPEG (les vraies cartes sont des scans compressés)')
    args = ap.parse_args()
    W, H = [int(v) for v in args.size.lower().split('x')]
    name = args.name or f'synth-{args.seed:03d}'
    im, up, low, objects = generate(args.seed, W, H)
    os.makedirs(args.out, exist_ok=True)
    jpg = os.path.join(args.out, name + '.jpg')
    im.save(jpg, quality=args.quality)
    ud = up.to_dict()
    at = {f'{a}-{b}': {k: v for k, v in d.items() if k in ('w', 'ring', 'niche')} for (a, b), d in up.e.items()}
    xs = [n['x'] for n in ud['nodes']]; ys = [n['y'] for n in ud['nodes']]
    mapinfo = {'id': name, 'name': f'Carte synthétique (graine {args.seed})', 'width': W, 'height': H}
    zones = {'format': 'maptracer-zones/1', 'rev': 1, 'name': name, 'map': mapinfo, 'seeds': [],
             'provenance': {'mode': 'synth', 'seed': args.seed, 'generator': 'tools/synth.py'},
             'zones': [{'id': 1, 'bbox': [min(xs) - 32, min(ys) - 32, max(xs) + 32, max(ys) + 32], 'nodes': ud['nodes'], 'edges': ud['edges']}]}
    json.dump(zones, open(os.path.join(args.out, name + '.mapzones.json'), 'w', encoding='utf-8'), ensure_ascii=False)
    truth = {'format': 'maptracer-synth/1', 'map': mapinfo, 'seed': args.seed, 'image': name + '.jpg',
             'upper': ud, 'upper_edges': at, 'lower': low.to_dict(), 'objects': objects}
    json.dump(truth, open(os.path.join(args.out, name + '.truth.json'), 'w', encoding='utf-8'), ensure_ascii=False)
    A = up.adj(); cnt = {}
    for o in objects:
        cnt[o['type']] = cnt.get(o['type'], 0) + 1
    print(f'{jpg} : {W}×{H} px, {sum(up.length(*k) for k in up.e):.0f} px de galeries, '
          f'{sum(1 for n in A if len(A[n]) >= 3)} carrefours, {sum(1 for n in A if len(A[n]) == 1 and n not in up.open)} culs-de-sac ; '
          + ', '.join(f'{v} {k}' for k, v in sorted(cnt.items()) if k != 'surface'))


if __name__ == '__main__':
    main()
