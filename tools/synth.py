#!/usr/bin/env python3
"""Générateur de fausses cartes, avec leur vérité exacte. Générique : le type de carte est décrit par un profil.

Sur une vraie carte, la « vérité » est une annotation : incomplète, approximative, et muette sur la cause d'une erreur.
Ici le programme sait tout ce qu'il a dessiné : chaque voie, carrefour et cul-de-sac au dixième de pixel, mais aussi
chaque signe posé autour. On peut donc mesurer un modèle ou un annotateur de façon chirurgicale (tools/synth_eval.py),
et fabriquer des données d'entraînement dont la vérité est sûre.

Rien de propre à une carte n'est écrit dans ce programme. Un **profil** (data/synth/profiles/<nom>.json) dit de quoi
la carte est faite, et le moteur l'exécute :

  layers       les réseaux, du dessous vers le dessus. Chacun a un tracé (`layout` : rues, méandres, arbre), une façon
               d'être dessiné (`style` : double trait, trait simple) et un rôle : `cible` (ce qu'il faut suivre) ou
               `leurre` (un réseau qui ressemble à la cible et qu'il ne faut pas suivre). Des `features` modifient le
               réseau : rond-point, passage fermé, niche.
  signs        les signes posés par rapport à un réseau (le long du mur, sur la voie, au bout d'un cul-de-sac, à un
               carrefour, au croisement de deux réseaux, n'importe où), dessinés avec des formes simples, avec ou sans
               étiquette et trait de rappel.
  background   ce qui est sous les réseaux : lignes, rectangles, taches, quadrillages, courbes, front.
  render       les pixels : sur-échantillonnage, flou, bruit, papier, compression JPEG.

Une valeur de profil peut être fixe (3), tirée dans un intervalle ([1.6, 2.3] ; deux entiers donnent un entier) ou
tirée parmi des choix ({"choice": [3, 5, 8], "weights": [0.8, 0.15, 0.05]}). Tout est expliqué dans docs/SYNTH.md.

    python3 tools/synth.py out/synth --profile nexus --seed 1            # → nexus-001.jpg, .mapzones.json, .truth.json
    python3 tools/synth.py out/synth --profile plan-de-ville --seed 3 --size 2000x1500
    python3 tools/synth.py out/synth --seed 1 --set "layers.étage supérieur.layout.near_miss=allow" --name sans-regle
    python3 tools/synth.py --list                                        # les profils connus
    python3 tools/synth.py --measure carte.jpg --zones annotation.json   # ce qu'on mesure sur une carte, vraie ou
                                                                         # fausse, pour régler un profil dessus

Le fichier .mapzones.json est la vérité du réseau cible, lu tel quel par oracle.py, trace.py et agent.py.
"""
import argparse, copy, glob, json, math, os, random, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROFILES = os.path.join(ROOT, 'data', 'synth', 'profiles')
PROFILE_FORMAT, TRUTH_FORMAT = 'maptracer-synth-profile/1', 'maptracer-synth/2'
FONT_DIRS = ['/usr/share/fonts', os.path.expanduser('~/.fonts'), os.path.expanduser('~/.local/share/fonts')]
FONTS = ['LiberationSansNarrow-Bold', 'DejaVuSansCondensed-Bold', 'DejaVuSans-Bold']


# ---- valeurs de profil -------------------------------------------------------------------------------------------------
def val(rng, s, default=None):
    """Une valeur de profil : fixe, intervalle [a, b] ou {"choice": […], "weights": […]}."""
    if s is None:
        return default
    if isinstance(s, dict) and 'choice' in s:
        return val(rng, rng.choices(s['choice'], s.get('weights'))[0])
    if isinstance(s, list) and len(s) == 2 and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in s):
        return rng.randint(*s) if all(isinstance(v, int) for v in s) else rng.uniform(*s)
    return s


def col(rng, s, default=None):
    """Une couleur : [r, v, b], un gris (120), {"gray": [92, 150]}, ou un choix de couleurs."""
    if s is None:
        return default
    if isinstance(s, dict) and 'gray' in s:
        g = int(val(rng, s['gray'])); return (g, g, g)
    s = val(rng, s) if isinstance(s, dict) else s
    if isinstance(s, (int, float)):
        return (int(s),) * 3
    return tuple(int(v) for v in s)


def load_profile(name):
    path = name if os.path.isfile(name) else os.path.join(PROFILES, name + '.json')
    if not os.path.isfile(path):
        sys.exit(f'profil inconnu : {name} (connus : {", ".join(list_profiles()) or "aucun"})')
    p = json.load(open(path, encoding='utf-8'))
    if p.get('format') != PROFILE_FORMAT:
        sys.exit(f'{path} : format inattendu {p.get("format")!r}, attendu {PROFILE_FORMAT}')
    return p


def list_profiles():
    return sorted(os.path.basename(f)[:-5] for f in glob.glob(os.path.join(PROFILES, '*.json')))


def set_path(doc, path, value):
    """--set a.b.c=valeur : un élément de liste se désigne par son rang ou par son `name`."""
    keys = path.split('.'); cur = doc
    for i, k in enumerate(keys):
        last = i == len(keys) - 1
        if isinstance(cur, list):
            if k == '+' and last:                       # --set signs.+={…} : ajoute un élément à la liste
                cur.append(value); return
            idx = int(k) if k.lstrip('-').isdigit() else next((j for j, o in enumerate(cur) if isinstance(o, dict) and o.get('name') == k), None)
            if idx is None:
                sys.exit(f'--set {path} : rien ne s\'appelle « {k} » ici ({", ".join(str(o.get("name", j)) for j, o in enumerate(cur) if isinstance(o, dict))})')
            if last:
                cur[idx] = value
            else:
                cur = cur[idx]
        else:
            if last:
                cur[k] = value
            else:
                cur = cur.setdefault(k, {})


# ---- géométrie ---------------------------------------------------------------------------------------------------------
def seg_inter(p, q, a, b):
    d1, d2 = (q[0] - p[0], q[1] - p[1]), (b[0] - a[0], b[1] - a[1])
    den = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(den) < 1e-9:
        return None
    t = ((a[0] - p[0]) * d2[1] - (a[1] - p[1]) * d2[0]) / den
    u = ((a[0] - p[0]) * d1[1] - (a[1] - p[1]) * d1[0]) / den
    return (t, u) if 0 <= t <= 1 and 0 <= u <= 1 else None


def pt_seg(p, a, b):
    vx, vy = b[0] - a[0], b[1] - a[1]; L2 = vx * vx + vy * vy
    t = max(0.0, min(1.0, ((p[0] - a[0]) * vx + (p[1] - a[1]) * vy) / L2)) if L2 else 0.0
    return math.hypot(a[0] + t * vx - p[0], a[1] + t * vy - p[1])


class Net:
    """Un réseau : nœuds {id: [x, y]}, arêtes {(a, b): attributs}. Attributs d'une arête : w (largeur), wall, color,
    fill, kind (None, 'ring', 'niche'…), cap."""

    CELL = 48

    def __init__(self):
        self.xy, self.e, self.n = {}, {}, 0
        self.open = set()                 # bouts qui sortent de la carte
        self._idx = None                  # grille des arêtes, refaite après chaque changement (voir touch)

    def touch(self):
        self._idx = None

    def node(self, x, y):
        self.n += 1; self.xy[self.n] = [float(x), float(y)]
        return self.n

    def edge(self, a, b, **at):
        if a != b:
            self.e[(min(a, b), max(a, b))] = at; self._idx = None

    def at(self, a, b):
        return self.e[(min(a, b), max(a, b))]

    def cut(self, a, b):
        self._idx = None
        return self.e.pop((min(a, b), max(a, b)))

    def adj(self):
        A = {n: set() for n in self.xy}
        for a, b in self.e:
            A[a].add(b); A[b].add(a)
        return A

    def split(self, a, b, t):
        """Coupe l'arête a-b à la fraction t (depuis a) ; renvoie le nouveau nœud."""
        at = self.cut(a, b)
        (ax, ay), (bx, by) = self.xy[a], self.xy[b]
        m = self.node(ax + (bx - ax) * t, ay + (by - ay) * t)
        self.edge(a, m, **at); self.edge(m, b, **dict(at))
        return m

    def length(self, a, b):
        return math.dist(self.xy[a], self.xy[b])

    def total(self):
        return sum(self.length(*k) for k in self.e)

    def dist(self, p, skip=(), within=60.0):
        """Distance de p à l'arête la plus proche à moins de `within` px, hors `skip` : (distance, arête), ou (inf, None)."""
        C = self.CELL
        if self._idx is None:
            self._idx = {}
            for k in self.e:
                a, b = self.xy[k[0]], self.xy[k[1]]
                for cx in range(int(min(a[0], b[0]) // C), int(max(a[0], b[0]) // C) + 1):
                    for cy in range(int(min(a[1], b[1]) // C), int(max(a[1], b[1]) // C) + 1):
                        self._idx.setdefault((cx, cy), []).append(k)
        best = (math.inf, None)
        for cx in range(int((p[0] - within) // C), int((p[0] + within) // C) + 1):
            for cy in range(int((p[1] - within) // C), int((p[1] + within) // C) + 1):
                for k in self._idx.get((cx, cy), ()):
                    if k in skip:
                        continue
                    d = pt_seg(p, self.xy[k[0]], self.xy[k[1]])
                    if d < best[0] or (d == best[0] and k < best[1]):
                        best = (d, k)
        return best if best[0] <= within else (math.inf, None)

    def around(self, n, reach, A=None):
        """Les arêtes à moins de `reach` px de n en suivant le réseau."""
        A = A or self.adj()
        seen, stack, out = {n: 0.0}, [n], set()
        while stack:
            u = stack.pop()
            for w in A[u]:
                out.add((min(u, w), max(u, w)))
                d = seen[u] + self.length(u, w)
                if d <= reach and d < seen.get(w, math.inf):
                    seen[w] = d; stack.append(w)
        return out

    def chains(self):
        """Les voies d'un seul tenant : suites de nœuds entre deux nœuds qui ne sont pas de degré 2."""
        A = self.adj(); seen, out = set(), []
        starts = [n for n in A if A[n] and len(A[n]) != 2] or [n for n in A if A[n]][:1]
        for s in starts + [n for n in A if len(A[n]) == 2]:
            for m in A[s]:
                if (s, m) in seen:
                    continue
                c = [s, m]; seen.add((s, m)); seen.add((m, s))
                while len(A[c[-1]]) == 2 and c[-1] != s:
                    nxt = next(w for w in A[c[-1]] if w != c[-2])
                    if (c[-1], nxt) in seen:
                        break
                    seen.add((c[-1], nxt)); seen.add((nxt, c[-1])); c.append(nxt)
                out.append(c)
        return out

    def traced(self):
        """Le réseau à suivre : sans les arêtes dessinées mais hors de la vérité (`untraced` : une niche qu'on ne trace pas)."""
        if not any(at.get('untraced') for at in self.e.values()):
            return self
        t = Net(); t.xy, t.n, t.open = self.xy, self.n, self.open
        t.e = {k: at for k, at in self.e.items() if not at.get('untraced')}
        return t

    def clip(self, W, H):
        """Le réseau tel qu'on le voit sur l'image : les voies sont coupées au bord (le bout y est « ouvert »), ce qui est
        dessiné hors du cadre n'est pas dans la vérité."""
        inside = lambda p: 0 <= p[0] <= W and 0 <= p[1] <= H
        t = Net(); t.xy = dict(self.xy); t.n = self.n; t.open = {n for n in self.open if inside(self.xy[n])}
        for (a, b), at in self.e.items():
            ia, ib = inside(self.xy[a]), inside(self.xy[b])
            if ia and ib:
                t.e[(a, b)] = at
            elif ia or ib:
                i, o = (a, b) if ia else (b, a)
                (x0, y0), (x1, y1) = self.xy[i], self.xy[o]; f = 1.0
                for v0, v1, lim in ((x0, x1, 0), (x0, x1, W), (y0, y1, 0), (y0, y1, H)):
                    if (v1 - lim) * (v0 - lim) < 0:
                        f = min(f, (lim - v0) / (v1 - v0))
                m = t.node(x0 + (x1 - x0) * f, y0 + (y1 - y0) * f); t.open.add(m)
                if math.dist(t.xy[m], t.xy[i]) > 0.3:
                    t.e[(min(i, m), max(i, m))] = at
                else:
                    t.open.add(i)
        return t

    def to_dict(self, extra=lambda n: {}):
        A = self.adj()
        return {'nodes': [{'id': n, 'x': round(p[0], 2), 'y': round(p[1], 2),
                           'kind': 'intersection' if len(A[n]) >= 3 else ('end' if len(A[n]) == 1 and n not in self.open else 'normal'),
                           'open': n in self.open} | extra(n) for n, p in self.xy.items() if A[n]],
                'edges': [[a, b] for a, b in self.e]}


# ---- tracés de réseau (layout) -----------------------------------------------------------------------------------------
def walk(rng, start, heading, length, W, H, sinuous, lay):
    """Une voie : une marche pas à pas. Droite ou presque, ou sinueuse (le cap dérive, avec parfois un coude)."""
    step = lay.get('step', 18)
    drift, bend = (lay.get('drift', 0.075), lay.get('bend', 0.07)) if sinuous else (lay.get('straight_drift', 0.012), lay.get('straight_bend', 0.02))
    amp = lay.get('bend_angle', [0.3, 0.9]) if sinuous else lay.get('straight_bend_angle', [0.15, 0.5])
    pts, (x, y), h = [start], start, heading
    for _ in range(int(length / step)):
        h += rng.gauss(0, drift)
        if rng.random() < bend:
            h += rng.choice((-1, 1)) * rng.uniform(*amp)
        x, y = x + step * math.cos(h), y + step * math.sin(h)
        pts.append((x, y))
        if not (-30 <= x <= W + 30 and -30 <= y <= H + 30):
            break
    return pts


def lay_streets(rng, W, H, lay, sty, scale):
    """Des rues : deux directions dominantes à peu près perpendiculaires, des diagonales, une part de rues sinueuses.
    Une rue est coupée là où elle croiserait une autre trop en biais ou trop près d'un carrefour, ou là où elle se
    mettrait à la longer de trop près ; ce qui reste est gardé s'il est assez long."""
    node_gap, par_gap = lay.get('node_gap', 28), lay.get('parallel_gap', 16)
    min_sin = lay.get('min_cross_sin', 0.5)
    th = rng.uniform(0, math.pi)
    dirs = (th, th + math.pi / 2 + rng.uniform(-0.25, 0.25))
    lay['_theta'] = th
    st, nodes = [], []
    C = 64; sgrid, ngrid = {}, {}                       # grilles : segments des rues gardées, carrefours et bouts

    def segs_near(x0, y0, x1, y1, pad):
        """Les segments déjà posés dont la case touche ce rectangle, dans l'ordre où ils ont été posés."""
        out = set()
        for cx in range(int((min(x0, x1) - pad) // C), int((max(x0, x1) + pad) // C) + 1):
            for cy in range(int((min(y0, y1) - pad) // C), int((max(y0, y1) + pad) // C) + 1):
                out.update(sgrid.get((cx, cy), ()))
        return sorted(out)

    def node_near(p, r, extra=()):
        for cx in range(int((p[0] - r) // C), int((p[0] + r) // C) + 1):
            for cy in range(int((p[1] - r) // C), int((p[1] + r) // C) + 1):
                if any(math.dist(p, m) < r for m in ngrid.get((cx, cy), ())):
                    return True
        return any(math.dist(p, m) < r for m in extra)
    for _ in range(int(lay.get('tries', 320) * scale)):
        ang = rng.choice(dirs) + rng.gauss(0, lay.get('dir_jitter', 0.04)) if rng.random() < lay.get('main_dirs', 0.8) else rng.uniform(0, math.pi)
        start = (rng.uniform(-20, W + 20), rng.uniform(-20, H + 20))
        pts = walk(rng, start, ang + (math.pi if rng.random() < 0.5 else 0), val(rng, lay.get('length', [200.0, 1400.0])), W, H,
                   rng.random() < lay.get('sinuous', 0.45), lay)
        if node_near(start, node_gap - 2) or any(pt_seg(start, st[j][0][k], st[j][0][k + 1]) < par_gap + 2 for j, k in segs_near(*start, *start, par_gap + 2)):
            continue
        hits, cut = [], len(pts)
        for i, (p, q) in enumerate(zip(pts, pts[1:])):
            bad = any(seg_inter(p, q, a, b) or pt_seg(q, a, b) < par_gap for a, b in zip(pts[:max(0, i - 2)], pts[1:max(0, i - 2)]))
            # (ci-dessus : une rue ne se recoupe pas et ne se longe pas elle-même)
            for j, k in (segs_near(*p, *q, par_gap + 1) if not bad else ()):
                a, b = st[j][0][k], st[j][0][k + 1]
                r = seg_inter(p, q, a, b)
                sn = abs(math.sin(math.atan2(b[1] - a[1], b[0] - a[0]) - math.atan2(q[1] - p[1], q[0] - p[0])))
                if r:
                    x, y = p[0] + (q[0] - p[0]) * r[0], p[1] + (q[1] - p[1]) * r[0]
                    if sn < min_sin or node_near((x, y), node_gap, [h[2:4] for h in hits]):
                        bad = True
                    else:
                        hits.append((i, r[0], x, y, j, k + r[1]))
                elif pt_seg(q, a, b) < par_gap and sn < 0.5:
                    bad = True                             # proche et presque parallèle : elle longerait l'autre rue
                if bad:
                    break
            if bad:
                cut = i - 1; break
        pts = pts[:max(0, cut)]
        hits = [h for h in hits if h[0] < len(pts) - 1]
        if len(pts) < lay.get('min_steps', 8) or node_near(pts[-1], node_gap - 4, [h[2:4] for h in hits]):
            continue
        for k, (a, b) in enumerate(zip(pts, pts[1:])):
            for cx in range(int(min(a[0], b[0]) // C), int(max(a[0], b[0]) // C) + 1):
                for cy in range(int(min(a[1], b[1]) // C), int(max(a[1], b[1]) // C) + 1):
                    sgrid.setdefault((cx, cy), []).append((len(st), k))
        st.append((pts, hits))
        for m in [h[2:4] for h in hits] + [pts[0], pts[-1]]:
            nodes.append(m); ngrid.setdefault((int(m[0] // C), int(m[1] // C)), []).append(m)
    g = Net(); at_xy = {}

    def nid(x, y):
        k = (round(x, 1), round(y, 1))
        if k not in at_xy:
            at_xy[k] = g.node(x, y)
        return at_xy[k]
    cuts = [[] for _ in st]                               # croisements vus de chaque rue : (abscisse, x, y)
    for i, (pts, hits) in enumerate(st):
        for seg, t, x, y, j, kj in hits:
            cuts[i].append((seg + t, x, y))
            cuts[j].append((kj, x, y))                    # et vus de l'autre rue
    jit = lay.get('jitter', 0.5)
    for (pts, _), cs in zip(st, cuts):
        at = sty()
        seq = sorted([(float(k), p[0] + rng.gauss(0, jit), p[1] + rng.gauss(0, jit)) for k, p in enumerate(pts)] + cs)
        ids = []
        for k, x, y in seq:
            if ids and math.dist(g.xy[ids[-1]], (x, y)) < 5 and (k, x, y) not in cs:
                continue                                  # un point de rue trop près d'un croisement : inutile
            ids.append(nid(x, y))
        for a, b in zip(ids, ids[1:]):
            g.edge(a, b, **at)
    return g


def lay_meanders(rng, W, H, lay, sty, scale):
    """Quelques voies sinueuses indépendantes (un étage inférieur, des rivières, une voie ferrée…)."""
    g = Net(); mg = lay.get('margin', 20); step = lay.get('step', 22)
    for _ in range(max(1, round(val(rng, lay.get('count', [2, 4])) * scale))):
        if lay.get('from_border'):                      # traverse la carte d'un bord à l'autre
            side = rng.randrange(4)
            x, y = [(rng.uniform(0, W), -10), (W + 10, rng.uniform(0, H)), (rng.uniform(0, W), H + 10), (-10, rng.uniform(0, H))][side]
            h = [math.pi / 2, math.pi, -math.pi / 2, 0][side] + rng.uniform(-0.5, 0.5)
        else:
            x, y = rng.uniform(4 * mg, W - 4 * mg), rng.uniform(4 * mg, H - 4 * mg); h = rng.uniform(0, 2 * math.pi)
        prev = g.node(x, y); at = sty(); first = True
        for _ in range(val(rng, lay.get('steps', [12, 34]))):
            h += rng.gauss(0, lay.get('turn', 0.28))
            x, y = x + step * math.cos(h), y + step * math.sin(h)
            inside = mg < x < W - mg and mg < y < H - mg
            if not inside and not (lay.get('from_border') and first):
                if lay.get('from_border'):
                    n = g.node(x, y); g.edge(prev, n, **at); g.open.add(n)
                break
            first = first and not inside
            n = g.node(x, y); g.edge(prev, n, **at)
            if lay.get('from_border') and len(g.adj()[prev]) == 1 and not inside:
                g.open.add(prev)
            prev = n
    return g


def lay_tree(rng, W, H, lay, sty, scale):
    """Un arbre : des troncs sinueux partis d'un bord, puis des branches qui s'en détachent et s'arrêtent avant de
    toucher une autre voie (un réseau de grotte, des rivières et leurs affluents, des sentiers)."""
    g = Net(); step = lay.get('step', 16); gap = lay.get('gap', 22); turn = lay.get('turn', 0.16)

    def grow(n0, h, length, at):
        skip = g.around(n0, 2.5 * gap) if g.e else set()
        prev, made = n0, 0
        x, y = g.xy[n0]
        for _ in range(int(length / step)):
            h += rng.gauss(0, turn)
            if rng.random() < lay.get('bend', 0.05):
                h += rng.choice((-1, 1)) * rng.uniform(0.3, 0.8)
            x, y = x + step * math.cos(h), y + step * math.sin(h)
            if not (-step <= x <= W + step and -step <= y <= H + step):
                g.open.add(prev) if made else None
                break
            if g.dist((x, y), skip, gap)[0] < gap:
                break
            n = g.node(x, y); g.edge(prev, n, **at); skip.add((min(prev, n), max(prev, n))); prev = n; made += 1
        return made
    for _ in range(max(1, round(val(rng, lay.get('trunks', [1, 2])) * scale))):
        side = rng.randrange(4)
        x, y = [(rng.uniform(.2 * W, .8 * W), 0), (W, rng.uniform(.2 * H, .8 * H)), (rng.uniform(.2 * W, .8 * W), H), (0, rng.uniform(.2 * H, .8 * H))][side]
        n0 = g.node(x, y); g.open.add(n0)
        grow(n0, [math.pi / 2, math.pi, -math.pi / 2, 0][side] + rng.uniform(-0.4, 0.4), val(rng, lay.get('trunk_length', [900.0, 1800.0])), sty())
    for _ in range(int(val(rng, lay.get('branches', [25, 45])) * scale)):
        A = g.adj()
        cands = [n for n in A if len(A[n]) == 2]
        if not cands:
            break
        n0 = rng.choice(cands); m = next(iter(A[n0]))
        h = math.atan2(g.xy[n0][1] - g.xy[m][1], g.xy[n0][0] - g.xy[m][0]) + rng.choice((-1, 1)) * rng.uniform(*lay.get('branch_angle', [0.6, 1.4]))
        before = set(g.xy)
        if grow(n0, h, val(rng, lay.get('branch_length', [80.0, 500.0])), sty()) < lay.get('min_steps', 3):
            for n in set(g.xy) - before:                # trop courte : retirée
                for w in list(g.adj()[n]):
                    g.cut(n, w)
                del g.xy[n]; g.open.discard(n)
    return g


LAYOUTS = {'streets': lay_streets, 'meanders': lay_meanders, 'tree': lay_tree}


def fix_near_miss(g, gap, mode):
    """Un cul-de-sac qui s'arrête à quelques pixels d'une autre voie sans la rejoindre (remarque d'Antoine : sur la
    vraie carte, deux galeries du même étage qui se frôlent se rejoignent). `join` : le cul-de-sac est prolongé jusqu'à
    la voie s'il se dirige vers elle, raccourci sinon ; `trim` : toujours raccourci ; `allow` : laissé tel quel."""
    if mode == 'allow' or gap <= 0:
        return 0
    fixed = 0
    for _ in range(14):
        changed = False
        A = g.adj(); stale = False
        for n in [n for n in A if len(A[n]) == 1 and n not in g.open]:
            if stale:
                A = g.adj(); stale = False
            if len(A.get(n, ())) != 1:
                continue
            skip = g.around(n, 2.2 * gap, A)
            d, k = g.dist(g.xy[n], skip, gap)
            if d >= gap:
                continue
            m = next(iter(A[n])); L = g.length(n, m) or 1
            u = ((g.xy[n][0] - g.xy[m][0]) / L, (g.xy[n][1] - g.xy[m][1]) / L)
            if mode == 'join':
                q = (g.xy[n][0] + u[0] * 1.7 * gap, g.xy[n][1] + u[1] * 1.7 * gap); hit = None
                for (a, b) in g.e:
                    if (a, b) in skip:
                        continue
                    r = seg_inter(g.xy[n], q, g.xy[a], g.xy[b])
                    if r and (hit is None or r[0] < hit[0]):
                        hit = (r[0], r[1], a, b)
                if hit:
                    _, t, a, b = hit; Lab = g.length(a, b) or 1
                    sn = abs(u[0] * (g.xy[b][1] - g.xy[a][1]) - u[1] * (g.xy[b][0] - g.xy[a][0])) / Lab
                    if sn >= 0.4:
                        j = a if t * Lab < 4 else (b if (1 - t) * Lab < 4 else g.split(a, b, t))
                        g.edge(n, j, **dict(g.at(n, m))); changed = stale = True; fixed += 1
                        continue
            g.cut(n, m); changed = stale = True; fixed += 1
        if not changed:
            break
    return fixed


def tidy(rng, g, lay, W, H):
    """Après le tracé : bouts qui sortent de la carte, tronçons retirés, voies qui se frôlent, morceaux trop petits."""
    A = g.adj()
    for n in list(g.xy):
        if len(A[n]) == 1 and not (8 < g.xy[n][0] < W - 8 and 8 < g.xy[n][1] < H - 8):
            g.open.add(n)
    for k in list(g.e):                                 # quelques tronçons retirés : culs-de-sac et îlots irréguliers
        if rng.random() < lay.get('drop', 0.0):
            del g.e[k]
    g.touch()
    def components():                                   # on garde les morceaux de réseau assez longs (pas de bâtonnets isolés)
        A = g.adj(); comp, keep = {}, set()
        for s_ in g.xy:
            if s_ in comp or not A[s_]:
                continue
            stack, c = [s_], []
            comp[s_] = s_
            while stack:
                u = stack.pop(); c.append(u)
                for w_ in A[u]:
                    if w_ not in comp:
                        comp[w_] = s_; stack.append(w_)
            cs = set(c)
            if sum(g.length(a, b) for a, b in g.e if a in cs) >= lay.get('min_component', 0):
                keep |= cs
        g.e = {k: v for k, v in g.e.items() if k[0] in keep}; g.touch()
        g.open &= keep
        return keep
    components()                                        # avant la règle des voies qui se frôlent : elle ne doit pas sauver un bâtonnet
    if fix_near_miss(g, lay.get('dead_end_gap', 0), lay.get('near_miss', 'allow')):
        components()
    keep = {n for n, v in g.adj().items() if v}
    A = g.adj()
    for n in [n for n in keep if len(A[n]) == 1 and n not in g.open]:      # un cul-de-sac très court n'est qu'un moignon
        m = next(iter(A[n]))
        if g.length(n, m) < lay.get('stub', 12) and len(A[m]) >= 3:
            g.cut(n, m)
    g.open = {n for n in g.open if g.adj()[n]}


# ---- ce qui modifie un réseau (features) -------------------------------------------------------------------------------
def feat_roundabout(rng, g, f, W, H, objects, scale):
    """Un carrefour remplacé par un anneau où arrivent les voies."""
    R = f.get('r', 19.5); ring_at = dict(f.get('ring', {'w': 3.0, 'wall': 1.7}))
    A = g.adj()
    special = [m for m in g.xy if len(A[m]) not in (0, 2)]
    far = lambda n: all(math.dist(g.xy[n], g.xy[m]) > 3.2 * R for m in special if m != n)
    cands = [n for n in g.xy if len(A[n]) >= 3 and far(n) and 3 * R < g.xy[n][0] < W - 3 * R and 3 * R < g.xy[n][1] < H - 3 * R
             and all(g.at(n, m)['w'] <= f.get('max_width', 5) for m in A[n])]
    rng.shuffle(cands)
    done = []
    for c in cands:
        if len(done) >= round(val(rng, f.get('max', 2)) * scale) or any(math.dist(g.xy[c], g.xy[d]) < 6 * R for d in done):
            continue
        A = g.adj()                                     # le rond-point précédent a changé les arêtes
        if len(A[c]) < 3:
            continue
        cx, cy = g.xy[c]
        ring, sample = [], None
        for m in list(A[c]):                             # chaque voie est suivie jusqu'à sortir de l'anneau, puis s'y raccorde
            at = g.cut(c, m); sample = sample or at
            prev = c
            while math.dist(g.xy[m], (cx, cy)) < R + 6:
                nxt = [w for w in g.adj()[m] if w != prev]
                if len(nxt) != 1:
                    break
                g.cut(m, nxt[0]); prev, m = m, nxt[0]
            ang = math.atan2(g.xy[m][1] - cy, g.xy[m][0] - cx)
            r = g.node(cx + R * math.cos(ang), cy + R * math.sin(ang))
            g.edge(m, r, **at); ring.append((ang, r))
        for k in range(18):                             # l'anneau : un point tous les 20°, plus les arrivées des voies
            ang = -math.pi + k * math.radians(20)
            if all(abs((ang - a + math.pi) % (2 * math.pi) - math.pi) > math.radians(9) for a, _ in ring):
                ring.append((ang, g.node(cx + R * math.cos(ang), cy + R * math.sin(ang))))
        ring.sort()
        rat = dict(sample) | ring_at | {'kind': 'ring'}
        if 'color' in ring_at:
            rat['color'] = col(rng, ring_at['color'])
        for (_, a), (_, b) in zip(ring, ring[1:] + ring[:1]):
            g.edge(a, b, **rat)
        done.append(c)
        objects.append({'type': f.get('name', 'rond-point'), 'role': 'anneau', 'src': 'feature', 'xy': [round(cx, 1), round(cy, 1)], 'r': R,
                        '_shape': local_rng((cx, cy), 'rp').choices(f['variants'], [v.get('weight', 1) for v in f['variants']])[0].get('shape', [])
                        if f.get('variants') else f.get('shape', []), '_dir': (1.0, 0.0)})


def feat_closure(rng, g, f, W, H, objects, scale):
    """Une voie coupée par un signe : de chaque côté, un cul-de-sac."""
    A = g.adj(); half = f.get('half_gap', 2.5)
    ks = [k for k, at in g.e.items() if not at.get('kind') and g.length(*k) > 4 * half + 3 and len(A[k[0]]) == 2 and len(A[k[1]]) == 2]
    rng.shuffle(ks)
    for a, b in ks[:round(val(rng, f.get('count', 4)) * scale)]:
        at = g.cut(a, b); L = g.length(a, b)
        (ax, ay), (bx, by) = g.xy[a], g.xy[b]
        ux, uy = (bx - ax) / L, (by - ay) / L
        px, py = (ax + bx) / 2, (ay + by) / 2
        e1, e2 = g.node(px - ux * half, py - uy * half), g.node(px + ux * half, py + uy * half)
        g.edge(a, e1, **(dict(at) | {'cap': 'flat'})); g.edge(e2, b, **(dict(at) | {'cap': 'flat'}))
        objects.append({'type': f.get('name', 'passage fermé'), 'role': 'fermeture', 'src': 'feature', 'xy': [round(px, 1), round(py, 1)],
                        'dir': [round(ux, 3), round(uy, 3)], '_shape': f.get('shape', []), '_dir': (-uy, ux), '_at': at})


def feat_niche(rng, g, f, W, H, objects, scale):
    """De petits décrochements dans le mur : une courte voie en cul-de-sac, perpendiculaire."""
    A = g.adj()
    for _ in range(int(g.total() / f.get('every', 170))):
        ks = [k for k, at in g.e.items() if at['w'] <= f.get('max_width', 3) and not at.get('kind') and g.length(*k) > 14]
        if not ks:
            return
        a, b = rng.choice(ks); at = dict(g.at(a, b)); L = g.length(a, b)
        t = rng.uniform(5, L - 5) / L; depth = val(rng, f.get('depth', [5.5, 8.5])); s = rng.choice((-1, 1))
        (ax, ay), (bx, by) = g.xy[a], g.xy[b]
        mx, my = ax + (bx - ax) * t, ay + (by - ay) * t
        nx, ny = -(by - ay) / L, (bx - ax) / L
        end = (mx + s * nx * depth, my + s * ny * depth)
        if any(len(A[n]) >= 3 and math.dist(g.xy[n], (mx, my)) < 10 for n in (a, b)):
            continue                                    # trop près d'un carrefour
        if g.dist(end, g.around(a, 16, A) | g.around(b, 16, A), 40)[0] < depth + at['w'] + 2 * at.get('wall', 1) + 2:
            continue                                    # elle déboucherait dans une autre voie
        m = g.split(a, b, t)
        e = g.node(*end)
        g.edge(m, e, **(at | {'w': val(rng, f.get('width'), at['w']), 'kind': 'niche', 'cap': f.get('cap', at.get('cap')),
                              'untraced': not f.get('traced', True)}))
        A = g.adj()
        objects.append({'type': f.get('name', 'niche'), 'role': 'info', 'src': 'feature', 'xy': [round(v, 1) for v in end]})


FEATURES = {'roundabout': feat_roundabout, 'closure': feat_closure, 'niche': feat_niche}


# ---- dessin ------------------------------------------------------------------------------------------------------------
class Canvas:
    def __init__(self, W, H, S, paper):
        self.W, self.H, self.S = W, H, S
        self.im = Image.new('RGB', (W * S, H * S), paper)
        self.dr = ImageDraw.Draw(self.im)
        self._fonts = {}

    def P(self, p):
        return (p[0] * self.S, p[1] * self.S)

    def px(self, w):
        return max(1, int(round(w * self.S)))

    def line(self, pts, color, width, curve=False):
        self.dr.line([self.P(p) for p in pts], fill=color, width=self.px(width), joint='curve' if curve else None)

    def dot(self, c, r, color):
        x, y = self.P(c); r *= self.S
        self.dr.ellipse([x - r, y - r, x + r, y + r], fill=color)

    def circle(self, c, r, color=None, width=1.0, fill=None):
        x, y = self.P(c); r *= self.S
        self.dr.ellipse([x - r, y - r, x + r, y + r], outline=color, fill=fill, width=self.px(width) if color else 0)

    def poly(self, pts, fill=None, outline=None, ow=1.0):
        pts = [self.P(p) for p in pts]
        if not outline or self.px(ow) <= 1:
            self.dr.polygon(pts, fill=fill, outline=outline); return
        # un contour épais : PIL travaille alors sur un masque de la taille de l'image entière. On dessine donc sur le
        # seul rectangle du polygone (décalage entier : mêmes pixels), puis on le recolle.
        x0 = max(0, int(min(p[0] for p in pts)) - 2); y0 = max(0, int(min(p[1] for p in pts)) - 2)
        x1 = min(self.im.width, int(max(p[0] for p in pts)) + 3); y1 = min(self.im.height, int(max(p[1] for p in pts)) + 3)
        if x1 <= x0 or y1 <= y0:
            return
        sub = self.im.crop((x0, y0, x1, y1))
        ImageDraw.Draw(sub).polygon([(p[0] - x0, p[1] - y0) for p in pts], fill=fill, outline=outline, width=self.px(ow))
        self.im.paste(sub, (x0, y0)); self.dr = ImageDraw.Draw(self.im)

    def rect(self, c, d, length, thick, fill=None, outline=None, ow=1.0):
        """Rectangle centré en c, long de `length` dans la direction d, épais de `thick`."""
        n = (-d[1], d[0]); hl, ht = length / 2, thick / 2
        self.poly([(c[0] + d[0] * a * hl + n[0] * b * ht, c[1] + d[1] * a * hl + n[1] * b * ht) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))], fill, outline, ow)

    def font(self, size, names=None):
        key = (int(size), tuple(names or ()))
        if key not in self._fonts:
            f = None
            for name in list(names or []) + FONTS:
                cands = [name] if os.path.isfile(name) else [p for d in FONT_DIRS for p in glob.glob(os.path.join(d, '**', name + '.[to]tf'), recursive=True)]
                if cands:
                    f = ImageFont.truetype(cands[0], int(size)); break
            self._fonts[key] = f or ImageFont.load_default()
        return self._fonts[key]


def draw_shape(cv, rng, shape, c, d, env=None):
    """Un signe : une liste de formes simples dans le repère local (u le long de d, v en travers), en pixels.
    {"rect": [long, épais]}, {"circle": r}, {"line": [[u, v], [u, v]]} ; `at`: [u, v] décale la forme ;
    couleurs `fill`, `color`/`outline`, épaisseur `width`/`ow`. Une longueur peut être "full+3.5" (largeur totale de la
    voie, murs compris, plus 3,5 px) et une couleur "wall" (celle du mur de la voie)."""
    env = env or {}
    n = (-d[1], d[0])
    loc = lambda u, v: (c[0] + d[0] * u + n[0] * v, c[1] + d[1] * u + n[1] * v)

    def num(v):
        if isinstance(v, str):
            base, _, add = v.partition('+')
            return env.get(base, 0.0) + (float(add) if add else 0.0)
        return val(rng, v)
    color = lambda s: env.get('wall_color') if s == 'wall' else col(rng, s)
    for s in shape:
        o = loc(*s.get('at', (0, 0)))
        if 'rect' in s:
            dd = n if s.get('across') else d
            cv.rect(o, dd, num(s['rect'][0]), num(s['rect'][1]), color(s.get('fill')), color(s.get('outline')), s.get('ow', 1.0))
        elif 'circle' in s:
            cv.circle(o, num(s['circle']), color(s.get('color')), s.get('width', 1.0), color(s.get('fill')))
        elif 'line' in s:
            cv.line([loc(*p) for p in s['line']], color(s.get('color', 0)), s.get('width', 1.0))
        elif 'poly' in s:
            cv.poly([loc(*p) for p in s['poly']], color(s.get('fill')), color(s.get('outline')), s.get('ow', 1.0))


def local_rng(c, salt=''):
    """Un tirage qui ne dépend que de l'endroit : choisir la variante d'un signe ne déplace rien d'autre sur la carte."""
    return random.Random(f'{salt}:{round(c[0], 1)}:{round(c[1], 1)}')


def style_sampler(rng, st):
    """Les attributs d'une voie, tirés une fois par voie : largeur, épaisseur et couleur du trait, remplissage."""
    def sample():
        at = {'w': float(val(rng, st.get('width', 3.0))), 'wall': float(val(rng, st.get('wall', 1.3))),
              'color': col(rng, st.get('wall_color', st.get('color', 60))), 'fill': col(rng, st.get('fill', 255)), 'kind': None}
        if st.get('ticks') and rng.random() < st['ticks'].get('street', 1.0):
            at['ticks'] = True
        return at
    return sample


def draw_double(cv, rng, g, st, objects, name):
    """Double trait : d'abord toutes les voies en trait épais couleur mur, puis en trait clair par-dessus. Les carrefours
    s'ouvrent tout seuls. Un cul-de-sac se ferme en demi-cercle (`round`), au carré (`square`) ou à ras (`flat`)."""
    S = cv.S; rough = st.get('rough'); A = g.adj()
    jit, gj = (rough.get('thickness', [0.8, 1.25]), rough.get('gray', 14)) if isinstance(rough, dict) else ([0.8, 1.25], 14) if rough else ([1, 1], 0)
    cap = {}
    for n in A:
        if len(A[n]) == 1 and n not in g.open:
            m = next(iter(A[n]))
            cap[n] = val(rng, g.at(n, m).get('cap') or st.get('end_cap', 'round'))
    for (a, b), at in g.e.items():
        (ax, ay), (bx, by) = g.xy[a], g.xy[b]; L = g.length(a, b) or 1
        u = ((bx - ax) / L, (by - ay) / L)
        k = max(1, int(L / rough.get('every', 7) if isinstance(rough, dict) else L / 7)) if rough else 1
        for i in range(k):                              # par morceaux : l'épaisseur et le gris du trait varient
            wt = at['wall'] * rng.uniform(*jit)
            wd = (at['w'] + 2 * wt) * S
            dg = rng.randint(-gj, gj) if gj else 0     # le même écart sur les trois couleurs : un gris reste gris
            c = tuple(max(0, min(255, v + dg)) for v in at['color'])
            p, q = [ax + (bx - ax) * i / k, ay + (by - ay) * i / k], [ax + (bx - ax) * (i + 1) / k, ay + (by - ay) * (i + 1) / k]
            ends = [(p, a, -1) if i == 0 else (p, None, 0), (q, b, 1) if i == k - 1 else (q, None, 0)]
            for e, n, sg in ends:
                if n in cap and cap[n] == 'square':     # le mur du fond : le trait dépasse de son épaisseur
                    e[0] += sg * u[0] * wt; e[1] += sg * u[1] * wt
            cv.dr.line([cv.P(p), cv.P(q)], fill=c, width=int(round(wd)))
            for e, n, sg in ends:
                if n in cap and cap[n] != 'round':
                    continue
                x, y = cv.P(e); r = wd / 2
                cv.dr.ellipse([x - r, y - r, x + r, y + r], fill=c)
    for (a, b), at in g.e.items():
        wd = at['w'] * S; c = at['fill']
        pa, pb = g.xy[a], g.xy[b]
        for n, o in ((a, b), (b, a)):                    # une voie qui sort de la carte reste ouverte au bord
            if n in g.open:
                L = g.length(a, b) or 1
                ext = [g.xy[n][0] + (g.xy[n][0] - g.xy[o][0]) / L * 30, g.xy[n][1] + (g.xy[n][1] - g.xy[o][1]) / L * 30]
                cv.dr.line([cv.P(g.xy[n]), cv.P(ext)], fill=c, width=int(round(wd)))
        cv.dr.line([cv.P(pa), cv.P(pb)], fill=c, width=int(round(wd)))
        for n in (a, b):
            if n in cap and cap[n] != 'round':
                continue
            x, y = cv.P(g.xy[n]); r = wd / 2
            cv.dr.ellipse([x - r, y - r, x + r, y + r], fill=c)
    tk = st.get('ticks')
    if tk:                                              # épis de part et d'autre (galerie inondée…)
        for (a, b), at in g.e.items():
            if at.get('ticks') and rng.random() < tk.get('prob', 0.7):
                (ax, ay), (bx, by) = g.xy[a], g.xy[b]; L = g.length(a, b) or 1
                ux, uy = (bx - ax) / L, (by - ay) / L; ln = tk.get('length', 6.5)
                for t in (0.25, 0.75):
                    for s in (-1, 1):
                        px, py = ax + (bx - ax) * t, ay + (by - ay) * t
                        cv.line([(px, py), (px + (ux * 0.5 + s * -uy) * ln, py + (uy * 0.5 + s * ux) * ln)], col(rng, tk.get('color', 120)), tk.get('width', 1.6))
    ho = st.get('holes')
    if ho:                                              # petits trous dans le trait d'un mur
        eds = [k for k in g.e if g.length(*k) > 8]
        for _ in range(int(g.total() / ho.get('every', 320)) if eds else 0):
            a, b = rng.choice(eds); at = g.at(a, b)
            L = g.length(a, b); t = rng.uniform(0.2, 0.8)
            (ax, ay), (bx, by) = g.xy[a], g.xy[b]
            u = ((bx - ax) / L, (by - ay) / L); n = (-u[1], u[0]); sd = rng.choice((-1, 1)); off = at['w'] / 2 + at['wall'] / 2
            c = (ax + (bx - ax) * t + sd * n[0] * off, ay + (by - ay) * t + sd * n[1] * off)
            cv.rect(c, u, val(rng, ho.get('length', [1.0, 2.2])), at['wall'] * 1.5 + 1.2, col(rng, ho.get('color'), cv.paper))
            objects.append({'type': ho.get('name', 'trou'), 'role': 'trou', 'src': 'feature', 'layer': name, 'xy': [round(v, 1) for v in c]})


def draw_stroke(cv, rng, g, st, objects, name):
    """Trait simple, continu ou en tirets (`dash`: [plein, vide]), avec éventuellement un liseré (`casing`)."""
    dash = st.get('dash')
    for pas in (('casing',) if st.get('casing') else ()) + ('line',):
        for chain in g.chains():
            at = g.at(chain[0], chain[1])
            pts = [tuple(g.xy[n]) for n in chain]
            for end, o in ((0, 1), (-1, -2)):            # une voie qui sort de la carte va jusqu'au bord
                if chain[end] in g.open:
                    L = math.dist(pts[end], pts[o]) or 1
                    e = (pts[end][0] + (pts[end][0] - pts[o][0]) / L * 30, pts[end][1] + (pts[end][1] - pts[o][1]) / L * 30)
                    pts = [e] + pts if end == 0 else pts + [e]
            color, width = (col(rng, st['casing'].get('color', 90)), at['w'] + 2 * st['casing'].get('width', 1.0)) if pas == 'casing' else (at['color'], at['w'])
            if not dash or pas == 'casing':
                cv.line(pts, color, width, curve=True)
                for p in (pts[0], pts[-1]):
                    cv.dot(p, width / 2, color)
                continue
            on, off = dash; acc, draw, cur = 0.0, True, [pts[0]]
            for p, q in zip(pts, pts[1:]):
                L = math.dist(p, q); done = 0.0
                while L - done > 1e-6:
                    room = (on if draw else off) - acc
                    stepl = min(room, L - done); done += stepl; acc += stepl
                    pt = (p[0] + (q[0] - p[0]) * done / L, p[1] + (q[1] - p[1]) * done / L)
                    if draw:
                        cur.append(pt)
                    if acc >= (on if draw else off) - 1e-9:
                        if draw and len(cur) > 1:
                            cv.line(cur, color, width, curve=True)
                        draw, acc, cur = not draw, 0.0, [pt]
            if draw and len(cur) > 1:
                cv.line(cur, color, width, curve=True)


STYLES = {'double': draw_double, 'stroke': draw_stroke}


# ---- le fond -----------------------------------------------------------------------------------------------------------
def blob(rng, cx, cy, r, k=14, rough=0.35):
    return [(cx + r * (1 + rng.uniform(-rough, rough)) * math.cos(2 * math.pi * i / k),
             cy + r * (1 + rng.uniform(-rough, rough)) * math.sin(2 * math.pi * i / k)) for i in range(k)]


def bg_lines(cv, rng, b, th, objects, scale):
    for _ in range(round(val(rng, b.get('count', [70, 110])) * scale)):
        a = (th + rng.choice((0, math.pi / 2)) if rng.random() < b.get('grid', 0.67) else rng.uniform(0, math.pi)) + rng.gauss(0, 0.05)
        cx, cy = rng.uniform(0, cv.W), rng.uniform(0, cv.H); L = val(rng, b.get('length', [150.0, 900.0]))
        p, q = (cx - math.cos(a) * L / 2, cy - math.sin(a) * L / 2), (cx + math.cos(a) * L / 2, cy + math.sin(a) * L / 2)
        cv.line([p, q], col(rng, b.get('color', {'gray': [222, 236]})), val(rng, b.get('width', 1.3)))
        if b.get('truth'):
            objects.append({'type': b.get('name', 'ligne du fond'), 'role': b['truth'], 'src': 'fond', 'pts': [[round(v, 1) for v in p], [round(v, 1) for v in q]]})


def bg_rects(cv, rng, b, th, objects, scale):
    for _ in range(round(val(rng, b.get('count', [160, 240])) * scale)):
        a = th + rng.gauss(0, b.get('tilt', 0.08)) + (rng.uniform(0, math.pi) if rng.random() > b.get('grid', 1.0) else 0)
        cv.rect((rng.uniform(0, cv.W), rng.uniform(0, cv.H)), (math.cos(a), math.sin(a)), val(rng, b.get('length', [14.0, 110.0])), val(rng, b.get('thick', [10.0, 70.0])),
                col(rng, b.get('fill')), col(rng, b.get('outline')), val(rng, b.get('ow', 1.2)))


def bg_blobs(cv, rng, b, th, objects, scale):
    for _ in range(round(val(rng, b.get('count', [5, 9])) * scale)):
        poly = blob(rng, rng.uniform(0, cv.W), rng.uniform(0, cv.H), val(rng, b.get('r', [40.0, 150.0])), b.get('k', 14), b.get('rough', 0.35))
        cv.poly(poly, col(rng, b.get('fill')), col(rng, b.get('outline')), b.get('ow', 1.0))
        if b.get('truth'):
            objects.append({'type': b.get('name', 'tache'), 'role': b['truth'], 'src': 'fond', 'poly': [[round(v) for v in p] for p in poly]})


def bg_hatch(cv, rng, b, th, objects, scale):
    S = cv.S
    for _ in range(round(val(rng, b.get('count', [4, 7])) * scale)):
        poly = blob(rng, rng.uniform(60, cv.W - 60), rng.uniform(60, cv.H - 60), val(rng, b.get('r', [90.0, 260.0])), k=10, rough=0.3)
        xs = [p[0] for p in poly]; ys = [p[1] for p in poly]
        x0, y0 = max(0, int(min(xs)) - 1), max(0, int(min(ys)) - 1)          # on ne travaille que sur le rectangle de la zone
        x1, y1 = min(cv.W, int(max(xs)) + 2), min(cv.H, int(max(ys)) + 2)
        if x1 <= x0 or y1 <= y0:
            continue
        size = ((x1 - x0) * S, (y1 - y0) * S); L_ = lambda p: ((p[0] - x0) * S, (p[1] - y0) * S)
        mask = Image.new('L', size, 0)
        ImageDraw.Draw(mask).polygon([L_(p) for p in poly], fill=255)
        hat = Image.new('RGB', size, col(rng, b.get('fill'), cv.paper)); hd = ImageDraw.Draw(hat)
        a = rng.uniform(0, math.pi / 2); step = val(rng, b.get('step', [4.6, 5.6])); c_ = col(rng, b.get('color', 186))
        if b.get('align'):                              # quadrillage dans le sens du plan (et donc des rues, avec background_align)
            a = th + rng.gauss(0, 0.03)
        c = ((min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2); R = max(max(xs) - min(xs), max(ys) - min(ys))
        for ang in ((a, a + math.pi / 2) if b.get('cross', True) else (a,)):
            d, n = (math.cos(ang), math.sin(ang)), (-math.sin(ang), math.cos(ang))
            o = -R
            while o < R:
                hd.line([L_((c[0] + n[0] * o - d[0] * R, c[1] + n[1] * o - d[1] * R)), L_((c[0] + n[0] * o + d[0] * R, c[1] + n[1] * o + d[1] * R))],
                        fill=c_, width=max(1, int(b.get('width', 0.9) * S)))
                o += step
        hug = b.get('hug')
        if hug and hug.get('layer') in getattr(cv, 'nets', {}):
            # Le quadrillage s'arrête avant la voie et se ferme d'un trait qui longe son mur : entre le mur et ce trait, une
            # bande claire de quelques pixels, qui ressemble à une voie fine et n'en est pas une (vu sur la vraie carte).
            g = cv.nets[hug['layer']]; gap = val(rng, hug.get('gap', [2.0, 4.0])); bw = hug.get('width', 1.0)
            bc = col(rng, hug.get('color', 150)); pc = col(rng, hug.get('fill'), cv.paper)
            eds = [(k, at) for k, at in g.e.items() if not at.get('untraced') and at.get('kind') != 'niche'
                   and max(g.xy[k[0]][0], g.xy[k[1]][0]) >= x0 and min(g.xy[k[0]][0], g.xy[k[1]][0]) <= x1
                   and max(g.xy[k[0]][1], g.xy[k[1]][1]) >= y0 and min(g.xy[k[0]][1], g.xy[k[1]][1]) <= y1]
            dg = val(rng, hug.get('double'), 0.0)        # bordure en double trait (deux traits séparés de `double` px), vue sur la vraie carte
            passes = ((2 * gap + 2 * bw, bc), (2 * gap, pc))
            if dg:
                passes = ((2 * (gap + 2 * bw + dg), bc), (2 * (gap + bw + dg), pc)) + passes
            for extra, color in passes:
                for (u, v), at in eds:
                    wd = (at['w'] + 2 * at['wall'] + extra) * S
                    hd.line([L_(g.xy[u]), L_(g.xy[v])], fill=color, width=int(round(wd)))
                    for n in (u, v):
                        x, y = L_(g.xy[n]); r = wd / 2
                        hd.ellipse([x - r, y - r, x + r, y + r], fill=color)
        cv.im.paste(hat, (x0 * S, y0 * S), mask); cv.dr = ImageDraw.Draw(cv.im)
        if b.get('border') is not None:
            cv.line(poly + poly[:1], col(rng, b['border']), 1.0)
        if b.get('truth'):
            objects.append({'type': b.get('name', 'quadrillage'), 'role': b['truth'], 'src': 'fond', 'poly': [[round(v) for v in p] for p in poly]})


def bg_contours(cv, rng, b, th, objects, scale):
    """Courbes fermées emboîtées (courbes de niveau, limites…)."""
    for _ in range(round(val(rng, b.get('count', [3, 6])) * scale)):
        cx, cy = rng.uniform(0, cv.W), rng.uniform(0, cv.H); r = val(rng, b.get('r', [60.0, 260.0])); k = b.get('k', 56)
        waves = [(rng.uniform(0, b.get('rough', 0.3)) / j, j, rng.uniform(0, 2 * math.pi)) for j in range(2, 7)]      # un contour lisse : quelques ondulations
        base = [1 + sum(a_ * math.sin(j * 2 * math.pi * i / k + ph) for a_, j, ph in waves) for i in range(k)]
        c_ = col(rng, b.get('color', [190, 150, 110]))
        for j in range(val(rng, b.get('rings', [2, 5]))):
            rr = r * (1 - j * b.get('shrink', 0.2))
            if rr < 12:
                break
            poly = [(cx + rr * base[i] * math.cos(2 * math.pi * i / k), cy + rr * base[i] * math.sin(2 * math.pi * i / k)) for i in range(k)]
            cv.line(poly + poly[:1], c_, val(rng, b.get('width', 1.0)), curve=True)
            if b.get('truth'):
                objects.append({'type': b.get('name', 'courbe'), 'role': b['truth'], 'src': 'fond', 'pts': [[round(v, 1) for v in p] for p in poly + poly[:1]]})


def bg_front(cv, rng, b, th, objects, scale):
    """Une limite sinueuse le long d'un bord, avec un semis de points derrière (masse et front de taille)."""
    W, H = cv.W, cv.H
    side = rng.choice(('l', 'r')); frac = b.get('at', 0.1)
    front, o, v = [], 0.0, 0.0                           # un bord sinueux : marche au hasard lissée
    for y in range(-20, H + 30, 6):
        v = 0.9 * v + rng.gauss(0, 0.55); o = max(-45, min(45, o + v))
        front.append((W * (frac if side == 'l' else 1 - frac) + o, y))
    dots = b.get('dots', {})
    for _ in range(int(W * H / dots.get('per', 9000))):
        x = rng.uniform(0, W * frac) if side == 'l' else rng.uniform(W * (1 - frac), W)
        y = rng.uniform(0, H)
        if rng.random() < 0.5:
            cv.dot((x, y), dots.get('r', 0.9), col(rng, dots.get('color', 90)))
    cv.line(front, col(rng, b.get('color', [18, 22, 48])), b.get('width', 2.6), curve=True)
    if b.get('truth'):
        objects.append({'type': b.get('name', 'front'), 'role': b['truth'], 'src': 'fond', 'pts': [[round(v_, 1) for v_ in p] for p in front[::3]]})


BACKGROUNDS = {'lines': bg_lines, 'rects': bg_rects, 'blobs': bg_blobs, 'hatch': bg_hatch, 'contours': bg_contours, 'front': bg_front}


# ---- signes et étiquettes ----------------------------------------------------------------------------------------------
def anchors(rng, an, nets, W, H, objects, scale):
    """Où poser un signe : liste de (centre, direction, côté, contexte)."""
    t = an.get('type', 'free'); g = nets.get(an.get('layer'))
    out = []
    if t == 'free':
        m = an.get('margin', 10)
        return [((rng.uniform(m, W - m), rng.uniform(m, H - m)), (1.0, 0.0), None, {}) for _ in range(round(val(rng, an.get('count', 3)) * scale))]
    if g is None:
        sys.exit(f'signe : réseau inconnu {an.get("layer")!r} (connus : {", ".join(nets)})')
    A = g.adj(); skip_kinds = set(an.get('skip_kinds', ['ring', 'niche']))
    if t in ('beside', 'on'):
        ks = [k for k, at in g.e.items() if at.get('kind') not in skip_kinds and g.length(*k) > an.get('min_edge', 12) and at['w'] <= an.get('max_width', 1e9)]
        for _ in range(int(g.total() / an.get('every', 260)) if ks else 0):
            for _try in range(8):
                a, b = rng.choice(ks); at = g.at(a, b)
                L = g.length(a, b); f = rng.uniform(0.2, 0.8)
                (ax, ay), (bx, by) = g.xy[a], g.xy[b]
                u = ((bx - ax) / L, (by - ay) / L); n = (-u[1], u[0]); s = rng.choice((-1, 1))
                off = at['w'] / 2 + at['wall'] + an.get('gap', 1.9) if t == 'beside' else 0.0
                c = (ax + (bx - ax) * f + s * n[0] * off, ay + (by - ay) * f + s * n[1] * off)
                # ni dans une autre voie (remarque d'Antoine : une plaque au milieu d'un chemin n'existe pas), ni près d'un carrefour
                if t == 'beside' and (g.dist(c, {(a, b)}, off + 2)[0] < off - 0.8 or any(len(A[x]) >= 3 and math.dist(g.xy[x], c) < off + 6 for x in (a, b))):
                    continue
                da = val(rng, an.get('tilt', 0.0)) if isinstance(an.get('tilt'), list) else an.get('tilt', 0.0)
                d = (u[0] * math.cos(da) - u[1] * math.sin(da), u[0] * math.sin(da) + u[1] * math.cos(da))
                out.append((c, d, (s * n[0], s * n[1]) if t == 'beside' else None, {'at': at})); break
    elif t == 'end':
        for n in [n for n in A if len(A[n]) == 1 and n not in g.open]:
            m = next(iter(A[n])); at = g.at(n, m)
            if at.get('kind') in skip_kinds or rng.random() > an.get('prob', 0.2):
                continue
            L = g.length(n, m) or 1; u = ((g.xy[n][0] - g.xy[m][0]) / L, (g.xy[n][1] - g.xy[m][1]) / L)
            o = val(rng, an.get('offset', 0.0))
            out.append(((g.xy[n][0] + u[0] * o, g.xy[n][1] + u[1] * o), u, None, {'at': at}))
    elif t == 'node':
        for n in [n for n in A if len(A[n]) >= an.get('min_degree', 3)]:
            if rng.random() <= an.get('prob', 0.2) and not any(g.at(n, m).get('kind') in skip_kinds for m in A[n]):
                m = next(iter(A[n])); L = g.length(n, m) or 1
                out.append((tuple(g.xy[n]), ((g.xy[m][0] - g.xy[n][0]) / L, (g.xy[m][1] - g.xy[n][1]) / L), None, {'at': g.at(n, m)}))
    elif t == 'crossing':
        g2 = nets.get(an.get('with'))
        if g2 is None:
            sys.exit(f'signe : réseau inconnu {an.get("with")!r}')
        for (a, b), at in g.e.items():
            for (c_, d_) in g2.e:
                r = seg_inter(g.xy[a], g.xy[b], g2.xy[c_], g2.xy[d_])
                if r and rng.random() < an.get('prob', 0.4):
                    L = g.length(a, b) or 1
                    out.append(((g.xy[a][0] + (g.xy[b][0] - g.xy[a][0]) * r[0], g.xy[a][1] + (g.xy[b][1] - g.xy[a][1]) * r[0]),
                                ((g.xy[b][0] - g.xy[a][0]) / L, (g.xy[b][1] - g.xy[a][1]) / L), None, {'at': at}))
    else:
        sys.exit(f'signe : ancrage inconnu {t!r} (connus : free, beside, on, end, node, crossing)')
    sd = an.get('aside')
    if sd:                                              # parfois posé contre la voie plutôt que dessus (remarque d'Antoine)
        for i, (c, d, side, ctx) in enumerate(out):
            lr = local_rng(c, 'aside')
            if lr.random() < sd.get('prob', 0.5):
                at = ctx.get('at') or {}; k = lr.choice((-1, 1)) * (at.get('w', 0) / 2 + at.get('wall', 0) + sd.get('gap', 4.0))
                out[i] = ((c[0] - d[1] * k, c[1] + d[0] * k), d, side, ctx)
    return out


class Labels:
    """Pose les textes : cherche une place libre, de préférence hors des réseaux à suivre."""

    def __init__(self, cv, rng, nets, avoid, fonts):
        self.cv, self.rng, self.fonts, self.boxes, self.grid = cv, rng, fonts, [], {}
        for name in avoid:
            g = nets[name]
            for (a, b) in g.e:
                k = max(1, int(g.length(a, b) / 3))
                for i in range(k + 1):
                    q = (g.xy[a][0] + (g.xy[b][0] - g.xy[a][0]) * i / k, g.xy[a][1] + (g.xy[b][1] - g.xy[a][1]) * i / k)
                    self.grid.setdefault((int(q[0] // 40), int(q[1] // 40)), []).append(q)

    def on_net(self, box):
        n = 0
        for gx in range(int(box[0] // 40), int(box[2] // 40) + 1):
            for gy in range(int(box[1] // 40), int(box[3] // 40) + 1):
                n += sum(1 for q in self.grid.get((gx, gy), ()) if box[0] - 3 <= q[0] <= box[2] + 3 and box[1] - 3 <= q[1] <= box[3] + 3)
        return n

    def text_of(self, lb):
        t, rng = lb.get('texts', ['texte']), self.rng
        if lb.get('lines'):                             # un paragraphe : plusieurs lignes de mots tirés au hasard
            words = [w for part in t for w in (part if isinstance(part, list) else [part])]
            return '\n'.join(' '.join(rng.choice(words) for _ in range(val(rng, lb.get('words_per_line', [4, 9])))) for _ in range(val(rng, lb['lines'])))
        text = ' '.join(rng.choice(part) for part in t) if t and isinstance(t[0], list) else rng.choice(t)
        if ' ' in text and rng.random() < lb.get('two_lines', 0.0):
            text = text.replace(' ', '\n', 1)
        return text

    def place(self, lb, c, d, side, objects):
        cv, rng, S = self.cv, self.rng, self.cv.S
        text = self.text_of(lb)
        fonts = [local_rng(c, 'police').choice(lb['font_choice'])] if lb.get('font_choice') else (lb.get('fonts') or self.fonts)
        f = cv.font(val(rng, lb.get('size', [13.0, 17.0])) * S, fonts)
        color = col(rng, lb.get('color', [22, 28, 58])); name = lb.get('name', 'étiquette')
        if lb.get('along'):                             # écrit le long de la voie (nom de rue sur un plan de ville)
            text = text.replace('\n', ' '); ang = math.atan2(d[1], d[0])
            if math.cos(ang) < 0:
                ang += math.pi
            hw = int(lb.get('halo', 0) * S); halo = col(rng, lb.get('halo_color'), cv.paper)
            tb = cv.dr.textbbox((0, 0), text, font=f, stroke_width=hw)
            w, h = tb[2] - tb[0] + 4, tb[3] - tb[1] + 4
            tmp = Image.new('RGBA', (w, h), (0, 0, 0, 0))
            ImageDraw.Draw(tmp).text((2 - tb[0], 2 - tb[1]), text, font=f, fill=color + (255,), stroke_width=hw, stroke_fill=halo + (255,))
            rot = tmp.rotate(-math.degrees(ang), expand=True, resample=Image.BICUBIC)
            box = [c[0] - rot.width / S / 2, c[1] - rot.height / S / 2, c[0] + rot.width / S / 2, c[1] + rot.height / S / 2]
            if box[0] < 2 or box[1] < 2 or box[2] > cv.W - 2 or box[3] > cv.H - 2 or any(not (box[2] < o[0] or o[2] < box[0] or box[3] < o[1] or o[3] < box[1]) for o in self.boxes):
                return                                  # hors de la carte, ou sur un autre texte
            self.boxes.append(box)
            cv.im.paste(rot, (int(c[0] * S - rot.width / 2), int(c[1] * S - rot.height / 2)), rot); cv.dr = ImageDraw.Draw(cv.im)
            u, n = (math.cos(ang), math.sin(ang)), (-math.sin(ang), math.cos(ang)); hl, ht = w / S / 2, h / S / 2
            objects.append({'type': name, 'role': 'zone', 'src': 'sign', 'texte': text,
                            'poly': [[round(c[0] + u[0] * a * hl + n[0] * b * ht, 1), round(c[1] + u[1] * a * hl + n[1] * b * ht, 1)] for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]})
            return
        tb = cv.dr.multiline_textbbox((0, 0), text, font=f, align=lb.get('align', 'center'), spacing=0)
        tw, th_ = (tb[2] - tb[0]) / S, (tb[3] - tb[1]) / S
        rot = val(local_rng(c, 'angle'), lb.get('angle'), 0.0)      # texte penché (radians) : sur la vraie carte, les noms suivent les galeries
        if rot:
            tw0, th0 = tw, th_
            tw, th_ = abs(tw0 * math.cos(rot)) + abs(th0 * math.sin(rot)), abs(tw0 * math.sin(rot)) + abs(th0 * math.cos(rot))
        dist = lb.get('dist', [34.0, 85.0]); best = None
        for _ in range(40):                              # l'étiquette cherche une place libre près de son signe, de son côté
            if not dist:
                cx, cy = (c if best is None else (rng.uniform(tw / 2 + 6, cv.W - tw / 2 - 6), rng.uniform(th_ / 2 + 6, cv.H - th_ / 2 - 6)))
            else:
                dd = val(rng, dist); an = (math.atan2(side[1], side[0]) + rng.uniform(-1.1, 1.1)) if side else rng.uniform(0, 2 * math.pi)
                cx, cy = c[0] + dd * math.cos(an), c[1] + dd * math.sin(an)
            box = [cx - tw / 2, cy - th_ / 2, cx + tw / 2, cy + th_ / 2]
            if box[0] < 4 or box[1] < 4 or box[2] > cv.W - 4 or box[3] > cv.H - 4:
                continue
            clash = 1000 * sum(1 for o in self.boxes if not (box[2] < o[0] or o[2] < box[0] or box[3] < o[1] or o[3] < box[1])) + (self.on_net(box) if lb.get('off_network', True) else 0)
            if best is None or clash < best[0]:
                best = (clash, box, (cx, cy))
            if clash == 0:
                break
        if best is None:
            return
        _, box, (cx, cy) = best
        self.boxes.append(box)
        if rot:
            tmp = Image.new('RGBA', (int(tb[2] - tb[0]) + 4, int(tb[3] - tb[1]) + 4), (0, 0, 0, 0))
            ImageDraw.Draw(tmp).multiline_text((2 - tb[0], 2 - tb[1]), text, fill=color + (255,), font=f, align=lb.get('align', 'center'), spacing=0)
            tmp = tmp.rotate(-math.degrees(rot), expand=True, resample=Image.BICUBIC)
            cv.im.paste(tmp, (int(cx * S - tmp.width / 2), int(cy * S - tmp.height / 2)), tmp); cv.dr = ImageDraw.Draw(cv.im)
        else:
            cv.dr.multiline_text(cv.P((box[0] - tb[0] / S, box[1] - tb[1] / S)), text, fill=color, font=f, align=lb.get('align', 'center'), spacing=0)
        objects.append({'type': name, 'role': 'zone', 'src': 'sign', 'box': [round(v, 1) for v in box], 'texte': text.replace('\n', ' ')})
        ld = lb.get('leader')
        if ld and dist:                                 # le trait de rappel : une courbe du bord de l'étiquette au signe
            sx = min(max(c[0], box[0]), box[2]); sy = min(max(c[1], box[1]), box[3])
            start = (sx + (sx - cx) * 0.08, sy + (sy - cy) * 0.08)
            mid = ((start[0] + c[0]) / 2, (start[1] + c[1]) / 2)
            dl = math.dist(start, c) or 1; k = rng.uniform(-1, 1) * ld.get('bend', 0.3) * dl
            ctrl = (mid[0] - (c[1] - start[1]) / dl * k, mid[1] + (c[0] - start[0]) / dl * k)
            curve = [((1 - t) ** 2 * start[0] + 2 * (1 - t) * t * ctrl[0] + t ** 2 * c[0],
                      (1 - t) ** 2 * start[1] + 2 * (1 - t) * t * ctrl[1] + t ** 2 * c[1]) for t in [i / 14 for i in range(15)]][:-1]
            cv.line(curve, col(rng, ld.get('color', [12, 12, 18])), ld.get('width', 1.7), curve=True)
            objects.append({'type': ld.get('name', 'trait de rappel'), 'role': 'ligne', 'src': 'sign', 'pts': [[round(v, 1) for v in p] for p in curve]})


# ---- la carte ----------------------------------------------------------------------------------------------------------
def generate(profile, seed, W, H):
    rng = random.Random(seed)
    ref = profile.get('size', [1600, 1200]); scale = W * H / (ref[0] * ref[1])
    rd = profile.get('render', {})
    cv = Canvas(W, H, rd.get('supersample', 4), col(rng, profile.get('paper', 255)))
    cv.paper = col(rng, profile.get('paper', 255))
    objects, nets, roles = [], {}, {}
    for ly in profile['layers']:                        # 1. les réseaux
        lay = ly['layout']
        if lay['type'] not in LAYOUTS:
            sys.exit(f'tracé inconnu {lay["type"]!r} (connus : {", ".join(LAYOUTS)})')
        g = LAYOUTS[lay['type']](rng, W, H, lay, style_sampler(rng, ly['style']), scale)
        tidy(rng, g, lay, W, H)
        mark = len(objects)
        for f in ly.get('features', []):
            if f['type'] not in FEATURES:
                sys.exit(f'feature inconnue {f["type"]!r} (connues : {", ".join(FEATURES)})')
            FEATURES[f['type']](rng, g, f, W, H, objects, scale)
        for o in objects[mark:]:
            o['layer'] = ly['name']
        nets[ly['name']] = g; roles[ly['name']] = ly.get('role', 'cible')
    cv.nets = nets
    th = rng.uniform(0, math.pi)                        # 2. le fond
    if profile.get('background_align'):                 # le plan du fond suit les directions des rues du réseau nommé
        th = next((ly['layout'].get('_theta', th) for ly in profile['layers'] if ly['name'] == profile['background_align']), th)
    for b in profile.get('background', []):
        if b['type'] not in BACKGROUNDS:
            sys.exit(f'fond inconnu {b["type"]!r} (connus : {", ".join(BACKGROUNDS)})')
        BACKGROUNDS[b['type']](cv, rng, b, th, objects, scale)
    for ly in profile['layers']:                        # 3. les réseaux, du dessous vers le dessus, puis leurs signes propres
        st = ly['style']
        if st.get('type', 'double') not in STYLES:
            sys.exit(f'style inconnu {st.get("type")!r} (connus : {", ".join(STYLES)})')
        STYLES[st.get('type', 'double')](cv, rng, nets[ly['name']], st, objects, ly['name'])
        for o in objects:
            if o.get('layer') == ly['name'] and '_shape' in o:
                at = o.get('_at') or {}
                env = {'full': at.get('w', 0) + 2 * at.get('wall', 0), 'w': at.get('w', 0), 'wall_color': at.get('color')}
                draw_shape(cv, rng, o['_shape'], o['xy'], o['_dir'], env)
    targets = [n for n, r in roles.items() if r == 'cible']
    labels = Labels(cv, rng, nets, targets, profile.get('fonts'))
    for sg in profile.get('signs', []):                 # 4. les signes et leurs étiquettes
        for c, d, side, ctx in anchors(rng, sg.get('anchor', {}), nets, W, H, objects, scale):
            v = local_rng(c, sg['name']).choices(sg['variants'], [x.get('weight', 1) for x in sg['variants']])[0] if sg.get('variants') else sg
            at = ctx.get('at') or {}
            draw_shape(cv, rng, v.get('shape', []), c, d, {'full': at.get('w', 0) + 2 * at.get('wall', 0), 'w': at.get('w', 0), 'wall_color': at.get('color')})
            if v.get('shape'):
                o = {'type': sg['name'], 'role': sg.get('role', 'obstacle'), 'src': 'sign', 'xy': [round(c[0], 1), round(c[1], 1)], 'r': sg.get('r', 7.0)}
                if sg.get('variants'):
                    o['sorte'] = v.get('name')
                objects.append(o)
            if sg.get('label'):
                labels.place(sg['label'], c, d, side, objects)
    for o in objects:
        for k in [k for k in o if k.startswith('_')]:
            del o[k]

    # 5. les pixels : réduction, flou, papier, bruit
    resample = {'lanczos': Image.LANCZOS, 'bicubic': Image.BICUBIC, 'box': Image.BOX, 'bilinear': Image.BILINEAR}[rd.get('resample', 'lanczos')]
    out = cv.im.resize((W, H), resample)
    if rd.get('blur', 0) > 0:
        out = out.filter(ImageFilter.GaussianBlur(rd['blur']))
    if rd.get('noise', 0) > 0 or rd.get('noise_ink', 0) > 0 or rd.get('paper_var', 0) > 0:
        import numpy as np
        a = np.asarray(out).astype(np.float32)
        nrng = np.random.default_rng(seed)
        if rd.get('paper_var', 0) > 0:                   # papier inégal : une variation lente de la teinte
            low = Image.fromarray((nrng.normal(128, 40, (max(2, H // 160), max(2, W // 160)))).clip(0, 255).astype(np.uint8)).resize((W, H), Image.BICUBIC)
            a += ((np.asarray(low).astype(np.float32) - 128) / 40 * rd['paper_var'])[..., None]
        a += nrng.normal(0, rd.get('noise', 0) or 1e-9, a.shape[:2])[..., None] + nrng.normal(0, rd.get('noise_ink', 0) or 1e-9, a.shape[:2])[..., None] * (a.mean(2, keepdims=True) < 215)
        out = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    return out, nets, roles, objects


def write(out_dir, name, profile, seed, im, nets, roles, objects, fmt=None):
    rd = profile.get('render', {}); fmt = fmt or rd.get('format', 'jpg')
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f'{name}.{fmt}')
    if fmt == 'png':
        im.save(path)
    else:
        im.save(path, quality=rd.get('jpeg', 90), subsampling={'4:4:4': 0, '4:2:2': 1, '4:2:0': 2}[rd.get('subsampling', '4:2:0')])
    target = next(n for n, r in roles.items() if r == 'cible')
    W, H = im.size
    nets = {n: net.traced().clip(W, H) for n, net in nets.items()}
    g = nets[target]; ud = g.to_dict()
    mapinfo = {'id': name, 'name': f'Carte synthétique « {profile.get("name", "?")} » (graine {seed})', 'width': W, 'height': H}
    xs = [n['x'] for n in ud['nodes']] or [0]; ys = [n['y'] for n in ud['nodes']] or [0]
    zones = {'format': 'maptracer-zones/1', 'rev': 1, 'name': name, 'map': mapinfo, 'seeds': [],
             'provenance': {'mode': 'synth', 'seed': seed, 'generator': 'tools/synth.py', 'profile': profile.get('name')},
             'zones': [{'id': 1, 'bbox': [min(xs) - 32, min(ys) - 32, max(xs) + 32, max(ys) + 32], 'nodes': ud['nodes'], 'edges': ud['edges']}]}
    json.dump(zones, open(os.path.join(out_dir, name + '.mapzones.json'), 'w', encoding='utf-8'), ensure_ascii=False)
    layers = {}
    for n, net in nets.items():
        layers[n] = net.to_dict() | {'role': roles[n], 'attrs': {f'{a}-{b}': {k: (round(v, 2) if isinstance(v, float) else v) for k, v in d.items() if k in ('w', 'wall', 'kind') and v is not None}
                                                                 for (a, b), d in net.e.items()}}
    truth = {'format': TRUTH_FORMAT, 'map': mapinfo, 'seed': seed, 'image': os.path.basename(path), 'profile': profile.get('name'), 'target': target,
             'layers': layers, 'objects': objects, 'profile_doc': profile}
    json.dump(truth, open(os.path.join(out_dir, name + '.truth.json'), 'w', encoding='utf-8'), ensure_ascii=False)
    A = g.adj(); cnt = {}
    for o in objects:
        cnt[o['type']] = cnt.get(o['type'], 0) + 1
    print(f'{path} : {W}×{H} px, profil « {profile.get("name")} », {g.total():.0f} px de « {target} », '
          f'{sum(1 for n in A if len(A[n]) >= 3)} carrefours, {sum(1 for n in A if len(A[n]) == 1 and n not in g.open)} culs-de-sac ; '
          + ', '.join(f'{v} {k}' for k, v in sorted(cnt.items()) if v < 400))
    return path


# ---- mesurer une carte, vraie ou fausse, pour régler un profil dessus --------------------------------------------------
JPEG_LUMA = [16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51, 87, 80, 62,
             18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92, 49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99]


def measure(image, zones=None, limit=4000):
    """Ce qui se mesure sur une image de carte : les pixels (netteté, bruit, compression, papier) et, avec une annotation
    du réseau, le trait (largeur de la voie, épaisseur et gris du mur) et la forme du réseau (virages, carrefours,
    culs-de-sac). À lancer sur la vraie carte puis sur une fausse : un profil est bien réglé quand les deux se ressemblent."""
    import numpy as np
    from scipy.ndimage import map_coordinates, maximum_filter, minimum_filter, median_filter
    import mt_graph as G
    Image.MAX_IMAGE_PIXELS = None
    im = Image.open(image)
    rep = {'image': image, 'taille': list(im.size)}
    if im.format == 'JPEG':
        from PIL import JpegImagePlugin
        q = im.quantization.get(0)
        if q:
            sc = sum(q) / sum(JPEG_LUMA) * 100
            rep['jpeg'] = {'qualité estimée': int(round((200 - sc) / 2 if sc <= 100 else 5000 / sc)),
                           'sous-échantillonnage': {0: '4:4:4', 1: '4:2:2', 2: '4:2:0'}.get(JpegImagePlugin.get_sampling(im), '?')}
    rgb = im.convert('RGB')
    if rgb.width * rgb.height > 6e6:                    # un extrait du centre suffit pour les pixels
        cx, cy = rgb.width // 2, rgb.height // 2
        crop = rgb.crop((cx - 1200, cy - 1200, cx + 1200, cy + 1200))
    else:
        crop = rgb
    a = np.asarray(crop).astype(np.float32); gray = a.mean(2)
    binned = (np.asarray(crop) // 4).reshape(-1, 3)
    vals, counts = np.unique(binned, axis=0, return_counts=True)
    paper = vals[counts.argmax()] * 4 + 2
    rep['papier'] = [int(v) for v in paper]
    hi, lo = maximum_filter(gray, 5), minimum_filter(gray, 5)
    flat = (hi - lo) <= 12
    rep['bruit (écart-type sur les aplats)'] = round(float(np.std((gray - median_filter(gray, 3))[flat])), 2) if flat.any() else None
    step = np.maximum(np.abs(np.diff(gray, axis=1, prepend=gray[:, :1])), np.abs(np.diff(gray, axis=0, prepend=gray[:1])))
    edge = (hi - lo) >= 80
    if edge.any():
        stiff = (maximum_filter(step, 5) / np.maximum(hi - lo, 1))[edge]
        rep['raideur des bords (1 = net au pixel)'] = round(float(np.median(stiff)), 2)
    ink = gray[gray < gray.max() - 60]
    if len(ink):
        rep['encre (gris p10, médiane)'] = [int(np.percentile(ink, 10)), int(np.median(ink))]
        rep['part d\'encre'] = round(float(len(ink) / gray.size), 3)
    sat = a.max(2) - a.min(2)
    rep['part de pixels colorés'] = round(float((sat > 24).mean()), 3)
    if zones:
        full = np.asarray(rgb.convert('L')).astype(np.float32)
        graphs = [t[1] for t in G.load_graphs(zones)[1]]
        xs = np.arange(-9, 9 + 1e-9, 0.25); c0 = len(xs) // 2
        rng = np.random.default_rng(0); rows = []; strokes = []
        for g in graphs:
            edges = list(g.edges); rng.shuffle(edges)
            for a_, b_ in edges[:limit]:
                (ax, ay), (bx, by) = g.xy(a_), g.xy(b_); L = math.hypot(bx - ax, by - ay)
                if L < 3:
                    continue
                n = (-(by - ay) / L, (bx - ax) / L); cx, cy = (ax + bx) / 2, (ay + by) / 2
                p = map_coordinates(full, [cy + n[1] * xs, cx + n[0] * xs], order=1, mode='nearest')
                i = c0 - 8 + int(np.argmax(p[c0 - 8:c0 + 9])); fill = p[i]; sides = []
                j0 = c0 - 8 + int(np.argmin(p[c0 - 8:c0 + 9]))
                if p[j0] < min(p[0], p[-1]) - 40 and abs(xs[j0]) < abs(xs[i]):      # un trait simple : le sombre est au centre
                    hl = (p[j0] + max(p[0], p[-1])) / 2; k1 = k2 = j0
                    while k1 > 0 and p[k1] < hl: k1 -= 1
                    while k2 < len(p) - 1 and p[k2] < hl: k2 += 1
                    strokes.append((xs[k2] - xs[k1], p[j0])); continue
                for sg in (-1, 1):
                    j = i
                    while 0 < j + sg < len(p) - 1 and p[j + sg] <= p[j] + 1: j += sg
                    if fill - p[j] < 40 or abs(xs[j] - xs[i]) > 8:
                        sides = None; break
                    hl = (fill + p[j]) / 2; k = i
                    while p[k] > hl: k += sg
                    k2 = j
                    while 0 < k2 + sg < len(p) - 1 and p[k2] < hl: k2 += sg
                    sides.append((xs[k], xs[k2], p[j]))
                if sides:
                    rows.append((sides[1][0] - sides[0][0], abs(sides[0][1] - sides[0][0]), abs(sides[1][1] - sides[1][0]), sides[0][2], sides[1][2], fill))
        pct = lambda v: [round(float(x), 1) for x in np.percentile(v, [10, 50, 90])]
        if len(rows) >= 20:
            r = np.array(rows)
            rep['trait (double), p10 · médiane · p90'] = {'profils lus': len(r), 'largeur intérieure': pct(r[:, 0]), 'épaisseur du mur': pct(np.concatenate([r[:, 1], r[:, 2]])),
                                                          'gris du mur': pct(np.concatenate([r[:, 3], r[:, 4]])), 'clair de l\'intérieur': pct(r[:, 5])}
        if len(strokes) >= 20:
            s = np.array(strokes)
            rep['trait (simple), p10 · médiane · p90'] = {'profils lus': len(s), 'épaisseur': pct(s[:, 0]), 'gris': pct(s[:, 1])}
        tot = sum(g.length(a_, b_) for g in graphs for a_, b_ in g.edges)
        deg = [g.degree(n) for g in graphs for n in g.nodes]
        turns = []
        for g in graphs:                                # virage par pas de 18 px le long des voies
            seen = set()
            for s in [n for n in g.nodes if g.degree(n) != 2]:
                for m in g.adj[s]:
                    if (s, m) in seen:
                        continue
                    ch = [s, m]; seen.add((s, m))
                    while g.degree(ch[-1]) == 2:
                        nx = next(w for w in g.adj[ch[-1]] if w != ch[-2]); seen.add((ch[-1], nx)); ch.append(nx)
                    seen.add((ch[-1], ch[-2]))
                    pts = [g.xy(n) for n in ch]; res = [pts[0]]; acc = 0.0
                    for p_, q_ in zip(pts, pts[1:]):
                        L = math.dist(p_, q_); d = 18 - acc
                        while d <= L:
                            res.append((p_[0] + (q_[0] - p_[0]) * d / L, p_[1] + (q_[1] - p_[1]) * d / L)); d += 18
                        acc = (acc + L) % 18
                    hs = [math.atan2(q_[1] - p_[1], q_[0] - p_[0]) for p_, q_ in zip(res, res[1:])]
                    turns += [abs((h2 - h1 + math.pi) % (2 * math.pi) - math.pi) for h1, h2 in zip(hs, hs[1:])]
        rep['réseau annoté'] = {'longueur (px)': int(tot), 'carrefours pour 1000 px': round(1000 * sum(1 for d in deg if d >= 3) / max(tot, 1), 2),
                                'bouts pour 1000 px': round(1000 * sum(1 for d in deg if d == 1) / max(tot, 1), 2),
                                'virage par pas de 18 px (rad) : médiane, p90': [round(float(np.median(turns)), 3), round(float(np.percentile(turns, 90)), 3)] if turns else None,
                                'part des pas presque droits (< 0,05 rad)': round(float(np.mean(np.array(turns) < 0.05)), 2) if turns else None}
    return rep


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('out', nargs='?', help='dossier de sortie')
    ap.add_argument('--profile', default='nexus', help='nom d\'un profil de data/synth/profiles, ou chemin d\'un fichier')
    ap.add_argument('--seed', type=int, default=1); ap.add_argument('--size', help='LxH (défaut : la taille du profil)')
    ap.add_argument('--count', type=int, default=1, help='nombre de cartes, graines seed, seed+1…')
    ap.add_argument('--name', help='nom de la carte (défaut <profil>-<graine sur 3 chiffres>)')
    ap.add_argument('--set', action='append', default=[], metavar='chemin=valeur', help='changer une valeur du profil pour cette génération')
    ap.add_argument('--format', choices=('jpg', 'png'))
    ap.add_argument('--list', action='store_true', help='lister les profils')
    ap.add_argument('--measure', metavar='IMAGE', help='mesurer une carte (pixels ; trait et réseau avec --zones)')
    ap.add_argument('--zones', help='avec --measure : annotation du réseau (projet, fichier de zones)')
    args = ap.parse_args()
    if args.list:
        for n in list_profiles():
            p = load_profile(n)
            print(f'{n:16s} {p.get("title", "")}')
        return
    if args.measure:
        print(json.dumps(measure(args.measure, args.zones), ensure_ascii=False, indent=1)); return
    if not args.out:
        ap.error('donner un dossier de sortie')
    profile = load_profile(args.profile)
    for s in args.set:
        k, _, v = s.partition('=')
        try:
            v = json.loads(v)
        except ValueError:
            pass
        set_path(profile, k, v)
    W, H = [int(v) for v in args.size.lower().split('x')] if args.size else profile.get('size', [1600, 1200])
    for seed in range(args.seed, args.seed + args.count):
        name = (args.name if args.count == 1 else None) or f'{args.name or profile.get("name", "synth")}-{seed:03d}'
        im, nets, roles, objects = generate(copy.deepcopy(profile), seed, W, H)
        write(args.out, name, profile, seed, im, nets, roles, objects, args.format)


if __name__ == '__main__':
    main()
