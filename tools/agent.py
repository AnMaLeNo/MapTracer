#!/usr/bin/env python3
"""Annotation par un agent IA : l'agent regarde des tuiles de la carte, dit où passent les galeries, l'outil fait le reste.

L'app (app/) est faite pour une main et un œil humains : clic au pixel, vue qui suit le curseur. Un agent IA lit bien
la carte (galeries, carrefours, culs-de-sac, étiquettes) mais vise mal — écart médian 2 px, jusqu'à 7 px, sur des
galeries de 3 px. Cet outil lui donne donc une autre prise :

  voir      `view` rend une tuile agrandie avec ses coordonnées carte en marge et une croix tous les 20 px ;
  dire      `path` reçoit des points approximatifs ; tools/snap.py en fait un tracé centré dans la galerie, raccordé
            à ce qui est déjà tracé (carrefours créés là où les tracés se rejoignent ou se croisent) ;
  vérifier  chaque commande rend l'image de ce qu'elle a fait ; `check` cherche les défauts mesurables (mur traversé,
            raccord manqué, bout pendant) ; `audit` fait rejouer l'annotation par un modèle ; `bench` la compare à une
            annotation humaine ;
  demander  `flag` pose une question à l'humain, `cards` tire des fenêtres au hasard : la page app/review.html les
            montre une par une ; l'humain répond d'une touche ou pose des marques typées (cul-de-sac, galerie
            manquante, tracé hors galerie…), `review` les lit, `marks` les confronte au tracé et les applique ;
  livrer    `export` écrit un fichier de zones maptracer-zones/1, lu tel quel par oracle.py et trace.py.

Une session est un journal d'événements rejouable (data/agent/<nom>.agent.json), comme un projet de l'app : annuler,
c'est retirer le dernier événement. Tout l'état est dans ce fichier : une autre session d'agent peut reprendre.

    python3 tools/agent.py new sud-test --note "holdout 1, annotation à l'aveugle"
    python3 tools/agent.py view sud-test --at 4620,3300
    python3 tools/agent.py path sud-test 4508,3200 4553,3226 4600,3249 4703,3296
    python3 tools/agent.py check sud-test
Mode d'emploi complet : docs/AGENT.md.
"""
import argparse, datetime, json, math, os, random, subprocess, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import mt_graph as G
import snap as SN

Image.MAX_IMAGE_PIXELS = None
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SESS_DIR = os.path.join(ROOT, 'data', 'agent')
# lots de cartes à valider : dans le dépôt par défaut ; MAPTRACER_REVIEWS désigne le dossier que lit le serveur quand la
# page de validation est servie par une autre installation (la production) que celle où l'agent travaille
REVIEW_DIR = os.environ.get('MAPTRACER_REVIEWS') or os.path.join(SESS_DIR, 'reviews')
OUT_DIR = os.path.join(ROOT, 'out', 'agent')
FORMAT, REVIEW_FORMAT = 'maptracer-agent/1', 'maptracer-review/2'

ON_TOL = 2.0          # un pixel du nouveau chemin à ≤ ON_TOL px du graphe existant est « déjà tracé »
NODE_TOL = 3.0        # un raccord se fait à ≤ 2·NODE_TOL px du graphe ; un bout se raccorde à un nœud à ≤ NODE_TOL px
MERGE_TOL = 1.5       # raccord : on réutilise un nœud existant à ≤ MERGE_TOL px du point de raccord plutôt que de couper l'arête
JOIN_R = 6.0          # un bout de chemin donné à ≤ JOIN_R px d'un tracé existant veut dire « je pars de / j'arrive sur ce tracé »
STUB = 6.0            # un bout ouvert de moins de STUB px sur un carrefour est un moignon : retiré
MERGE_X = 5.0         # deux carrefours voisins à moins de MERGE_X px sont fusionnés (croisement en biais)
DARK_WALL = 130       # contrôle : franchir un trait plus sombre que ce gris est un défaut « !! », plus pâle un simple « ! »
MIN_RUN = 3           # un tronçon nouveau de moins de MIN_RUN px n'est pas créé
SIMPLIFY = 0.5

C_AGENT, C_NEW, C_REF, C_MODEL = (235, 0, 150), (0, 170, 60), (30, 90, 255), (255, 60, 30)
C_INTER, C_END, C_OPEN, C_FLAG = (255, 140, 0), (220, 0, 0), (0, 170, 210), (150, 0, 220)


# ---- carte et session --------------------------------------------------------------------------------------------------
def rel(path):
    return os.path.relpath(path, ROOT)


def git_commit():
    try:
        return subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], cwd=ROOT, capture_output=True, text=True, timeout=5).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def load_map(map_id=None):
    maps = json.load(open(os.path.join(ROOT, 'maps', 'index.json'), encoding='utf-8'))
    m = next((m for m in maps if m['id'] == map_id), None) if map_id else maps[0]
    if m is None:
        raise SystemExit(f'carte inconnue : {map_id} (maps/index.json : {", ".join(x["id"] for x in maps)})')
    img = Image.open(os.path.join(ROOT, m['url'])).convert('RGB')
    info = {'id': m['id'], 'name': m.get('name'), 'url': m['url'], 'width': img.width, 'height': img.height}
    if m.get('georef'):
        info['georef'] = json.load(open(os.path.join(ROOT, m['georef']), encoding='utf-8'))
    return img, info


def sess_path(name):
    return name if name.endswith('.json') else os.path.join(SESS_DIR, f'{name}.agent.json')


def load_session(name):
    p = sess_path(name)
    if not os.path.isfile(p):
        raise SystemExit(f'session inconnue : {rel(p)} (créez-la avec `agent.py new {name}`)')
    doc = json.load(open(p, encoding='utf-8'))
    assert doc.get('format') == FORMAT, f'format inattendu : {doc.get("format")}'
    return doc


def save_session(name, doc):
    p = sess_path(name)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = p + '.tmp'
    json.dump(doc, open(tmp, 'w', encoding='utf-8'), ensure_ascii=False, indent=None, separators=(',', ':'))
    os.replace(tmp, p)


def out_dir(name):
    d = os.path.join(OUT_DIR, os.path.basename(sess_path(name)).replace('.agent.json', ''))
    os.makedirs(d, exist_ok=True)
    return d


# ---- graphe : rejouer le journal ---------------------------------------------------------------------------------------
def attach(g, x, y):
    """Nœud du graphe où raccorder (x, y) : le point de l'arête la plus proche (l'arête y est coupée), ou le nœud
    existant s'il est à ≤ MERGE_TOL px de ce point."""
    pr = g.project(x, y)
    if pr is None or pr[0] > 2 * NODE_TOL:
        return g.add_node(x, y)
    _, a, b, t = pr
    jx, jy = g.lerp(a, b, t)
    nn = g.nearest_node(jx, jy)
    if nn[0] <= MERGE_TOL:
        return nn[1]
    return g.split_edge(a, b, jx, jy, 'normal')


def own_edges(g, n, reach=25.0):
    """Arêtes (orientées) de la galerie du nœud n, sur `reach` px le long du graphe : son propre voisinage."""
    excl, seen, stack = set(), {n: 0.0}, [n]
    while stack:
        u = stack.pop()
        for w in g.adj[u]:
            excl.add((u, w))
            d = seen[u] + g.length(u, w)
            if d < reach and (w not in seen or d < seen[w]):
                seen[w] = d; stack.append(w)
    return excl


def join_target(g, n, reach=6.0):
    """Où raccorder le bout n : (distance, a, b, t) sur l'arête d'un autre tracé à ≤ reach px, sinon None."""
    pr = g.project(*g.xy(n), exclude_edges=own_edges(g, n))
    return pr if pr and pr[0] <= reach else None


def do_join(g, n, reach=8.0):
    pr = join_target(g, n, reach)
    if pr is None:
        return None
    _, a, b, t = pr
    jx, jy = g.lerp(a, b, t)
    tgt = next((m for m in (a, b) if math.dist(g.xy(m), (jx, jy)) <= NODE_TOL), None)
    if tgt is None:
        tgt = g.split_edge(a, b, jx, jy, 'normal')
    g.add_edge(n, tgt)
    return tgt


def add_run(g, run):
    """Ajoute un tronçon (polyligne) ; ses bouts marqués a0 / a1 se raccordent au graphe existant. Renvoie ses nœuds."""
    pts = run['pts']
    ids = []
    first = attach(g, *pts[0]) if run.get('a0') and g.nodes else g.add_node(*pts[0])
    ids.append(first)
    inner = pts[1:-1]
    last = attach(g, *pts[-1]) if run.get('a1') and len(g.nodes) > 1 else None
    for x, y in inner:
        n = g.add_node(x, y); g.add_edge(ids[-1], n); ids.append(n)
    if last is None:
        last = g.add_node(*pts[-1])
    if last != ids[-1]:
        g.add_edge(ids[-1], last); ids.append(last)
    return ids


def replay(doc, upto=None):
    """Graphe de la session (kinds à jour), questions ouvertes, tuiles. Les nœuds retirés ne reviennent pas."""
    g = G.Graph()
    g.frozen = []        # points où l'humain a coupé ou retiré du tracé : aucun raccord automatique n'y revient
    ends, flags, tiles = set(), {}, {'plan': None, 'done': []}
    last_ids = []
    for ev in doc['events'][:upto]:
        t = ev['t']
        if t == 'path':
            last_ids = []
            for i, run in enumerate(ev['runs']):
                ids = add_run(g, run); last_ids.append(ids)
            if ev.get('end0') and last_ids:
                ends.add(last_ids[0][0])
            if ev.get('end1') and last_ids:
                ends.add(last_ids[-1][-1])
        elif t == 'end':
            ends.add(ev['node'])
        elif t == 'open':
            ends.discard(ev['node'])
        elif t == 'rm':
            for n in ev['nodes']:
                if n in g.nodes:
                    for m in list(g.adj[n]):
                        g.remove_edge(n, m)
                    del g.nodes[n]; del g.adj[n]; ends.discard(n)
        elif t == 'rm_box':
            x0, y0, x1, y1 = ev['box']
            for n in [n for n, p in g.nodes.items() if x0 <= p['x'] <= x1 and y0 <= p['y'] <= y1]:
                for m in list(g.adj[n]):
                    g.remove_edge(n, m)
                del g.nodes[n]; del g.adj[n]; ends.discard(n)
        elif t == 'rm_near':                               # retire les arêtes couchées sur ces segments (tracé jugé hors galerie)
            S = np.array(ev['segs'], float).reshape(-1, 4)
            r = ev.get('r', 1.0)

            def on_segs(p):
                A, V = S[:, :2], S[:, 2:] - S[:, :2]
                L2 = np.maximum((V ** 2).sum(1), 1e-9)
                tt = np.clip(((p - A) * V).sum(1) / L2, 0, 1)
                return float(np.hypot(*(A + tt[:, None] * V - p).T).min()) <= r
            for a, b in list(g.edges):
                pa, pb = np.array(g.xy(a)), np.array(g.xy(b))
                if len(S) and on_segs(pa) and on_segs(pb) and on_segs((pa + pb) / 2):
                    g.remove_edge(a, b)
            g.frozen += [tuple(q) for q in S[:, :2]] + [tuple(q) for q in S[:, 2:]]
        elif t == 'end_at':                                # le bout de galerie le plus proche de (x, y) est un cul-de-sac
            c = [n for n in g.nodes if g.degree(n) == 1 and math.dist(g.xy(n), (ev['x'], ev['y'])) <= 6]
            if c:
                ends.add(min(c, key=lambda n: math.dist(g.xy(n), (ev['x'], ev['y']))))
            g.frozen.append((ev['x'], ev['y']))
        elif t == 'cut':                                   # coupe le tracé en (x, y) : un cul-de-sac d'un côté ou des deux
            pr = g.project(ev['x'], ev['y'])
            g.frozen.append((ev['x'], ev['y']))
            if pr and pr[0] <= 6:
                _, a, b, tt = pr
                J = g.lerp(a, b, tt)
                g.remove_edge(a, b)
                sides = []
                for n in (a, b):
                    d = math.dist(g.xy(n), J)
                    if d < 1.5:
                        sides.append(n)
                    else:
                        k = 1.0 / d
                        m = g.add_node(J[0] + (g.xy(n)[0] - J[0]) * k, J[1] + (g.xy(n)[1] - J[1]) * k)
                        g.add_edge(n, m); sides.append(m)
                od = ev.get('open_dir')
                for n, far in zip(sides, (a, b)):
                    v = (g.xy(far)[0] - J[0], g.xy(far)[1] - J[1])
                    if od is None or v[0] * od[0] + v[1] * od[1] > 0:      # le côté par où la galerie arrive s'arrête ici
                        ends.add(n)
        elif t == 'rm_edge':
            if ev['a'] in g.adj and ev['b'] in g.adj:
                g.remove_edge(ev['a'], ev['b'])
        elif t == 'join':
            if ev['node'] in g.nodes:
                do_join(g, ev['node'])
        elif t == 'merge':
            a, b = ev['a'], ev['b']
            if a in g.nodes and b in g.nodes:
                (ax, ay), (bx, by) = g.xy(a), g.xy(b)
                g.nodes[a]['x'], g.nodes[a]['y'] = (ax + bx) / 2, (ay + by) / 2
                for w in list(g.adj[b]):
                    g.remove_edge(b, w)
                    if w != a:
                        g.add_edge(a, w)
                del g.nodes[b]; del g.adj[b]
                if b in ends:
                    ends.discard(b)
        elif t == 'link':
            if ev['a'] in g.nodes and ev['b'] in g.nodes:
                g.add_edge(ev['a'], ev['b'])
        elif t == 'move':
            if ev['node'] in g.nodes:
                g.nodes[ev['node']]['x'], g.nodes[ev['node']]['y'] = float(ev['x']), float(ev['y'])
        elif t == 'flag':
            flags[ev['id']] = ev
        elif t == 'unflag':
            flags.pop(ev['id'], None)
        elif t == 'plan':
            tiles = {'plan': ev, 'done': []}
        elif t == 'tile_done':
            tiles['done'].append(ev['i'])
    for n in [n for n in g.nodes if g.degree(n) == 0]:      # nœuds isolés (reste d'une suppression)
        del g.nodes[n]; del g.adj[n]; ends.discard(n)
    for n, p in g.nodes.items():
        d = g.degree(n)
        p['kind'] = 'intersection' if d >= 3 else ('end' if d == 1 and n in ends else 'normal')
    g.open = {n for n in g.nodes if g.degree(n) == 1 and n not in ends}
    return g, flags, tiles


def components(g):
    seen, comps = set(), []
    for s in g.nodes:
        if s in seen:
            continue
        comp, stack = [], [s]; seen.add(s)
        while stack:
            n = stack.pop(); comp.append(n)
            for m in g.adj[n]:
                if m not in seen:
                    seen.add(m); stack.append(m)
        comps.append(comp)
    return comps


def seg_array(g):
    return np.array([[*g.xy(a), *g.xy(b)] for a, b in g.edges], float).reshape(-1, 4)


def dist_to_graph(P, g):
    """Distance de chaque point de P (n×2) au graphe (∞ si le graphe est vide)."""
    P = np.asarray(P, float).reshape(-1, 2)
    S = seg_array(g)
    if not len(S) or not len(P):
        return np.full(len(P), np.inf)
    A, V = S[:, :2], S[:, 2:] - S[:, :2]
    L2 = np.maximum((V ** 2).sum(1), 1e-9)
    out = np.empty(len(P))
    for i in range(0, len(P), 2000):
        p = P[i:i + 2000]
        t = np.clip(((p[:, None, :] - A[None]) * V[None]).sum(2) / L2[None], 0, 1)
        Q = A[None] + t[..., None] * V[None]
        out[i:i + 2000] = np.sqrt(((p[:, None, :] - Q) ** 2).sum(2)).min(1)
    return out


def sample_graph(g, every=1.0, bbox=None):
    pts = []
    for a, b in g.edges:
        n = max(1, int(g.length(a, b) / every))
        for i in range(n + 1):
            pts.append(g.lerp(a, b, i / n))
    P = np.array(pts, float).reshape(-1, 2)
    if bbox is not None and len(P):
        P = P[(P[:, 0] >= bbox[0]) & (P[:, 0] <= bbox[2]) & (P[:, 1] >= bbox[1]) & (P[:, 1] <= bbox[3])]
    return P


def clip_graph(g, bbox):
    x0, y0, x1, y1 = bbox
    c = G.Graph()
    keep = {n for n, p in g.nodes.items() if x0 <= p['x'] <= x1 and y0 <= p['y'] <= y1}
    for n in keep:
        c.add_node(*g.xy(n), g.nodes[n]['kind'], n)
    for a, b in g.edges:
        if a in keep and b in keep:
            c.add_edge(a, b)
    c.open = {n for n in getattr(g, 'open', set()) if n in keep}
    return c


def load_ref(path):
    """Graphe d'un projet, d'un fichier de zones (toutes zones réunies), d'une session d'agent ou d'un trace_graph.json."""
    d = json.load(open(path, encoding='utf-8'))
    fmt = d.get('format')
    if fmt == FORMAT:
        return replay(d)[0]
    if fmt == 'maptracer/1':
        return G.graph_from_project(d)
    if fmt == G.ZONES_FORMAT:
        g = G.Graph(); g.open = set(); off = 0
        for z in d.get('zones', []):
            zg = G.graph_from_zone(z)
            for n, p in zg.nodes.items():
                g.add_node(p['x'], p['y'], p['kind'], n + off)
            for a, b in zg.edges:
                g.add_edge(a + off, b + off)
            g.open |= {n + off for n in zg.open}
            off += (max(zg.nodes) if zg.nodes else 0) + 1
        return g
    if 'nodes' in d and 'edges' in d:
        return G.Graph.from_dict(d)
    raise SystemExit(f'{path} : format inattendu {fmt!r}')


# ---- rendu ------------------------------------------------------------------------------------------------------------
def font(size=11):
    for p in ('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', '/System/Library/Fonts/Supplemental/Arial.ttf'):
        if os.path.isfile(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def draw_graph(dr, T, g, color, zoom, bbox, ids=False, width=1, nodes=True, kinds=True, fnt=None):
    x0, y0, x1, y1 = bbox
    inside = lambda p: x0 - 5 <= p[0] <= x1 + 5 and y0 - 5 <= p[1] <= y1 + 5
    for a, b in g.edges:
        pa, pb = g.xy(a), g.xy(b)
        if inside(pa) or inside(pb) or (min(pa[0], pb[0]) <= x1 and max(pa[0], pb[0]) >= x0 and min(pa[1], pb[1]) <= y1 and max(pa[1], pb[1]) >= y0):
            dr.line([T(*pa), T(*pb)], fill=color, width=width)
    if not nodes:
        return
    opn = getattr(g, 'open', set())
    for n, p in g.nodes.items():
        if not inside((p['x'], p['y'])):
            continue
        u, v = T(p['x'], p['y']); d = g.degree(n)
        special = True
        if kinds and d >= 3:
            dr.ellipse([u - 6, v - 6, u + 6, v + 6], outline=C_INTER, width=2)
        elif kinds and p.get('kind') == 'end':
            dr.rectangle([u - 5, v - 5, u + 5, v + 5], outline=C_END, width=2)
        elif kinds and d == 1 and n in opn:
            dr.ellipse([u - 6, v - 6, u + 6, v + 6], outline=C_OPEN, width=2)
            dr.line([u - 3, v, u + 3, v], fill=C_OPEN); dr.line([u, v - 3, u, v + 3], fill=C_OPEN)
        else:
            special = False
            if zoom >= 3:
                dr.ellipse([u - 2, v - 2, u + 2, v + 2], outline=color)
        if ids and (special or ids == 'all'):
            dr.text((u + 7, v - 12), str(n), fill=(0, 0, 0), font=fnt, stroke_width=2, stroke_fill=(255, 255, 255))


def render(img, bbox, zoom, path, layers=(), marks=(), flags=(), grid=True, ids=False, title=None, frame=None, human=()):
    """Tuile agrandie de la carte, coordonnées carte en marge, croix de repère, calques de graphes.

    layers : [(graphe, couleur, {options draw_graph})] ; marks : [(x, y, couleur)] croix (points donnés) ;
    flags : [(x, y, texte)] ; frame : rectangle carte à entourer."""
    x0, y0, x1, y1 = [int(round(v)) for v in bbox]
    x0, y0 = max(0, x0), max(0, y0); x1, y1 = min(img.width, x1), min(img.height, y1)
    w, h = x1 - x0, y1 - y0
    M = 38 if grid else 0
    top = M + (16 if title else 0)
    tile = img.crop((x0, y0, x1, y1))
    tile = tile.resize((max(1, int(w * zoom)), max(1, int(h * zoom))), Image.BICUBIC if zoom >= 1 else Image.LANCZOS)
    im = Image.new('RGB', (tile.width + 2 * M, tile.height + top + M), (255, 255, 255))
    im.paste(tile, (M, top))
    dr = ImageDraw.Draw(im)
    f = font(11)
    T = lambda x, y: (M + (x - x0) * zoom, top + (y - y0) * zoom)
    if title:
        dr.text((M, 2), title, fill=(0, 0, 0), font=f)
    if grid:
        step = next(s for s in (10, 20, 50, 100, 200, 500, 1000, 2000) if s * zoom >= 64)
        gx = range(-(-x0 // step) * step, x1 + 1, step); gy = range(-(-y0 // step) * step, y1 + 1, step)
        for x in gx:
            u, _ = T(x, 0)
            dr.line([u, top - 5, u, top], fill=(0, 0, 0)); dr.line([u, top + tile.height, u, top + tile.height + 5], fill=(0, 0, 0))
            dr.text((u, top - 7), str(x), fill=(190, 0, 0), font=f, anchor='mb')
            dr.text((u, top + tile.height + 7), str(x), fill=(190, 0, 0), font=f, anchor='mt')
        for y in gy:
            _, v = T(0, y)
            dr.line([M - 5, v, M, v], fill=(0, 0, 0)); dr.line([M + tile.width, v, M + tile.width + 5, v], fill=(0, 0, 0))
            dr.text((M - 7, v), str(y), fill=(190, 0, 0), font=f, anchor='rm')
            dr.text((M + tile.width + 7, v), str(y), fill=(190, 0, 0), font=f, anchor='lm')
        for x in gx:
            for y in gy:
                u, v = T(x, y)
                dr.line([u - 3, v, u + 3, v], fill=(255, 90, 220)); dr.line([u, v - 3, u, v + 3], fill=(255, 90, 220))
    for g, color, opt in layers:
        draw_graph(dr, T, g, color, zoom, (x0, y0, x1, y1), fnt=f, **({'ids': ids} | opt))
    for x, y, color in marks:
        u, v = T(x, y)
        dr.line([u - 5, v - 5, u + 5, v + 5], fill=color, width=2); dr.line([u - 5, v + 5, u + 5, v - 5], fill=color, width=2)
    for x, y, text in flags:
        u, v = T(x, y)
        dr.polygon([(u, v - 9), (u + 8, v + 6), (u - 8, v + 6)], outline=C_FLAG, width=2)
        if text:
            dr.text((u + 10, v - 6), text, fill=C_FLAG, font=f, stroke_width=2, stroke_fill=(255, 255, 255))
    if human:
        draw_human(dr, T, human, f)
    if frame:
        dr.rectangle([T(frame[0], frame[1]), T(frame[2], frame[3])], outline=(0, 0, 0), width=1)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    im.save(path)
    return path


def parse_xy(s):
    x, y = s.split(',')
    return float(x), float(y)


def parse_bbox(s):
    v = [float(t) for t in s.split(',')]
    assert len(v) == 4 and v[2] > v[0] and v[3] > v[1], 'bbox = x0,y0,x1,y1'
    return v


def view_bbox(args):
    if getattr(args, 'bbox', None):
        return parse_bbox(args.bbox)
    w, h = [int(v) for v in args.size.lower().split('x')]
    x, y = parse_xy(args.at)
    return [x - w / 2, y - h / 2, x + w / 2, y + h / 2]


def session_layers(g, extra, ref_color=C_REF):
    layers = []
    for spec in extra or []:
        kind, _, p = spec.partition(':')
        color = {'ref': ref_color, 'model': C_MODEL}.get(kind, C_REF)
        layers.append((load_ref(p), color, {'kinds': kind == 'ref', 'ids': False}))
    if g is not None:
        layers.append((g, C_AGENT, {}))
    return layers


# ---- commandes ----------------------------------------------------------------------------------------------------------
def cmd_new(args):
    p = sess_path(args.session)
    if os.path.exists(p) and not args.force:
        raise SystemExit(f'{rel(p)} existe déjà (--force pour repartir de zéro)')
    _, info = load_map(args.map)
    doc = {'format': FORMAT, 'name': args.session, 'map': info, 'note': args.note or '',
           'created': datetime.datetime.now().isoformat(timespec='seconds'),
           'annotator': args.annotator, 'commit': git_commit(), 'events': []}
    save_session(args.session, doc)
    print(f'session créée : {rel(p)} (carte {info["id"]}, {info["width"]}×{info["height"]} px)')


def cmd_view(args):
    doc = load_session(args.session) if args.session != '-' else None
    img, _ = load_map(doc['map']['id'] if doc else args.map)
    g, flags, _ = replay(doc) if doc else (None, {}, None)
    bbox = view_bbox(args)
    layers = [] if args.clean else session_layers(g, args.layer)
    fl = [] if args.clean else [(f['x'], f['y'], f'?{f["id"]}') for f in flags.values()]
    name = args.out or os.path.join(out_dir(args.session) if doc else OUT_DIR,
                                    f'view_{int(bbox[0])}_{int(bbox[1])}_z{args.zoom:g}{"_clean" if args.clean else ""}.png')
    human = all_marks(doc['map']['id']) if doc and args.marks and not args.clean else ()
    render(img, bbox, args.zoom, name, layers, flags=fl, ids=('all' if args.ids == 'all' else bool(args.ids)), human=human)
    print(f'vue {[int(v) for v in bbox]} ×{args.zoom:g} → {rel(name)}')


def path_event(img, g, way, end0=False, end1=False, snap=9, raw=False, tube_r=None):
    """Calcule l'événement `path` : chemin accroché, découpé en tronçons nouveaux raccordés au graphe existant."""
    if raw:
        pix = []
        for a, b in zip(way, way[1:]):
            n = max(1, int(math.dist(a, b)))
            pix += [(a[0] + (b[0] - a[0]) * i / n, a[1] + (b[1] - a[1]) * i / n) for i in range(n + (b == way[-1]))]
        res = {'pixels': pix, 'stats': {'px': len(pix), 'wall': 0, 'pale': 0, 'open': 0, 'soft': 0}, 'snap': [None, None],
               'off': [0.0] * len(way), 'ends': [way[0], way[-1]]}
    else:
        fixed, pts = [False, False], list(way)        # `way` reste ce que l'annotateur a donné : c'est lui qu'on enregistre
        if g.edges:                                   # un bout donné sur un tracé existant (≤ JOIN_R px) y est posé exactement
            for k, i in ((0, 0), (1, len(pts) - 1)):
                pr = g.project(*pts[i])
                if pr and pr[0] <= JOIN_R:
                    pts[i] = g.lerp(pr[1], pr[2], pr[3]); fixed[k] = True
        res = SN.trace_path(img, pts, snap=snap, fixed=tuple(fixed), tube_r=tube_r)
    P = np.array(res['pixels'], float)
    on = dist_to_graph(P, g) <= ON_TOL if g.edges else np.zeros(len(P), bool)
    runs, i = [], 0
    while i < len(P):
        if on[i]:
            i += 1; continue
        j = i
        while j < len(P) and not on[j]:
            j += 1
        a0, a1 = i > 0, j < len(P)                  # bout adjacent à du « déjà tracé » → raccord
        seg = P[max(0, i - 1):min(len(P), j + 1)] if (a0 or a1) else P[i:j]
        if j - i >= MIN_RUN:
            pts = SN.simplify(SN.smooth([tuple(p) for p in seg]), SIMPLIFY)
            runs.append({'pts': [[round(x, 2), round(y, 2)] for x, y in pts], 'a0': bool(a0), 'a1': bool(a1)})
        i = j
    ev = {'t': 'path', 'way': [[round(x, 1), round(y, 1)] for x, y in way], 'runs': runs,
          'stats': res['stats'] | {'snap': [None if d is None else round(d, 1) for d in res['snap']],
                                   'off': [round(o, 1) for o in res['off']], 'on_px': int(on.sum())}}
    if end0:
        ev['end0'] = True
    if end1:
        ev['end1'] = True
    if raw:
        ev['raw'] = True
    if tube_r is not None:
        ev['tube'] = tube_r
    return ev, P


def heal(doc, img, near=None, reach=6.0):
    """Répare les abords d'un chemin qui vient d'être ajouté (`near` : ses pixels ; None = tout le graphe) : raccorde les
    bouts pendants qui touchent presque un autre tracé (≤ reach px) sans trait foncé entre les deux, retire les moignons,
    fusionne les carrefours collés. Ne touche jamais à un point où l'humain a coupé ou retiré du tracé (g.frozen).
    Ajoute des événements marqués `auto` ; renvoie [(nœud, distance)]."""
    done = []
    near = np.asarray(near, float).reshape(-1, 2) if near is not None else None
    for _ in range(50):
        g, _, _ = replay(doc)
        if not g.edges:
            break
        F = np.array(g.frozen, float).reshape(-1, 2)

        def ok(n):
            p = np.array(g.xy(n))
            if len(F) and np.hypot(*(F - p).T).min() <= 3.0:
                return False
            return near is None or np.hypot(*(near - p).T).min() <= 8.0
        R = SN.Raster(img, g.bbox(), margin=8)
        for n in sorted(g.nodes):
            if g.degree(n) != 1 or g.nodes[n]['kind'] == 'end' or not ok(n):
                continue
            pr = join_target(g, n, reach)
            if pr is None:
                continue
            d, a, b, t = pr
            if any(c < DARK_WALL for c in R.crossing(g.xy(n), g.lerp(a, b, t))):
                continue
            doc['events'].append({'t': 'join', 'node': n, 'auto': True}); done.append((n, d))
            break
        else:
            # moignon : un bout ouvert de moins de STUB px accroché à un carrefour (reste d'un bout de chemin sur lequel
            # un autre chemin est venu se raccorder)
            stub = next((n for n in sorted(g.nodes) if g.degree(n) == 1 and g.nodes[n]['kind'] != 'end' and ok(n)
                         and g.degree(next(iter(g.adj[n]))) >= 3 and g.length(n, next(iter(g.adj[n]))) < STUB), None)
            if stub is not None:
                doc['events'].append({'t': 'rm', 'nodes': [stub], 'auto': True}); done.append((stub, None))
                continue
            # deux carrefours collés (un croisement en biais donne deux points de raccord) : un seul carrefour
            pair = next(((a, b) for a in sorted(g.nodes) if g.degree(a) >= 3 and ok(a) for b in sorted(g.adj[a])
                         if b > a and g.degree(b) >= 3 and g.length(a, b) < MERGE_X), None)
            if pair is None:
                break
            doc['events'].append({'t': 'merge', 'a': pair[0], 'b': pair[1], 'auto': True}); done.append((pair[0], -g.length(*pair)))
    return done


def describe_node(g, n):
    p = g.nodes[n]
    what = {'intersection': f'carrefour ({g.degree(n)} branches)', 'end': 'cul-de-sac'}.get(p['kind'])
    if what is None:
        what = 'bout ouvert' if n in g.open else 'point'
    return f'n{n} ({p["x"]:.0f},{p["y"]:.0f}) {what}'


def cmd_path(args):
    doc = load_session(args.session)
    img, _ = load_map(doc['map']['id'])
    g, _, _ = replay(doc)
    way = [parse_xy(s) for s in args.points]
    if len(way) < 2:
        raise SystemExit('au moins deux points')
    ev, P = path_event(img, g, way, args.end0, args.end1, args.snap, args.raw, args.tube)
    st = ev['stats']
    warn = []
    if not ev['runs']:
        print(f'rien de nouveau : les {st["px"]} px du chemin sont déjà tracés (à ≤ {ON_TOL} px du graphe). Rien n\'est enregistré.')
        return
    if not args.raw:
        for name, d in zip(('départ', 'arrivée'), st['snap']):
            if d is None:
                warn.append(f'{name} : aucun axe de galerie étroite à ≤ {args.snap} px — point gardé tel quel (salle, galerie large, ou point mal placé)')
        if st['wall'] > 2:
            warn.append(f'{st["wall"]} px de trait foncé traversés : le chemin a coupé un mur ou une lettre (étiquette posée sur la galerie ? mauvais couloir ?)')
        if st['open'] > max(6, 0.15 * st['px']):
            warn.append(f'{st["open"]} px dans le vide (salle, galerie large, ou sortie de la galerie)')
        if st['soft'] > max(8, 0.25 * st['px']):
            warn.append(f'{st["soft"]} px dans un couloir bordé de traits pâles seulement (hachures ? entre-deux ?) : vérifier que c\'est bien une galerie')
        far = [(i, o) for i, o in enumerate(st['off']) if o > SN.TUBE_R]
        if far:
            warn.append('points donnés loin du tracé final : ' + ', '.join(f'#{i + 1} à {o:.0f} px' for i, o in far) + ' — le chemin est peut-être passé ailleurs que voulu')
        direct = sum(math.dist(a, b) for a, b in zip(way, way[1:]))
        if st['px'] > 1.35 * direct + 10:
            warn.append(f'détour : {st["px"]} px pour {direct:.0f} px en ligne brisée')
    doc['events'].append(ev)
    healed = [] if args.no_heal else heal(doc, img, P)
    save_session(args.session, doc)
    g2, flags, _ = replay(doc)
    new_len = sum(sum(math.dist(a, b) for a, b in zip(r['pts'], r['pts'][1:])) for r in ev['runs'])
    print(f'événement #{len(doc["events"])} : {len(ev["runs"])} tronçon(s), {new_len:.0f} px nouveaux'
          f' ({st["on_px"]} px déjà tracés), {sum(len(r["pts"]) for r in ev["runs"])} sommets'
          + ('' if args.raw else f' ; accrochage départ {st["snap"][0]} px, arrivée {st["snap"][1]} px ; écart des points donnés {st["off"]}'))
    # ce que sont devenus les bouts de chaque tronçon
    for r in ev['runs']:
        for (x, y), att in ((r['pts'][0], r['a0']), (r['pts'][-1], r['a1'])):
            nn = g2.nearest_node(x, y)
            print(f'   {"raccord" if att else "bout   "} → {describe_node(g2, nn[1])}')
    for n, d in healed:
        if d is None:
            print(f'   moignon retiré : n{n} (bout de moins de {STUB:.0f} px sur un carrefour)')
        elif d < 0:
            print(f'   fusion automatique : deux carrefours à {-d:.1f} px l\'un de l\'autre → {describe_node(g2, n)}')
        else:
            print(f'   raccord automatique : le bout n{n} était à {d:.1f} px d\'un autre tracé, sans mur entre les deux → {describe_node(g2, n)}')
    for w in warn:
        print(f'   ⚠ {w}')
    if not args.no_view:
        xs, ys = P[:, 0], P[:, 1]
        m = 26
        bbox = [xs.min() - m, ys.min() - m, xs.max() + m, ys.max() + m]
        zoom = max(2, min(6, int(1150 / max(bbox[2] - bbox[0], (bbox[3] - bbox[1]) * 1.3))))
        new = G.Graph()
        for r in ev['runs']:
            add_run(new, {'pts': r['pts']})
        png = os.path.join(out_dir(args.session), f'path_{len(doc["events"]):04d}.png')
        render(img, bbox, zoom, png, [(g2, C_AGENT, {}), (new, C_NEW, {'kinds': False})],
               marks=[(x, y, (0, 0, 0)) for x, y in way], ids=True,
               title=f'#{len(doc["events"])} — vert : ce tronçon ; magenta : le reste ; × : points donnés')
        print(f'   image : {rel(png)}')


def find_node(g, spec, radius=8.0, only=None):
    if ',' in spec:
        x, y = parse_xy(spec)
        cands = [n for n in g.nodes if only is None or only(n)]
        if not cands:
            raise SystemExit('aucun nœud de ce type')
        n = min(cands, key=lambda n: math.dist(g.xy(n), (x, y)))
        if math.dist(g.xy(n), (x, y)) > radius:
            raise SystemExit(f'aucun nœud à ≤ {radius} px de {spec} (le plus proche : {describe_node(g, n)})')
        return n
    n = int(spec.lstrip('n'))
    if n not in g.nodes:
        raise SystemExit(f'nœud inconnu : {spec}')
    return n


def cmd_end(args):
    doc = load_session(args.session)
    g, _, _ = replay(doc)
    for spec in args.nodes:
        n = find_node(g, spec, only=lambda n: g.degree(n) == 1)
        if g.degree(n) != 1:
            raise SystemExit(f'{describe_node(g, n)} n\'est pas un bout de galerie')
        doc['events'].append({'t': 'open' if args.open else 'end', 'node': n})
        print(f'{"bout ouvert" if args.open else "cul-de-sac"} : n{n} ({g.xy(n)[0]:.0f},{g.xy(n)[1]:.0f})')
    save_session(args.session, doc)


def cmd_rm(args):
    doc = load_session(args.session)
    g, _, _ = replay(doc)
    if args.edge:
        a, b = find_node(g, args.edge[0]), find_node(g, args.edge[1])
        if b not in g.adj[a]:
            raise SystemExit(f'pas d\'arête n{a}–n{b}')
        doc['events'].append({'t': 'rm_edge', 'a': a, 'b': b}); print(f'arête n{a}–n{b} retirée')
    elif args.box:
        x0, y0, x1, y1 = parse_bbox(args.box)
        nodes = [n for n, p in g.nodes.items() if x0 <= p['x'] <= x1 and y0 <= p['y'] <= y1]
        doc['events'].append({'t': 'rm_box', 'box': [x0, y0, x1, y1]}); print(f'{len(nodes)} nœuds retirés dans {args.box}')
    elif args.near:
        pts = [parse_xy(q) for q in args.near]
        segs = [[a[0], a[1], b[0], b[1]] for a, b in zip(pts, pts[1:])]
        before = len(g.edges)
        doc['events'].append({'t': 'rm_near', 'segs': segs, 'r': args.r})
        print(f'{before - len(replay(doc)[0].edges)} arête(s) retirées le long de la ligne donnée (à ≤ {args.r} px)')
    elif args.between:
        a, b = find_node(g, args.between[0]), find_node(g, args.between[1])
        prev, queue = {a: None}, [a]                      # plus court chemin a→b, on retire ses nœuds intérieurs de degré 2
        while queue and b not in prev:
            u = queue.pop(0)
            for w in g.adj[u]:
                if w not in prev:
                    prev[w] = u; queue.append(w)
        if b not in prev:
            raise SystemExit(f'n{a} et n{b} ne sont pas reliés')
        chain, u = [], b
        while u is not None:
            chain.append(u); u = prev[u]
        inner = [n for n in chain[1:-1] if g.degree(n) == 2]
        doc['events'].append({'t': 'rm', 'nodes': inner})
        if len(chain) == 2:
            doc['events'].append({'t': 'rm_edge', 'a': a, 'b': b})
        print(f'{len(inner)} nœuds retirés entre n{a} et n{b}')
    else:
        nodes = [find_node(g, s) for s in args.nodes]
        doc['events'].append({'t': 'rm', 'nodes': nodes}); print(f'nœuds retirés : {nodes}')
    save_session(args.session, doc)


def cmd_link(args):
    doc = load_session(args.session)
    g, _, _ = replay(doc)
    a, b = find_node(g, args.a), find_node(g, args.b)
    doc['events'].append({'t': 'link', 'a': a, 'b': b})
    save_session(args.session, doc)
    print(f'n{a} et n{b} reliés ({g.length(a, b):.1f} px)')


def cmd_undo(args):
    doc = load_session(args.session)
    for _ in range(args.n):
        if not doc['events']:
            break
        ev = doc['events'].pop()
        print(f'annulé : {ev["t"]}' + (f' ({len(ev["runs"])} tronçon(s))' if ev['t'] == 'path' else ''))
        while (ev.get('auto') or ev['t'] in ('join', 'merge')) and doc['events']:    # un raccord automatique part avec son chemin
            ev = doc['events'].pop(); print(f'annulé : {ev["t"]}')
    save_session(args.session, doc)


def cmd_retrace(args):
    """Rejoue tous les `path` depuis leurs points donnés avec le moteur d'accrochage courant (après une amélioration du
    moteur). Les raccords et fusions automatiques sont recalculés ; les autres événements sont gardés tels quels —
    ceux qui désignent un nœud par son numéro (end, rm, link, move) peuvent ne plus viser le bon : ils sont listés."""
    doc = load_session(args.session)
    img, _ = load_map(doc['map']['id'])
    old, doc['events'] = doc['events'], []
    fragile = 0
    for ev in old:
        if ev.get('auto') or ev['t'] in ('join', 'merge'):
            continue
        if ev['t'] == 'path':
            g, _, _ = replay(doc)
            way = [tuple(p) for p in ev['way']]
            new, P = path_event(img, g, way, ev.get('end0', False), ev.get('end1', False), args.snap, ev.get('raw', False), ev.get('tube'))
            if new['runs']:
                doc['events'].append(new | {k: ev[k] for k in ('mark', 'batch') if k in ev}); heal(doc, img, P)
            else:
                print(f'   chemin {way[0]} → {way[-1]} : plus rien de nouveau, retiré')
        else:
            fragile += ev['t'] in ('end', 'open', 'rm', 'rm_edge', 'link', 'move')
            doc['events'].append(ev)
    if not args.dry:
        save_session(args.session, doc)
    g, _, _ = replay(doc)
    print(f'{sum(1 for e in doc["events"] if e["t"] == "path")} chemins retracés : {len(g.nodes)} nœuds, {g.total_length():.0f} px'
          + (f' ; {fragile} événement(s) désignant un nœud par son numéro sont à revérifier' if fragile else '')
          + (' (essai à blanc, rien d\'écrit)' if args.dry else ''))


def cmd_flag(args):
    doc = load_session(args.session)
    if args.remove is not None:
        doc['events'].append({'t': 'unflag', 'id': args.remove}); print(f'question ?{args.remove} retirée')
    else:
        x, y = parse_xy(args.at)
        fid = 1 + max([e['id'] for e in doc['events'] if e['t'] == 'flag'], default=0)
        doc['events'].append({'t': 'flag', 'id': fid, 'x': x, 'y': y, 'q': args.question})
        print(f'question ?{fid} posée en ({x:.0f},{y:.0f}) : {args.question}')
    save_session(args.session, doc)


def check_graph(img, g):
    """Défauts mesurables sans rien savoir de la carte : [(gravité, type, x, y, texte)]."""
    out = []
    if not g.edges:
        return out
    R = SN.Raster(img, g.bbox(), margin=8)
    for a, b in g.edges:
        L = g.length(a, b)
        if L < 0.5:
            out.append((1, 'arête nulle', *g.xy(a), f'n{a}–n{b} : {L:.2f} px'))
            continue
        c = R.crossing(g.xy(a), g.xy(b))
        if c:
            mx, my = g.lerp(a, b, 0.5)
            dark = min(c) < DARK_WALL
            out.append((2 if dark else 1, 'mur traversé' if dark else 'trait pâle franchi', mx, my,
                        f'n{a}–n{b} ({L:.0f} px) franchit {len(c)} trait(s), gris le plus sombre {min(c)}'))
    ends = [n for n in g.nodes if g.degree(n) == 1]
    for n in ends:                                         # bout pendant tout près d'un autre tracé : raccord manqué ?
        x, y = g.xy(n)
        nb = next(iter(g.adj[n]))
        excl = own_edges(g, n)
        pr = g.project(x, y, exclude_edges=excl)
        if pr and pr[0] <= 6:
            out.append((2, 'raccord manqué ?', x, y, f'le bout n{n} est à {pr[0]:.1f} px de l\'arête n{pr[1]}–n{pr[2]} sans y être relié (`link` ou `path` pour raccorder)'))
        stub = g.length(n, nb)
        if g.degree(nb) >= 3 and stub < 5:
            out.append((1, 'moignon', x, y, f'n{n} : branche de {stub:.1f} px sur le carrefour n{nb} (résidu d\'accrochage ? `rm n{n}`)'))
    for n in g.nodes:                                      # deux carrefours collés : un seul carrefour mal raccordé ?
        if g.degree(n) >= 3:
            for m in g.adj[n]:
                if m > n and g.degree(m) >= 3 and g.length(n, m) < 4:
                    out.append((1, 'carrefours collés', *g.xy(n), f'n{n} et n{m} à {g.length(n, m):.1f} px : un seul carrefour ?'))
    return sorted(out, key=lambda r: -r[0])


def cmd_check(args):
    doc = load_session(args.session)
    img, _ = load_map(doc['map']['id'])
    g, flags, tiles = replay(doc)
    comps = components(g)
    n_int = sum(1 for n in g.nodes if g.degree(n) >= 3)
    n_end = sum(1 for n in g.nodes if g.nodes[n]['kind'] == 'end')
    print(f'{len(g.nodes)} nœuds, {len(g.edges)} arêtes, {g.total_length():.0f} px de galerie, {len(comps)} composante(s), '
          f'{n_int} carrefours, {n_end} culs-de-sac, {len(g.open)} bouts ouverts, {len(flags)} question(s) en attente')
    issues = check_graph(img, g)
    soft = [i for i in issues if i[0] < 2 and i[1] == 'trait pâle franchi']
    for sev, kind, x, y, text in issues:
        if sev >= 2 or kind != 'trait pâle franchi' or args.all:
            print(f'  {"!!" if sev >= 2 else "! "} {kind:18s} ({x:.0f},{y:.0f}) {text}')
    if soft and not args.all:
        print(f'  !  {len(soft)} arête(s) franchissent un trait pâle (hachure, symbole, lavis : souvent normal ; --all pour la liste)')
    if not issues:
        print('  aucun défaut mesurable')
    todo = [m for m in session_marks(doc, g)[0] if mark_status(g, m, img)[0] == 'à faire']
    for m in todo:
        print(f'  !! marque de l\'humain   {describe_mark(m)} : {mark_status(g, m, img)[1]}')
    issues += [(2, 'marque', *mark_center(m), describe_mark(m)) for m in todo]
    if g.open and args.open:
        print('bouts ouverts (à prolonger, à fermer par `end`, ou à laisser si la galerie sort de la zone annotée) :')
        for n in sorted(g.open):
            print(f'  {describe_node(g, n)}')
    if tiles['plan']:
        tl = tiles['plan']['tiles']
        print(f'tuiles : {len(set(tiles["done"]))}/{len(tl)} faites')
    return issues


def cmd_plan(args):
    doc = load_session(args.session)
    x0, y0, x1, y1 = parse_bbox(args.bbox)
    w, h = [int(v) for v in args.size.lower().split('x')]
    ov = args.overlap
    tl, y = [], y0
    while y < y1 - ov:
        x = x0
        while x < x1 - ov:
            tl.append([x, y, min(x + w, x1), min(y + h, y1)])
            x += w - ov
        y += h - ov
    doc['events'].append({'t': 'plan', 'bbox': [x0, y0, x1, y1], 'tiles': tl})
    save_session(args.session, doc)
    print(f'{len(tl)} tuiles de {w}×{h} px (recouvrement {ov}) sur {[int(v) for v in (x0, y0, x1, y1)]} — `agent.py next {args.session}` pour la première')


def cmd_next(args):
    doc = load_session(args.session)
    img, _ = load_map(doc['map']['id'])
    g, flags, tiles = replay(doc)
    if not tiles['plan']:
        raise SystemExit('pas de plan de tuiles (`agent.py plan <session> --bbox …`)')
    tl = tiles['plan']['tiles']
    if args.done is not None:
        doc['events'].append({'t': 'tile_done', 'i': args.done})
        save_session(args.session, doc)
        tiles['done'].append(args.done)
    todo = [i for i in range(len(tl)) if i not in set(tiles['done'])]
    if not todo:
        print(f'toutes les tuiles sont faites ({len(tl)})'); return
    i = todo[0]
    b = tl[i]
    m = 12
    bbox = [b[0] - m, b[1] - m, b[2] + m, b[3] + m]
    png = os.path.join(out_dir(args.session), f'tile_{i:03d}.png')
    render(img, bbox, args.zoom, png, session_layers(g, args.layer), frame=b, ids=True,
           flags=[(f['x'], f['y'], f'?{f["id"]}') for f in flags.values()],
           title=f'tuile {i} ({len(tl) - len(todo)}/{len(tl)} faites) — cadre noir = la tuile ; magenta = déjà tracé')
    print(f'tuile {i} : {[int(v) for v in b]} ({len(todo)} restantes) → {rel(png)}\n'
          f'   quand elle est finie : agent.py next {args.session} --done {i}')


def cmd_bench(args):
    doc = load_session(args.session)
    g, _, _ = replay(doc)
    ref_full = load_ref(args.ref)
    bbox = parse_bbox(args.bbox) if args.bbox else None
    ref = clip_graph(ref_full, bbox) if bbox else ref_full
    mine = clip_graph(g, bbox) if bbox else g
    tol = args.tol
    Pr, Pm = sample_graph(ref), sample_graph(g, bbox=bbox)
    d_ref = dist_to_graph(Pr, g); d_mine = dist_to_graph(Pm, ref_full)
    cov = float((d_ref <= tol).mean()) if len(Pr) else 0.0
    prec = float((d_mine <= tol).mean()) if len(Pm) else 0.0
    close = d_mine[d_mine <= tol]
    # carrefours et culs-de-sac : le degré se lit dans le graphe entier (couper à la zone ferait de chaque galerie qui
    # sort un faux cul-de-sac, et d'un carrefour au bord un simple point)
    ri = [n for n in ref.nodes if ref_full.degree(n) >= 3]; mi = [n for n in mine.nodes if g.degree(n) >= 3]
    gaps = [min((math.dist(ref.xy(n), mine.xy(m)) for m in mi), default=math.inf) for n in ri]
    rgaps = [min((math.dist(mine.xy(m), ref.xy(n)) for n in ri), default=math.inf) for m in mi]
    re_ = [n for n in ref.nodes if ref_full.degree(n) == 1 and n not in ref_full.open]
    me = [n for n in mine.nodes if g.nodes[n]['kind'] == 'end']
    egaps = [min((math.dist(ref.xy(n), mine.xy(m)) for m in me), default=math.inf) for n in re_]
    ro = [n for n in ref.nodes if n in ref_full.open]
    rep = {'tolerance_px': tol, 'ref': rel(os.path.abspath(args.ref)), 'bbox': bbox,
           'ref_length_px': round(float(len(Pr))), 'agent_length_px': round(float(len(Pm))),
           'coverage': round(cov, 4), 'precision': round(prec, 4),
           'offset_px': {'median': round(float(np.median(close)), 2) if len(close) else None,
                         'p90': round(float(np.percentile(close, 90)), 2) if len(close) else None},
           'intersections': {'ref': len(ri), 'agent': len(mi), 'ref_found': sum(1 for d in gaps if d <= 3 * tol),
                             'agent_in_ref': sum(1 for d in rgaps if d <= 3 * tol)},
           'dead_ends': {'ref': len(re_), 'agent': len(me), 'ref_found': sum(1 for d in egaps if d <= 3 * tol)},
           'open_ends': {'ref': len(ro), 'agent': sum(1 for n in mine.nodes if n in g.open)}}

    def clusters(P, d):                                   # paquets de points en désaccord (à > tol), par proximité
        Q = P[d > tol]
        out, left = [], list(map(tuple, Q))
        while left:
            seed = left.pop(); grp = [seed]; stack = [seed]
            while stack:
                p = stack.pop()
                near = [q for q in left if abs(q[0] - p[0]) <= 4 and abs(q[1] - p[1]) <= 4]
                for q in near:
                    left.remove(q); grp.append(q); stack.append(q)
            A = np.array(grp)
            out.append({'x': round(float(A[:, 0].mean()), 1), 'y': round(float(A[:, 1].mean()), 1), 'px': len(grp),
                        'bbox': [round(float(v), 1) for v in (A[:, 0].min(), A[:, 1].min(), A[:, 0].max(), A[:, 1].max())]})
        return sorted(out, key=lambda c: -c['px'])
    rep['missed_by_agent'] = clusters(Pr, d_ref)
    rep['extra_by_agent'] = clusters(Pm, d_mine)
    out = args.out or os.path.join(out_dir(args.session), 'bench.json')
    json.dump(rep, open(out, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    it, de = rep['intersections'], rep['dead_ends']
    print(f'référence {rep["ref_length_px"]} px, agent {rep["agent_length_px"]} px (tolérance {tol} px)\n'
          f'  couverture  {cov:.1%}  (part de la référence que l\'agent a tracée)\n'
          f'  précision   {prec:.1%}  (part du tracé de l\'agent présente dans la référence)\n'
          f'  écart au tracé de référence : médiane {rep["offset_px"]["median"]} px, p90 {rep["offset_px"]["p90"]} px\n'
          f'  carrefours  {it["ref_found"]}/{it["ref"]} de la référence retrouvés ; {it["agent_in_ref"]}/{it["agent"]} de l\'agent présents dans la référence\n'
          f'  culs-de-sac {de["ref_found"]}/{de["ref"]} de la référence retrouvés ({de["agent"]} posés par l\'agent) ; '
          f'bouts ouverts : {rep["open_ends"]["ref"]} dans la référence, {rep["open_ends"]["agent"]} chez l\'agent')
    for name, key in (('oubliés par l\'agent (dans la référence, pas chez lui)', 'missed_by_agent'),
                      ('en plus chez l\'agent (pas dans la référence)', 'extra_by_agent')):
        cl = [c for c in rep[key] if c['px'] >= 4]
        print(f'  {name} : {len(cl)} paquet(s), {sum(c["px"] for c in cl)} px')
        for c in cl[:args.top]:
            print(f'     ({c["x"]:.0f},{c["y"]:.0f}) {c["px"]} px')
    print(f'  → {rel(out)}')


def cmd_audit(args):
    """Le modèle rejoue l'annotation de l'agent : ses désaccords sont des endroits à revoir (tools/audit.py)."""
    import audit as AU
    from model import LearnedModel
    doc = load_session(args.session)
    img, _ = load_map(doc['map']['id'])
    g, _, _ = replay(doc)
    pt = args.model if os.path.isfile(args.model) else os.path.join(ROOT, 'models', args.model, 'model.pt')
    model = LearnedModel(pt, args.device)
    an, st = AU.audit_graph(g, img, model, thr=args.thr, source=args.session)
    out = os.path.join(out_dir(args.session), 'audit.json')
    json.dump({'model': args.model, 'stats': st, 'anomalies': an}, open(out, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print(f'{st["states"]} états rejoués par {args.model} : {len(an)} désaccord(s) '
          f'({", ".join(f"{k} {st[k]}" for k in AU.TYPES if st.get(k))})')
    for r in an[:args.top]:
        print(f'  {r["score"]:.2f} {r["type"]:17s} ({r["x"]:.0f},{r["y"]:.0f}) ×{r["n"]} — {r["why"]}')
    print(f'  → {rel(out)}  (le modèle n\'est pas la vérité : regarder chaque endroit avant de corriger)')


def zones_doc(doc, g, flags):
    zones = []
    for i, comp in enumerate(sorted(components(g), key=lambda c: -len(c))):
        if len(comp) < 2:
            continue
        xs = [g.nodes[n]['x'] for n in comp]; ys = [g.nodes[n]['y'] for n in comp]
        cs = set(comp)
        zones.append({'id': i + 1, 'bbox': [round(min(xs) - 32, 1), round(min(ys) - 32, 1), round(max(xs) + 32, 1), round(max(ys) + 32, 1)],
                      'nodes': [{'id': n, 'x': round(g.nodes[n]['x'], 2), 'y': round(g.nodes[n]['y'], 2), 'kind': g.nodes[n]['kind'],
                                 'open': n in g.open} for n in comp],
                      'edges': [[a, b] for a, b in g.edges if a in cs],
                      'open_ends': sum(1 for n in comp if n in g.open),
                      'ends': sum(1 for n in comp if g.nodes[n]['kind'] == 'end')})
    return {'format': G.ZONES_FORMAT, 'rev': 1, 'name': doc['name'], 'map': doc['map'],
            'exported': datetime.datetime.now().isoformat(timespec='seconds'),
            'provenance': {'mode': 'agent', 'annotator': doc.get('annotator'), 'session': doc['name'], 'note': doc.get('note'),
                           'events': len(doc['events']), 'commit': git_commit(), 'open_flags': len(flags),
                           'snap': {'wall_gray': SN.WALL_GRAY, 'narrow_r': SN.NARROW_R, 'simplify': SIMPLIFY},
                           'review': review_summary(doc['name'])},
            'seeds': [], 'zones': zones}


def cmd_export(args):
    doc = load_session(args.session)
    img, _ = load_map(doc['map']['id'])
    g, flags, _ = replay(doc)
    issues = [i for i in check_graph(img, g) if i[0] >= 2]
    if issues and not args.force:
        raise SystemExit(f'{len(issues)} défaut(s) « !! » dans `check` : à corriger d\'abord (ou --force)')
    todo = [m for m in session_marks(doc, g)[0] if mark_status(g, m, img)[0] == 'à faire']
    if todo and not args.force:
        raise SystemExit(f'{len(todo)} marque(s) de l\'humain non respectée(s) : `agent.py marks {args.session}` (ou --force)')
    if flags and not args.force:
        raise SystemExit(f'{len(flags)} question(s) à l\'humain encore ouvertes (`cards` puis `review`, ou --force)')
    zd = zones_doc(doc, g, flags)
    out = args.out or os.path.join(ROOT, 'data', 'zones', f'{doc["map"]["id"]}_{doc["name"]}_agent_{datetime.date.today().isoformat()}.mapzones.json')
    json.dump(zd, open(out, 'w', encoding='utf-8'), ensure_ascii=False)
    print(f'{len(zd["zones"])} zone(s), {len(g.nodes)} nœuds, {g.total_length():.0f} px → {rel(out)}')


# ---- validation humaine ----------------------------------------------------------------------------------------------
def review_files(session=None):
    if not os.path.isdir(REVIEW_DIR):
        return []
    out = []
    for f in sorted(os.listdir(REVIEW_DIR)):
        if f.endswith('.review.json'):
            d = json.load(open(os.path.join(REVIEW_DIR, f), encoding='utf-8'))
            if session is None or d.get('session') == session:
                out.append((os.path.join(REVIEW_DIR, f), d))
    return out


def wilson(k, n, z=1.96):
    if not n:
        return None
    p = k / n; den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [round(max(0.0, c - h), 3), round(min(1.0, c + h), 3)]


def review_summary(session):
    """Ce que l'humain a répondu sur cette session : par type de carte, ok / faux / pas sûr / en attente."""
    out = {}
    for _, d in review_files(session):
        for c in d['cards']:
            s = out.setdefault(c['kind'], {'ok': 0, 'ko': 0, 'unsure': 0, 'pending': 0})
            s[c.get('verdict') or 'pending'] += 1
    for s in out.values():
        n = s['ok'] + s['ko']
        s['error_rate_95'] = wilson(s['ko'], n)
    return out


CTX_MARGIN = 110      # px carte montrés autour du cadre d'une carte de validation (l'humain peut s'y déplacer)


def graph_snapshot(g, boxes):
    """Graphe réduit aux nœuds situés dans l'une des boîtes : ce que la page de validation dessine et laisse sélectionner."""
    keep = {n for n, p in g.nodes.items() if any(b[0] <= p['x'] <= b[2] and b[1] <= p['y'] <= b[3] for b in boxes)}
    opn = getattr(g, 'open', set())
    return {'nodes': [{'id': n, 'x': round(g.nodes[n]['x'], 2), 'y': round(g.nodes[n]['y'], 2),
                       'kind': 'intersection' if g.degree(n) >= 3 else g.nodes[n].get('kind', 'normal'), 'open': n in opn} for n in sorted(keep)],
            'edges': [[a, b] for a, b in g.edges if a in keep and b in keep]}


def cmd_cards(args):
    doc = load_session(args.session)
    img, _ = load_map(doc['map']['id'])
    g, flags, _ = replay(doc)
    rng = random.Random(args.rng)
    batch = args.name or f'{doc["name"]}-{datetime.datetime.now().strftime("%Y%m%d-%H%M")}'
    img_dir = os.path.join(REVIEW_DIR, batch)          # les images du lot vont avec lui : le serveur les sert par /api/review
    os.makedirs(img_dir, exist_ok=True)
    w, h = [int(v) for v in args.size.lower().split('x')]
    cards, ref = [], None

    def add(kind, cx, cy, q, why, flag=None, size=None):
        i = len(cards) + 1
        cw, ch = size or (w, h)
        clip = lambda b: [max(0, b[0]), max(0, b[1]), min(img.width, b[2]), min(img.height, b[3])]
        bbox = clip([cx - cw / 2, cy - ch / 2, cx + cw / 2, cy + ch / 2])
        ctx = [int(v) for v in clip([bbox[0] - CTX_MARGIN, bbox[1] - CTX_MARGIN, bbox[2] + CTX_MARGIN, bbox[3] + CTX_MARGIN])]
        name = f'{i:03d}.png'
        img.crop(tuple(ctx)).save(os.path.join(img_dir, name))        # l'extrait brut : le tracé est dessiné par la page
        cards.append({'id': i, 'kind': kind, 'bbox': [round(float(v), 1) for v in bbox], 'ctx': ctx, 'img': name, 'q': q, 'why': why,
                      'verdict': None, 'note': '', 'marks': []} | ({'flag': [round(flag[0], 1), round(flag[1], 1)]} if flag else {}))

    for f in flags.values():                                   # 1. les questions que l'agent se pose
        add('question', f['x'], f['y'], f['q'], 'question de l\'agent (triangle violet)', flag=(f['x'], f['y']))
    if args.bench:                                             # 2. les désaccords avec une annotation humaine (bench.json)
        rep = json.load(open(args.bench, encoding='utf-8'))
        ref = load_ref(os.path.join(ROOT, rep['ref']))
        for key, kind, q, mn in (
                ('extra_by_agent', 'en plus', 'Magenta = l\'agent, bleu = l\'annotation humaine. Ce que l\'agent a tracé EN PLUS ici (magenta seul) est-il une vraie galerie, bien suivie ?', 30),
                ('missed_by_agent', 'oubli', 'Magenta = l\'agent, bleu = l\'annotation humaine. Ce qui est en bleu seul ici est-il une galerie que l\'agent aurait dû tracer ?', 12)):
            for c in [c for c in rep[key] if c['px'] >= mn][:args.bench_top]:
                bw, bh = c['bbox'][2] - c['bbox'][0] + 50, c['bbox'][3] - c['bbox'][1] + 50
                sc = min(1.0, 240 / bw, 180 / bh)                # un grand paquet : on montre son centre
                add(kind, c['x'], c['y'], q, f'{c["px"]} px de désaccord avec {os.path.basename(rep["ref"])}',
                    size=(max(w, bw * sc), max(h, bh * sc)))
    if args.issues:                                            # 3. ce que les contrôles automatiques ont relevé
        for sev, kind, x, y, text in check_graph(img, g)[:args.issues]:
            add('contrôle', x, y, 'Le tracé magenta est-il juste ici ?', f'{kind} : {text}')
    # 4. fenêtres tirées au hasard là où l'agent a tracé : mesure du taux d'erreur
    P = sample_graph(g, every=4.0)
    cells = sorted({(int(x // (w * 0.6)), int(y // (h * 0.6))) for x, y in P}) if len(P) else []
    rng.shuffle(cells)
    for cx, cy in cells[:args.sample]:
        Q = P[(P[:, 0] // (w * 0.6) == cx) & (P[:, 1] // (h * 0.6) == cy)]
        add('fenêtre', float(Q[:, 0].mean()), float(Q[:, 1].mean()),
            'Dans le cadre pointillé, le tracé magenta est-il juste : sur des galeries réelles, bien raccordé, sans galerie oubliée ?', 'tirage au hasard')
    boxes = [c['ctx'] for c in cards]
    os.makedirs(REVIEW_DIR, exist_ok=True)
    out = os.path.join(REVIEW_DIR, f'{batch}.review.json')
    json.dump({'format': REVIEW_FORMAT, 'batch': batch, 'session': doc['name'], 'map': doc['map']['id'],
               'created': datetime.datetime.now().isoformat(timespec='seconds'), 'events': len(doc['events']),
               'legend': 'magenta = tracé de l\'agent · bleu = annotation humaine de référence (si présente) · cercle orange = carrefour · '
                         'carré rouge = cul-de-sac · cercle bleu clair = bout laissé ouvert (la galerie continue) · triangle violet = question · '
                         'cadre pointillé = ce sur quoi porte la question',
               'graph': graph_snapshot(g, boxes), 'ref': graph_snapshot(ref, boxes) if ref is not None else None,
               'cards': cards}, open(out, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    kinds = {}
    for c in cards:
        kinds[c['kind']] = kinds.get(c['kind'], 0) + 1
    print(f'lot « {batch} » : {len(cards)} carte(s) ({", ".join(f"{v} {k}" for k, v in kinds.items())}) → {out}\n'
          f'   à valider dans l\'app : /app/review.html?batch={batch}')


# ---- les marques de l'humain : des faits sur la carte, à respecter par toute annotation ------------------------------
MARK_NAMES = {'culdesac': 'cul-de-sac', 'continue': 'ça continue', 'carrefour': 'carrefour', 'manquante': 'galerie manquante',
              'hors': 'tracé hors galerie', 'mur': 'passage fermé', 'note': 'remarque'}
MARK_COLORS = {'culdesac': (198, 40, 40), 'continue': (23, 128, 61), 'carrefour': (224, 122, 0), 'manquante': (23, 128, 61),
               'hors': (198, 40, 40), 'mur': (122, 31, 31), 'note': (124, 58, 237)}
CONF_NAMES = {'sur': 'sûr', 'probable': 'plutôt sûr', 'doute': 'pas sûr'}


WAIVED = os.path.join(SESS_DIR, 'marks-waived.json')     # marques que l'humain a reprises : {id de marque: {why, date}}


def load_waived():
    return json.load(open(WAIVED, encoding='utf-8')) if os.path.isfile(WAIVED) else {}


def all_marks(map_id):
    """Toutes les marques posées par l'humain sur cette carte, tous lots et toutes sessions confondus, dans l'ordre."""
    out = []
    for _, d in review_files(None):
        if d.get('map') != map_id:
            continue
        for c in d['cards']:
            for m in c.get('marks') or []:
                out.append(m | {'batch': d['batch'], 'card': c['id'], 'n': len(out) + 1})
    return out


def session_marks(doc, g, margin=40.0):
    """Les marques de l'humain qui concernent cette session : celles qui tombent dans la zone qu'elle couvre (son plan de
    tuiles, ou l'emprise de son tracé, à `margin` px près). Une marque posée à l'autre bout de la carte est un fait à
    respecter par la session qui annotera cet endroit, pas par celle-ci. Renvoie (dans la zone, ailleurs)."""
    boxes = [ev['bbox'] for ev in doc['events'] if ev['t'] == 'plan']
    if g.nodes:
        boxes.append(list(g.bbox()))
    marks = all_marks(doc['map']['id'])
    inside = lambda m: any(b[0] - margin <= mark_center(m)[0] <= b[2] + margin and b[1] - margin <= mark_center(m)[1] <= b[3] + margin for b in boxes)
    return [m for m in marks if inside(m)], [m for m in marks if not inside(m)]


def mark_center(m):
    P = np.array([[sg[0], sg[1]] for sg in m['segs']] + [[sg[2], sg[3]] for sg in m['segs']] if m['type'] == 'hors' else m['pts'], float)
    return float(P[:, 0].mean()), float(P[:, 1].mean())


def segs_cross(p, q, a, b):
    """Point d'intersection des segments p-q et a-b, ou None."""
    d1, d2 = (q[0] - p[0], q[1] - p[1]), (b[0] - a[0], b[1] - a[1])
    den = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(den) < 1e-9:
        return None
    t = ((a[0] - p[0]) * d2[1] - (a[1] - p[1]) * d2[0]) / den
    u = ((a[0] - p[0]) * d1[1] - (a[1] - p[1]) * d1[0]) / den
    return (p[0] + t * d1[0], p[1] + t * d1[1]) if 0 <= t <= 1 and 0 <= u <= 1 else None


def is_loop(pts):
    return len(pts) >= 4 and math.dist(pts[0], pts[-1]) <= 6 and sum(math.dist(a, b) for a, b in zip(pts, pts[1:])) > 30


def mark_status(g, m, img=None):
    """Le graphe respecte-t-il cette marque ? (état, précision) — état : 'fait', 'à faire', 'info'.
    Avec `img`, une galerie manquante est jugée sur le trait de l'humain recentré par le moteur d'accrochage (son trait
    à main levée est souvent à 4–6 px de l'axe)."""
    t, pts = m['type'], m.get('pts') or []
    w = load_waived().get(m.get('id'))
    if w:
        return 'info', f'écartée le {w["date"]} : {w["why"]}'
    if t == 'note':
        return 'info', ''
    if not g.edges:
        return ('fait', 'rien de tracé ici') if t in ('hors', 'mur') else ('à faire', 'rien de tracé')
    if t == 'culdesac':
        ends = [n for n in g.nodes if g.nodes[n]['kind'] == 'end']
        d = min((math.dist(g.xy(n), pts[0]) for n in ends), default=math.inf)
        if d <= 6:
            return 'fait', f'cul-de-sac posé à {d:.1f} px'
        dg = float(dist_to_graph([pts[0]], g)[0])
        return 'à faire', ('le tracé passe ici sans s\'arrêter' if dg <= 5 else f'aucun tracé ici (le plus proche à {dg:.0f} px) : la galerie qui arrive par le côté ouvert reste à tracer')
    if t == 'continue':
        da, db = dist_to_graph(pts, g)
        return ('fait', 'tracé présent dans ce sens') if da <= 5 and db <= 5 else ('à faire', f'tracé à {da:.0f} px du départ de la flèche, {db:.0f} px de sa pointe')
    if t == 'carrefour':
        d = min((math.dist(g.xy(n), pts[0]) for n in g.nodes if g.degree(n) >= 3), default=math.inf)
        return ('fait', f'carrefour à {d:.1f} px') if d <= 10 else ('à faire', f'pas de carrefour à moins de 10 px (le plus proche à {d:.0f} px)')
    if t == 'manquante':
        # le trait affirme : « une galerie relie ce bout-ci à ce bout-là ». Respecté si le tracé passe près des deux bouts
        # (un trait à main levée est souvent à 4–6 px de l'axe) et les relie par un chemin de longueur comparable.
        L = sum(math.dist(a, b) for a, b in zip(pts, pts[1:]))
        if is_loop(pts):                                   # une boucle (rond-point) : jugée sur sa couverture, pas sur ses bouts
            P = []
            for a, b in zip(pts, pts[1:]):
                k = max(1, int(math.dist(a, b) / 2))
                P += [(a[0] + (b[0] - a[0]) * i / k, a[1] + (b[1] - a[1]) * i / k) for i in range(k + 1)]
            f = float((dist_to_graph(P, g) <= 4).mean())
            return ('fait', f'boucle tracée à {f:.0%}') if f >= 0.8 else ('à faire', f'{f:.0%} seulement de la boucle a un tracé à moins de 4 px')
        pa, pb = g.project(*pts[0]), g.project(*pts[-1])
        if pa[0] > 7 or pb[0] > 7:
            return 'à faire', f'le tracé est à {pa[0]:.0f} px d\'un bout du trait et à {pb[0]:.0f} px de l\'autre'
        import heapq
        dist = {}
        heap = [(pa[3] * g.length(pa[1], pa[2]), pa[1]), ((1 - pa[3]) * g.length(pa[1], pa[2]), pa[2])]
        goal = {pb[1]: pb[3] * g.length(pb[1], pb[2]), pb[2]: (1 - pb[3]) * g.length(pb[1], pb[2])}
        best = abs(pa[3] - pb[3]) * g.length(pa[1], pa[2]) if {pa[1], pa[2]} == {pb[1], pb[2]} and pa[1] == pb[1] else math.inf
        while heap:
            d, u = heapq.heappop(heap)
            if u in dist or d > 1.6 * L + 12:
                continue
            dist[u] = d
            if u in goal:
                best = min(best, d + goal[u])
            for w in g.adj[u]:
                if w not in dist:
                    heapq.heappush(heap, (d + g.length(u, w), w))
        if best <= 1.6 * L + 12:
            return 'fait', f'les deux bouts du trait sont reliés par {best:.0f} px de tracé (trait : {L:.0f} px)'
        return 'à faire', 'le tracé passe près des deux bouts du trait mais ne les relie pas'
    if t == 'hors':
        P = [((sg[0] + sg[2]) / 2, (sg[1] + sg[3]) / 2) for sg in m['segs']]
        f = float((dist_to_graph(P, g) <= 0.75).mean())
        return ('fait', 'retiré') if f < 0.2 else ('à faire', f'{f:.0%} de ce tracé est encore là')
    if t == 'mur':
        hits = [e for e in g.edges if segs_cross(pts[0], pts[1], g.xy(e[0]), g.xy(e[1]))]
        return ('fait', 'aucun tracé ne franchit ce trait') if not hits else ('à faire', f'{len(hits)} arête(s) franchissent ce trait')
    return 'info', ''


def describe_mark(m):
    cx, cy = mark_center(m)
    return (f'H{m["n"]} {MARK_NAMES[m["type"]]} ({cx:.0f},{cy:.0f}), {CONF_NAMES[m["conf"]]}'
            + (f' — « {m["text"]} »' if m.get('text') else '') + f'  [{m["batch"]} #{m["card"]}]')


def draw_human(dr, T, marks, fnt):
    """Les marques de l'humain sur une tuile : même géométrie que sur la page de validation, étiquette H<n>."""
    for m in marks:
        c, pts = MARK_COLORS[m['type']], m.get('pts') or []
        if m['type'] == 'hors':
            for sg in m['segs']:
                dr.line([T(sg[0], sg[1]), T(sg[2], sg[3])], fill=c, width=5)
        elif m['type'] == 'culdesac':
            f, o = pts
            L = max(4.0, math.dist(f, o)); d = ((o[0] - f[0]) / (math.dist(f, o) or 1), (o[1] - f[1]) / (math.dist(f, o) or 1))
            n, hw = (-d[1], d[0]), m.get('w', 6) / 2
            U = [(f[0] + n[0] * hw + d[0] * L, f[1] + n[1] * hw + d[1] * L), (f[0] + n[0] * hw, f[1] + n[1] * hw),
                 (f[0] - n[0] * hw, f[1] - n[1] * hw), (f[0] - n[0] * hw + d[0] * L, f[1] - n[1] * hw + d[1] * L)]
            dr.line([T(*p) for p in U], fill=c, width=3)
        elif len(pts) == 1:
            u, v = T(*pts[0]); dr.ellipse([u - 9, v - 9, u + 9, v + 9], outline=c, width=3)
        else:
            dr.line([T(*p) for p in pts], fill=c, width=3)
            if m['type'] == 'continue':
                u, v = T(*pts[1]); dr.ellipse([u - 4, v - 4, u + 4, v + 4], fill=c)
        u, v = T(*mark_center(m))
        dr.text((u + 10, v + 4), f'H{m["n"]} {MARK_NAMES[m["type"]]}' + ('' if m['conf'] == 'sur' else f' ({CONF_NAMES[m["conf"]]})'),
                fill=c, font=fnt, stroke_width=2, stroke_fill=(255, 255, 255))


def apply_mark(doc, img, g, m):
    """Applique une marque de façon mécanique quand c'est possible. Renvoie ce qui a été fait, ou None."""
    t, pts = m['type'], m.get('pts') or []
    ref = {'mark': m['id'], 'batch': m['batch']}
    if t == 'hors':
        doc['events'].append({'t': 'rm_near', 'segs': m['segs'], 'r': 1.0} | ref)
        return f'{len(m["segs"])} arête(s) retirées'
    if t == 'mur':
        cuts = [segs_cross(pts[0], pts[1], g.xy(a), g.xy(b)) for a, b in g.edges]
        cuts = [c for c in cuts if c]
        for x, y in cuts:
            doc['events'].append({'t': 'cut', 'x': round(x, 2), 'y': round(y, 2), 'open_dir': None} | ref)
        return f'tracé coupé en {len(cuts)} endroit(s), cul-de-sac de chaque côté' if cuts else None
    if t == 'culdesac':
        if any(g.degree(n) == 1 and math.dist(g.xy(n), pts[0]) <= 6 for n in g.nodes):
            doc['events'].append({'t': 'end_at', 'x': pts[0][0], 'y': pts[0][1]} | ref)     # le tracé s'arrête déjà là : c'est un cul-de-sac
            return 'le bout de galerie qui s\'arrêtait ici est marqué cul-de-sac'
        if float(dist_to_graph([pts[0]], g)[0]) > 5:
            # rien à couper : le U dit que la galerie arrive par son côté ouvert. On la trace du fond jusqu'au tracé
            # existant le plus proche de ce côté-là (≤ 30 px, dans un cône de 60°) ; sinon c'est à faire à l'œil.
            L = math.dist(pts[0], pts[1]) or 1
            d = ((pts[1][0] - pts[0][0]) / L, (pts[1][1] - pts[0][1]) / L)
            P = sample_graph(g, every=1.0)
            V = P - np.array(pts[0]); D = np.hypot(V[:, 0], V[:, 1])
            cone = (D > 3) & (D <= 30) & ((V[:, 0] * d[0] + V[:, 1] * d[1]) >= D * math.cos(math.radians(60)))
            if not cone.any():
                return None
            tgt = P[cone][D[cone].argmin()]
            ev, Q = path_event(img, g, [tuple(pts[0]), (float(tgt[0]), float(tgt[1]))], end0=True)
            if not ev['runs'] or ev['stats']['wall'] > 2:
                return None
            doc['events'].append(ev | ref)
            heal(doc, img, Q)
            return f'petite galerie tracée du fond du U jusqu\'au tracé voisin ({ev["stats"]["px"]} px), cul-de-sac au fond (à regarder)'
        L = math.dist(pts[0], pts[1]) or 1
        doc['events'].append({'t': 'cut', 'x': pts[0][0], 'y': pts[0][1],
                              'open_dir': [round((pts[1][0] - pts[0][0]) / L, 3), round((pts[1][1] - pts[0][1]) / L, 3)]} | ref)
        return 'tracé coupé au fond du U ; cul-de-sac posé côté ouvert, l\'autre côté laissé ouvert (à regarder)'
    if t == 'manquante':
        # le trait de l'humain est fiable à 2–3 px : tube serré, pour ne pas glisser dans un couloir voisin. Une boucle
        # fermée se trace en deux moitiés (un chemin va d'un point à un autre).
        way = [tuple(p) for p in pts]
        parts = [way[:len(way) // 2 + 1], way[len(way) // 2:]] if is_loop(pts) else [way]
        px = 0
        for part in parts:
            ev, P = path_event(img, replay(doc)[0], part, tube_r=4.0)
            if ev['runs']:
                doc['events'].append(ev | ref); px += ev['stats']['px']
                heal(doc, img, P)
        return f'galerie tracée depuis le trait de l\'humain ({px} px, à regarder)' if px else None
    return None


def cmd_marks(args):
    """Les marques de l'humain confrontées au tracé de la session : ce qui est respecté, ce qui reste à faire."""
    doc = load_session(args.session)
    img, _ = load_map(doc['map']['id'])
    g, _, _ = replay(doc)
    marks, elsewhere = session_marks(doc, g)
    if not marks:
        print(f'aucune marque de l\'humain dans la zone de cette session ({len(elsewhere)} ailleurs sur la carte)'); return
    if args.waive:                                         # l'humain est revenu sur ces marques : elles ne s'imposent plus
        if not args.why:
            raise SystemExit('--waive demande --why "la raison, avec qui l\'a dit et quand"')
        w = load_waived()
        for spec in args.waive:
            m = next((m for m in marks + elsewhere if f'H{m["n"]}' == spec), None)
            if m is None:
                raise SystemExit(f'marque inconnue : {spec}')
            w[m['id']] = {'why': args.why, 'date': datetime.date.today().isoformat(), 'mark': describe_mark(m)}
        json.dump(w, open(WAIVED, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
        print(f'{len(args.waive)} marque(s) écartée(s) → {rel(WAIVED)}')
    applied = {}
    if args.apply:                                         # d'abord ce qui retire, puis ce qui ajoute, puis ce qui ferme
        for kind in ('hors', 'mur', 'manquante', 'culdesac'):     # un cul-de-sac ferme souvent la galerie que l'humain vient de dessiner
            for m in marks:
                if m['type'] == kind and mark_status(g, m, img)[0] == 'à faire' and (m['conf'] != 'doute' or args.doubt):
                    done = apply_mark(doc, img, g, m)
                    if done:
                        applied[m['n']] = done
                        g, _, _ = replay(doc)
    for m in marks:
        st, why = mark_status(g, m, img)
        done = applied.get(m['n'])
        if st != 'fait' or args.all or done:
            print(f'  {"✓" if st == "fait" else ("·" if st == "info" else "✗")} {describe_mark(m)}\n      {st}' + (f' : {why}' if why else '')
                  + (f'\n      appliqué : {done}' if done else ''))
        if args.render and st == 'à faire':
            cx, cy = mark_center(m)
            png = os.path.join(out_dir(args.session), f'mark_H{m["n"]}.png')
            render(img, [cx - 70, cy - 50, cx + 70, cy + 50], 7, png, [(g, C_AGENT, {})], human=[m], ids=True)
            print(f'      image : {rel(png)}')
    if args.apply:
        save_session(args.session, doc)
    n = {k: sum(1 for m in marks if mark_status(g, m, img)[0] == k) for k in ('fait', 'à faire', 'info')}
    print(f'{len(marks)} marque(s) de l\'humain : {n["fait"]} respectées, {n["à faire"]} à faire, {n["info"]} remarque(s) ou écartée(s)'
          + ('' if args.all or not n['fait'] else ' (--all pour tout lister)')
          + (f' ; {len(elsewhere)} autre(s) hors de la zone de cette session' if elsewhere else ''))


def cmd_review(args):
    files = review_files(args.session)
    if not files:
        print('aucun lot de cartes pour cette session (`agent.py cards <session>`)'); return
    for path, d in files:
        cs = d['cards']
        done = [c for c in cs if c.get('verdict')]
        print(f'lot « {d["batch"]} » : {len(done)}/{len(cs)} cartes répondues, {sum(len(c.get("marks") or []) for c in cs)} marque(s)')
        for c in cs:
            marks = c.get('marks') or []
            if c.get('verdict') in ('ko', 'unsure') or marks or c.get('note') or (c['kind'] == 'question' and c.get('verdict')):
                cx, cy = (c['bbox'][0] + c['bbox'][2]) / 2, (c['bbox'][1] + c['bbox'][3]) / 2
                print(f'  #{c["id"]} {c["kind"]:9s} {c.get("verdict") or "—":6s} ({cx:.0f},{cy:.0f}) « {c["q"]} »'
                      + (f'\n      remarque générale : {c["note"]}' if c.get('note') else ''))
                for m in marks:
                    mx, my = mark_center(m)
                    print(f'      · {MARK_NAMES[m["type"]]} ({mx:.0f},{my:.0f}), {CONF_NAMES[m["conf"]]}' + (f' — « {m["text"]} »' if m.get('text') else ''))
    summ = review_summary(args.session)
    for kind, s in summ.items():
        n = s['ok'] + s['ko']
        ci = f' ; taux d\'erreur {s["ko"] / n:.0%} (IC 95 % {s["error_rate_95"][0]:.0%}–{s["error_rate_95"][1]:.0%})' if n else ''
        print(f'{kind} : {s["ok"]} justes, {s["ko"]} à corriger, {s["unsure"]} pas sûr, {s["pending"]} en attente{ci}')
    print('les marques confrontées au tracé courant : `agent.py marks <session>`')


# ---- la légende : comment l'agent lit la carte, à faire valider par l'humain ------------------------------------------
LEGEND_DIR = os.path.join(ROOT, 'data', 'legend')


def load_legend(map_id):
    p = os.path.join(LEGEND_DIR, f'{map_id}.legend.json')
    if not os.path.isfile(p):
        raise SystemExit(f'pas de légende pour cette carte : {rel(p)}')
    return json.load(open(p, encoding='utf-8'))


def wrap(dr, text, fnt, width):
    lines, cur = [], ''
    for word in text.split():
        t = (cur + ' ' + word).strip()
        if dr.textlength(t, font=fnt) <= width or not cur:
            cur = t
        else:
            lines.append(cur); cur = word
    return lines + ([cur] if cur else [])


def cmd_legend(args):
    """La légende de la carte telle que l'agent la lit (data/legend/<carte>.legend.json) : la lister, en faire une
    planche d'images, ou un lot de cartes à valider (une carte par exemple de chaque signe)."""
    img, info = load_map(args.map)
    leg = load_legend(info['id'])
    entries = leg['entries']
    if args.sheet:
        cols, cw, ih, th = 3, 430, 250, 150
        rows = -(-len(entries) // cols)
        sheet = Image.new('RGB', (cols * cw, rows * (ih + th)), (255, 255, 255))
        dr = ImageDraw.Draw(sheet); fb, fn = font(15), font(12)
        for i, en in enumerate(entries):
            x0, y0 = (i % cols) * cw, (i // cols) * (ih + th)
            b = en['exemples'][0]
            z = min((cw - 20) / (b[2] - b[0]), (ih - 10) / (b[3] - b[1]))
            tile = img.crop(tuple(b)).resize((int((b[2] - b[0]) * z), int((b[3] - b[1]) * z)), Image.BICUBIC)
            sheet.paste(tile, (x0 + (cw - tile.width) // 2, y0 + 5))
            dr.rectangle([x0 + 2, y0 + 2, x0 + cw - 3, y0 + ih + th - 3], outline=(210, 214, 222))
            c = {'sûr': (23, 128, 61), 'probable': (138, 97, 0), 'doute': (198, 40, 40)}[en['confiance']]
            dr.text((x0 + 10, y0 + ih + 4), f'{i + 1}. {en["nom"]}', fill=(0, 0, 0), font=fb)
            dr.text((x0 + cw - 10, y0 + ih + 6), en['confiance'], fill=c, font=fn, anchor='ra')
            y = y0 + ih + 26
            for ln in (wrap(dr, en['lecture'], fn, cw - 20) + wrap(dr, '→ ' + en['annotation'], fn, cw - 20))[:8]:
                dr.text((x0 + 10, y), ln, fill=(40, 44, 52), font=fn); y += 15
        os.makedirs(os.path.dirname(os.path.abspath(args.sheet)), exist_ok=True)
        sheet.save(args.sheet)
        print(f'planche de la légende ({len(entries)} signes) → {args.sheet}')
    if args.cards:
        batch = args.cards
        img_dir = os.path.join(REVIEW_DIR, batch)
        os.makedirs(img_dir, exist_ok=True)
        cards = []
        g = replay(load_session(args.session))[0] if args.session else None      # avec --session : le tracé de l'agent par-dessus
        for en in entries:
            if args.only and en['id'] not in args.only:
                continue
            for k, b in enumerate(en['exemples']):
                i = len(cards) + 1
                ctx = [int(max(0, b[0] - CTX_MARGIN)), int(max(0, b[1] - CTX_MARGIN)), int(min(img.width, b[2] + CTX_MARGIN)), int(min(img.height, b[3] + CTX_MARGIN))]
                name = f'{i:03d}.png'
                img.crop(tuple(ctx)).save(os.path.join(img_dir, name))
                q = f'{en["nom"]} — je lis : {en["lecture"]} Ce que j\'en fais : {en["annotation"]}' + (f' Ma question : {en["question"]}' if en.get('question') and k == 0 else '')
                cards.append({'id': i, 'kind': 'légende', 'entry': en['id'], 'bbox': [float(v) for v in b], 'ctx': ctx, 'img': name, 'q': q,
                              'why': f'signe {entries.index(en) + 1}/{len(entries)}' + (f', exemple {k + 1}/{len(en["exemples"])}' if len(en['exemples']) > 1 else '')
                                     + f' · je le tiens de : {en["source"]} · je suis : {en["confiance"]}',
                              'verdict': None, 'note': '', 'marks': []})
        out = os.path.join(REVIEW_DIR, f'{batch}.review.json')
        json.dump({'format': REVIEW_FORMAT, 'batch': batch, 'session': f'légende:{info["id"]}', 'map': info['id'],
                   'created': datetime.datetime.now().isoformat(timespec='seconds'),
                   'legend': 'Le cadre pointillé montre un exemple du signe. « Tout est juste » : je lis bien ce signe et j\'en fais ce qu\'il faut. '
                             'Sinon « À corriger », avec une remarque (outil Remarque, ou le champ de la carte) qui dit ce que c\'est vraiment.',
                   'graph': graph_snapshot(g, [c['ctx'] for c in cards]) if g is not None else {'nodes': [], 'edges': []}, 'ref': None,
                   'cards': cards}, open(out, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
        print(f'lot « {batch} » : {len(cards)} carte(s) pour {len(entries)} signes → {out}\n   à valider dans l\'app : /app/review.html?batch={batch}')
    if not args.sheet and not args.cards:
        answers = {}
        for _, d in review_files(f'légende:{info["id"]}'):
            for c in d['cards']:
                if c.get('verdict') or c.get('note') or c.get('marks'):
                    answers.setdefault(c['entry'], []).append(c)
        for i, en in enumerate(entries):
            print(f'{i + 1:2d}. {en["nom"]}  [{en["confiance"]} — {en["source"]}]\n      je lis : {en["lecture"]}\n      j\'en fais : {en["annotation"]}'
                  + (f'\n      question : {en["question"]}' if en.get('question') else ''))
            for c in answers.get(en['id'], []):
                v = {'ok': 'JUSTE', 'ko': 'À CORRIGER', 'unsure': 'NE SAIT PAS', None: '—'}[c.get('verdict')]
                print(f'      → réponse de l\'humain : {v}' + (f' — {c["note"]}' if c.get('note') else ''))
                for m in c.get('marks') or []:
                    mx, my = mark_center(m)
                    print(f'         · {MARK_NAMES[m["type"]]} ({mx:.0f},{my:.0f}), {CONF_NAMES[m["conf"]]}' + (f' — « {m["text"]} »' if m.get('text') else ''))


def cmd_status(args):
    if not os.path.isdir(SESS_DIR):
        print('aucune session'); return
    for f in sorted(os.listdir(SESS_DIR)):
        if not f.endswith('.agent.json'):
            continue
        doc = json.load(open(os.path.join(SESS_DIR, f), encoding='utf-8'))
        g, flags, tiles = replay(doc)
        tl = f', tuiles {len(set(tiles["done"]))}/{len(tiles["plan"]["tiles"])}' if tiles['plan'] else ''
        rv = review_summary(doc['name'])
        pend = sum(s['pending'] for s in rv.values())
        print(f'{doc["name"]:28s} {len(doc["events"]):4d} év., {g.total_length():7.0f} px, '
              f'{sum(1 for n in g.nodes if g.degree(n) >= 3):3d} carrefours, {len(g.open):3d} ouverts, {len(flags)} question(s){tl}'
              + (f', {pend} carte(s) en attente de l\'humain' if pend else '') + (f' — {doc["note"]}' if doc.get('note') else ''))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)

    def view_opts(p):
        p.add_argument('--at', help='x,y : centre de la vue')
        p.add_argument('--bbox', help='x0,y0,x1,y1 (au lieu de --at et --size)')
        p.add_argument('--size', default='280x200', help='largeur×hauteur en px carte (défaut 280x200)')
        p.add_argument('--zoom', type=float, default=4, help='agrandissement (défaut 4 ; < 1 pour une vue d\'ensemble)')
        p.add_argument('--layer', action='append', help='calque en plus : ref:<fichier> (bleu) ou model:<fichier> (rouge) — '
                       'projet, zones, session d\'agent ou trace_graph.json')

    p = sub.add_parser('new', help='créer une session'); p.set_defaults(fn=cmd_new)
    p.add_argument('session'); p.add_argument('--map'); p.add_argument('--note'); p.add_argument('--force', action='store_true')
    p.add_argument('--annotator', default='claude', help='qui annote (nom du modèle), pour la provenance')

    p = sub.add_parser('view', help='rendre une tuile (session « - » : la carte seule)'); p.set_defaults(fn=cmd_view)
    p.add_argument('session'); view_opts(p); p.add_argument('--map')
    p.add_argument('--clean', action='store_true', help='la carte seule, sans aucun tracé')
    p.add_argument('--marks', action='store_true', help='dessiner les marques de l\'humain (H<n>)')
    p.add_argument('--ids', nargs='?', const=True, help='numéros des nœuds remarquables (« all » : tous)')
    p.add_argument('-o', '--out')

    p = sub.add_parser('path', help='tracer une galerie par des points approximatifs'); p.set_defaults(fn=cmd_path)
    p.add_argument('session'); p.add_argument('points', nargs='+', metavar='x,y')
    p.add_argument('--end0', action='store_true', help='le premier point est un cul-de-sac')
    p.add_argument('--end1', action='store_true', help='le dernier point est un cul-de-sac')
    p.add_argument('--snap', type=float, default=9, help='rayon d\'accrochage des bouts (px)')
    p.add_argument('--raw', action='store_true', help='sans accrochage : segments droits entre les points (salle, galerie large)')
    p.add_argument('--tube', type=float, help='rayon du tube autour des points donnés (défaut 7 px) : plus serré quand les points sont fiables et que deux couloirs se côtoient')
    p.add_argument('--no-view', action='store_true')
    p.add_argument('--no-heal', action='store_true', help='ne pas raccorder automatiquement les bouts qui frôlent un autre tracé')

    p = sub.add_parser('end', help='marquer un bout comme cul-de-sac (--open : le rouvrir)'); p.set_defaults(fn=cmd_end)
    p.add_argument('session'); p.add_argument('nodes', nargs='+', metavar='nN|x,y'); p.add_argument('--open', action='store_true')

    p = sub.add_parser('rm', help='retirer des nœuds, une arête, un rectangle, ou un tronçon entre deux nœuds'); p.set_defaults(fn=cmd_rm)
    p.add_argument('session'); p.add_argument('nodes', nargs='*', metavar='nN|x,y')
    p.add_argument('--edge', nargs=2, metavar='N'); p.add_argument('--box'); p.add_argument('--between', nargs=2, metavar='N')
    p.add_argument('--near', nargs='+', metavar='x,y', help='retirer le tracé couché le long de cette ligne brisée')
    p.add_argument('--r', type=float, default=2.0, help='avec --near : distance maximale à la ligne (px)')

    p = sub.add_parser('link', help='relier deux nœuds par une arête droite'); p.set_defaults(fn=cmd_link)
    p.add_argument('session'); p.add_argument('a'); p.add_argument('b')

    p = sub.add_parser('undo', help='annuler le dernier événement'); p.set_defaults(fn=cmd_undo)
    p.add_argument('session'); p.add_argument('-n', type=int, default=1)

    p = sub.add_parser('retrace', help='rejouer tous les chemins avec le moteur d\'accrochage courant'); p.set_defaults(fn=cmd_retrace)
    p.add_argument('session'); p.add_argument('--snap', type=float, default=9); p.add_argument('--dry', action='store_true')

    p = sub.add_parser('flag', help='poser une question à l\'humain sur un endroit'); p.set_defaults(fn=cmd_flag)
    p.add_argument('session'); p.add_argument('at', nargs='?'); p.add_argument('question', nargs='?'); p.add_argument('--remove', type=int)

    p = sub.add_parser('check', help='défauts mesurables et état de la session'); p.set_defaults(fn=cmd_check)
    p.add_argument('session'); p.add_argument('--open', action='store_true', help='lister les bouts ouverts')
    p.add_argument('--all', action='store_true', help='lister aussi les traits pâles franchis')

    p = sub.add_parser('plan', help='découper une zone en tuiles à parcourir'); p.set_defaults(fn=cmd_plan)
    p.add_argument('session'); p.add_argument('--bbox', required=True); p.add_argument('--size', default='260x190'); p.add_argument('--overlap', type=int, default=30)

    p = sub.add_parser('next', help='rendre la prochaine tuile à faire'); p.set_defaults(fn=cmd_next)
    p.add_argument('session'); p.add_argument('--done', type=int, help='marquer cette tuile comme faite d\'abord')
    p.add_argument('--zoom', type=float, default=4); p.add_argument('--layer', action='append')

    p = sub.add_parser('bench', help='comparer à une annotation de référence'); p.set_defaults(fn=cmd_bench)
    p.add_argument('session'); p.add_argument('--ref', required=True); p.add_argument('--bbox'); p.add_argument('--tol', type=float, default=3.0)
    p.add_argument('--top', type=int, default=12); p.add_argument('-o', '--out')

    p = sub.add_parser('audit', help='faire rejouer l\'annotation par un modèle'); p.set_defaults(fn=cmd_audit)
    p.add_argument('session'); p.add_argument('--model', default='v6-ft'); p.add_argument('--thr', type=float, default=0.5)
    p.add_argument('--device'); p.add_argument('--top', type=int, default=20)

    p = sub.add_parser('cards', help='préparer un lot de cartes à valider par l\'humain'); p.set_defaults(fn=cmd_cards)
    p.add_argument('session'); p.add_argument('--sample', type=int, default=12, help='fenêtres tirées au hasard')
    p.add_argument('--issues', type=int, default=0, help='ajouter les N premiers défauts de `check`')
    p.add_argument('--bench', help='bench.json : ajouter les désaccords avec l\'annotation de référence')
    p.add_argument('--bench-top', type=int, default=8, help='désaccords les plus gros à montrer, par sens')
    p.add_argument('--size', default='150x110', help='cadre d\'une carte en px carte'); p.add_argument('--rng', type=int, default=0)
    p.add_argument('--name')

    p = sub.add_parser('review', help='lire les réponses de l\'humain'); p.set_defaults(fn=cmd_review)
    p.add_argument('session')

    p = sub.add_parser('marks', help='les marques de l\'humain confrontées au tracé : respectées, à faire'); p.set_defaults(fn=cmd_marks)
    p.add_argument('session'); p.add_argument('--all', action='store_true', help='lister aussi celles qui sont respectées')
    p.add_argument('--apply', action='store_true', help='appliquer ce qui est mécanique : retirer le tracé hors galerie, couper aux '
                   'culs-de-sac et passages fermés, tracer les galeries manquantes depuis le trait de l\'humain')
    p.add_argument('--doubt', action='store_true', help='avec --apply : appliquer aussi les marques « pas sûr »')
    p.add_argument('--render', action='store_true', help='rendre une image par marque à faire')
    p.add_argument('--waive', nargs='+', metavar='Hn', help='écarter des marques sur lesquelles l\'humain est revenu (avec --why)')
    p.add_argument('--why', help='avec --waive : la raison')

    p = sub.add_parser('export', help='écrire le fichier de zones pour l\'entraînement'); p.set_defaults(fn=cmd_export)
    p.add_argument('session'); p.add_argument('-o', '--out'); p.add_argument('--force', action='store_true')

    p = sub.add_parser('legend', help='la légende de la carte telle que l\'agent la lit : liste (avec les réponses de l\'humain), planche, cartes à valider')
    p.set_defaults(fn=cmd_legend)
    p.add_argument('--map'); p.add_argument('--sheet', metavar='PNG', help='rendre la planche des signes')
    p.add_argument('--cards', metavar='LOT', help='créer un lot de cartes à valider, une par exemple')
    p.add_argument('--only', nargs='+', metavar='ID', help='avec --cards : seulement ces signes')
    p.add_argument('--session', help='avec --cards : dessiner le tracé de cette session sur les cartes')

    p = sub.add_parser('status', help='toutes les sessions'); p.set_defaults(fn=cmd_status)

    args = ap.parse_args()
    if args.cmd == 'view' and not (args.at or args.bbox):
        ap.error('view : --at x,y ou --bbox x0,y0,x1,y1')
    args.fn(args)


if __name__ == '__main__':
    main()
