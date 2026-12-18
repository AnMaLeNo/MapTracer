#!/usr/bin/env python3
"""Mesure chirurgicale sur une fausse carte (tools/synth.py) : chaque erreur d'un tracé est rattachée à sa cause.

Sur une fausse carte on sait tout ce qui est dessiné. Ce programme compare un tracé — celui d'un modèle (trace.py), d'un
agent (agent.py) ou d'un humain — à la vérité, puis dit *pourquoi* il s'en écarte :

  tracé en trop   suivi d'une galerie de l'étage inférieur, d'un trait de rappel, du front de taille, d'une ligne de
                  surface ; passage fermé franchi ; mauvaise bande d'un rond-point ; tracé qui longe la galerie hors de
                  son axe ; tracé dans le quadrillage, dans une étiquette, dans le vide
  arrêts          là où le tracé s'arrête alors que la galerie continue, ce qu'il y a à cet endroit : une étiquette posée
                  sur la galerie, un trait de rappel qui la croise, une plaque, un puits, un carré barré, un croisement
                  avec l'étage inférieur, un rond-point, une niche, un carrefour dont une branche n'est pas vue… avec la
                  longueur de réseau perdue derrière chaque arrêt
  carrefours, culs-de-sac, passages fermés : retrouvés ou non, par sorte

    python3 tools/synth_eval.py out/synth/synth-001.truth.json trace_out/trace_graph.json -o rapport/
    python3 tools/synth_eval.py out/synth/synth-001.truth.json --agent-sim 2.0 -o rapport/    # un agent simulé : les
        galeries vraies données par des points bruités (écart-type 2 px) au moteur d'accrochage de agent.py
"""
import argparse, json, math, os, random, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from PIL import Image, ImageDraw

import agent as A
import mt_graph as G

TOL = 3.0


def graph_of(d):
    g = G.Graph()
    for n in d['nodes']:
        g.add_node(n['x'], n['y'], n.get('kind', 'normal'), n['id'])
    for a, b in d['edges']:
        g.add_edge(a, b)
    g.open = {n['id'] for n in d['nodes'] if n.get('open')}
    return g


def poly_dist(P, pts):
    """Distance de chaque point de P à la polyligne pts."""
    P = np.asarray(P, float).reshape(-1, 2)
    best = np.full(len(P), np.inf)
    for a, b in zip(pts, pts[1:]) if len(pts) > 1 else [(pts[0], pts[0])]:
        a, b = np.array(a, float), np.array(b, float)
        v = b - a; L2 = max(float(v @ v), 1e-9)
        t = np.clip(((P - a) @ v) / L2, 0, 1)
        best = np.minimum(best, np.hypot(*(a + t[:, None] * v - P).T))
    return best


def in_poly(P, poly):
    P = np.asarray(P, float).reshape(-1, 2)
    x, y = P[:, 0], P[:, 1]
    inside = np.zeros(len(P), bool)
    for (x1, y1), (x2, y2) in zip(poly, poly[1:] + poly[:1]):
        if y1 == y2:
            continue
        hit = ((y1 > y) != (y2 > y)) & (x < (x2 - x1) * (y - y1) / (y2 - y1) + x1)
        inside ^= hit
    return inside


def clusters(P, link=3.0):
    """Regroupe des points par proximité (≤ link px) : liste de tableaux d'indices."""
    P = np.asarray(P, float).reshape(-1, 2)
    if not len(P):
        return []
    cell = {}
    for i, (x, y) in enumerate(P):
        cell.setdefault((int(x // link), int(y // link)), []).append(i)
    seen, out = np.zeros(len(P), bool), []
    for s in range(len(P)):
        if seen[s]:
            continue
        seen[s] = True; stack, grp = [s], []
        while stack:
            i = stack.pop(); grp.append(i)
            cx, cy = int(P[i, 0] // link), int(P[i, 1] // link)
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for j in cell.get((cx + dx, cy + dy), ()):
                        if not seen[j] and abs(P[j, 0] - P[i, 0]) <= link and abs(P[j, 1] - P[i, 1]) <= link:
                            seen[j] = True; stack.append(j)
        out.append(np.array(grp))
    return out


class Truth:
    def __init__(self, path):
        self.doc = json.load(open(path, encoding='utf-8'))
        self.dir = os.path.dirname(os.path.abspath(path))
        self.upper, self.lower = graph_of(self.doc['upper']), graph_of(self.doc['lower'])
        self.at = {tuple(int(v) for v in k.split('-')): v for k, v in self.doc['upper_edges'].items()}
        ob = self.doc['objects']
        by = lambda t: [o for o in ob if o['type'] == t]
        self.leaders, self.surface, self.fronts = by('trait de rappel'), by('surface'), by('front de taille')
        self.labels, self.hatch, self.plaques = by('étiquette'), by('quadrillage'), by('plaque')
        self.puits, self.closures, self.rounds = by('puits'), by('passage fermé'), by('rond-point')
        self.boxes, self.cross, self.niches = by('passage entre étages'), by('croisement des étages'), by('niche')
        self.holes = by('trou')
        # échantillons de la vérité, un par px, avec l'arête dont ils viennent
        pts, eid = [], []
        self.edges = list(self.upper.edges)
        for i, (a, b) in enumerate(self.edges):
            n = max(1, int(self.upper.length(a, b)))
            for k in range(n + 1):
                pts.append(self.upper.lerp(a, b, k / n)); eid.append(i)
        self.P, self.eid = np.array(pts), np.array(eid)

    def edge_at(self, i):
        a, b = self.edges[i]
        return self.at.get((min(a, b), max(a, b)), {})

    def image(self):
        return Image.open(os.path.join(self.dir, self.doc['image'])).convert('RGB')


def near_any(P, objs, key, r):
    if not objs or not len(P):
        return np.zeros(len(P), bool)
    C = np.array([o[key] for o in objs], float)
    return (np.hypot(P[:, None, 0] - C[None, :, 0], P[:, None, 1] - C[None, :, 1]).min(1) <= r)


def cause_false(T, Q, dT):
    """Pourquoi ce paquet de tracé (points Q, à dT de la vérité) n'est-il sur aucune galerie de l'étage supérieur ?"""
    frac = lambda m: float(np.mean(m)) if len(m) else 0.0
    if T.lower.edges and frac(A.dist_to_graph(Q, T.lower) <= 3) >= 0.5:
        return 'galerie de l\'étage inférieur suivie'
    if T.leaders and frac(np.min([poly_dist(Q, o['pts']) for o in T.leaders], 0) <= 2.5) >= 0.4:
        return 'trait de rappel suivi comme une galerie'
    if T.fronts and frac(np.min([poly_dist(Q, o['pts']) for o in T.fronts], 0) <= 3) >= 0.5:
        return 'front de taille suivi'
    for o in T.rounds:
        if frac(np.hypot(Q[:, 0] - o['xy'][0], Q[:, 1] - o['xy'][1]) <= o['r'] + 4) >= 0.5:
            return 'rond-point : mauvaise bande ou centre'
    if near_any(Q, T.closures, 'xy', 5.0).any():
        return 'passage fermé franchi'
    if float(np.median(dT)) <= 7.5:
        return 'sortie par un trou du mur' if near_any(Q, T.holes, 'xy', 4.0).any() else 'longe la galerie, hors de son axe'
    if T.labels and frac(np.any([(Q[:, 0] >= o['box'][0]) & (Q[:, 0] <= o['box'][2]) & (Q[:, 1] >= o['box'][1]) & (Q[:, 1] <= o['box'][3]) for o in T.labels], 0)) >= 0.5:
        return 'dans une étiquette'
    if T.surface and frac(np.min([poly_dist(Q, o['pts']) for o in T.surface], 0) <= 2) >= 0.5:
        return 'ligne de surface suivie'
    if T.hatch and frac(np.any([in_poly(Q, o['poly']) for o in T.hatch], 0)) >= 0.6:
        return 'dans le quadrillage'
    if near_any(Q, T.puits, 'xy', 10.0).any():
        return 'autour d\'un puits'
    return 'dans le vide'


def cause_stop(T, p, idx):
    """Qu'y a-t-il au point p, là où le tracé s'arrête alors que la galerie (échantillons idx de la vérité) continue ?"""
    p = np.array(p, float); P1 = p[None]
    ats = [T.edge_at(i) for i in set(T.eid[idx].tolist())]
    if sum(1 for a in ats if a.get('niche')) >= 0.6 * len(ats):
        return 'niche non tracée'
    for o in T.rounds:
        if math.dist(p, o['xy']) <= o['r'] + 7:
            return 'rond-point'
    if near_any(P1, T.boxes, 'xy', 10.0).any():
        return 'carré barré (passage entre étages) posé sur la galerie'
    if any(o['box'][0] - 2 <= p[0] <= o['box'][2] + 2 and o['box'][1] - 2 <= p[1] <= o['box'][3] + 2 for o in T.labels):
        return 'étiquette posée sur la galerie'
    if T.leaders and min(float(poly_dist(P1, o['pts'])[0]) for o in T.leaders) <= 5:
        return 'trait de rappel qui croise la galerie'
    if near_any(P1, T.plaques, 'xy', 7.0).any():
        return 'plaque indicative'
    if near_any(P1, T.puits, 'xy', 15.0).any():
        return 'puits'
    if near_any(P1, T.cross, 'xy', 8.0).any():
        return 'croisement avec l\'étage inférieur'
    if near_any(P1, T.closures, 'xy', 8.0).any():
        return 'abords d\'un passage fermé'
    nn = T.upper.nearest_node(*p)
    if nn and nn[0] <= 5 and T.upper.degree(nn[1]) >= 3:
        return 'branche non vue à un carrefour'
    if T.hatch and any(in_poly(P1, o['poly'])[0] for o in T.hatch):
        return 'dans le quadrillage'
    if any(a.get('w', 3) >= 5 for a in ats):
        return 'galerie large'
    return 'galerie simple, rien de particulier'


def evaluate(T, tg, out_dir=None, name='tracé'):
    rep = {'tolerance_px': TOL}
    Pt = A.sample_graph(tg, every=1.0)
    dT = A.dist_to_graph(Pt, T.upper) if len(Pt) else np.zeros(0)
    dR = A.dist_to_graph(T.P, tg)
    ok = dT <= TOL
    rep['truth_px'], rep['trace_px'] = int(len(T.P)), int(len(Pt))
    rep['coverage'] = round(float((dR <= TOL).mean()), 4)
    rep['precision'] = round(float(ok.mean()), 4) if len(Pt) else 0.0
    rep['offset_px'] = {'median': round(float(np.median(dT[ok])), 2), 'p90': round(float(np.percentile(dT[ok], 90)), 2)} if ok.any() else None

    # ---- tracé en trop, par cause
    false = []
    F = Pt[~ok]
    for grp in clusters(F, 3.0):
        if len(grp) < 4:
            continue
        Q = F[grp]
        false.append({'cause': cause_false(T, Q, dT[~ok][grp]), 'px': int(len(grp)),
                      'xy': [round(float(Q[:, 0].mean()), 1), round(float(Q[:, 1].mean()), 1)]})
    rep['false'] = sorted(false, key=lambda r: -r['px'])

    # ---- arrêts : paquets de vérité non couverte, et ce qu'il y a là où le tracé les quitte
    stops = []
    miss = np.nonzero(dR > TOL)[0]
    cov = T.P[dR <= TOL]
    for grp in clusters(T.P[miss], 2.5):
        idx = miss[grp]
        if len(idx) < 4:
            continue
        Q = T.P[idx]
        if len(cov):                                       # frontière : les points du paquet qui touchent du réseau couvert
            d = np.hypot(Q[:, None, 0] - cov[None, :, 0], Q[:, None, 1] - cov[None, :, 1]).min(1) if len(Q) * len(cov) < 4e7 else \
                np.array([np.hypot(cov[:, 0] - q[0], cov[:, 1] - q[1]).min() for q in Q])
            front = Q[d <= 2.5]
        else:
            front = Q[:0]
        if not len(front):
            cause, at = 'jamais atteinte (aucun tracé n\'y mène)', Q.mean(0)
        else:
            causes = [(cause_stop(T, p, idx), p) for p in front[:: max(1, len(front) // 6)]]
            pri = [c for c in causes if not c[0].startswith('galerie simple')]
            cause, at = (pri or causes)[0]
        stops.append({'cause': cause, 'px': int(len(idx)), 'xy': [round(float(at[0]), 1), round(float(at[1]), 1)]})
    rep['stops'] = sorted(stops, key=lambda r: -r['px'])

    # ---- carrefours, culs-de-sac, passages fermés
    ti = [n for n in tg.nodes if tg.degree(n) >= 3]
    kinds = {'ordinaire': [], 'niche': [], 'rond-point': []}
    for n in T.upper.nodes:
        if T.upper.degree(n) < 3:
            continue
        ats = [T.at.get((min(n, m), max(n, m)), {}) for m in T.upper.adj[n]]
        k = 'rond-point' if any(a.get('ring') for a in ats) else ('niche' if any(a.get('niche') for a in ats) else 'ordinaire')
        kinds[k].append(min((math.dist(T.upper.xy(n), tg.xy(m)) for m in ti), default=math.inf) <= 6)
    rep['intersections'] = {k: {'vrais': len(v), 'retrouvés': int(sum(v))} for k, v in kinds.items()}
    allT = [T.upper.xy(n) for n in T.upper.nodes if T.upper.degree(n) >= 3]
    rep['intersections']['inventés'] = int(sum(1 for m in ti if min((math.dist(tg.xy(m), q) for q in allT), default=math.inf) > 6))
    te = [n for n in tg.nodes if tg.degree(n) == 1]
    ends = {'cul-de-sac': [], 'niche': []}
    for n in T.upper.nodes:
        if T.upper.degree(n) == 1 and n not in T.upper.open:
            m = next(iter(T.upper.adj[n]))
            k = 'niche' if T.at.get((min(n, m), max(n, m)), {}).get('niche') else 'cul-de-sac'
            ends[k].append(min((math.dist(T.upper.xy(n), tg.xy(e)) for e in te), default=math.inf) <= 5)
    rep['dead_ends'] = {k: {'vrais': len(v), 'où le tracé s\'arrête aussi': int(sum(v))} for k, v in ends.items()}
    crossed = 0
    for o in T.closures:
        n = (-o['dir'][1], o['dir'][0])
        a = (o['xy'][0] - n[0] * 6, o['xy'][1] - n[1] * 6); b = (o['xy'][0] + n[0] * 6, o['xy'][1] + n[1] * 6)
        crossed += any(A.segs_cross(a, b, tg.xy(u), tg.xy(v)) for u, v in tg.edges)
    rep['closures'] = {'vrais': len(T.closures), 'franchis': int(crossed)}

    def table(rows):
        t = {}
        for r in rows:
            c = t.setdefault(r['cause'], [0, 0]); c[0] += 1; c[1] += r['px']
        return sorted(t.items(), key=lambda kv: -kv[1][1])
    rep['false_by_cause'] = {k: {'n': v[0], 'px': v[1]} for k, v in table(rep['false'])}
    rep['stops_by_cause'] = {k: {'n': v[0], 'px': v[1]} for k, v in table(rep['stops'])}

    print(f'{name} : {rep["trace_px"]} px tracés pour {rep["truth_px"]} px de galeries vraies (tolérance {TOL:g} px)')
    print(f'  couverture {rep["coverage"]:.1%} · précision {rep["precision"]:.1%}'
          + (f' · écart à l\'axe : médiane {rep["offset_px"]["median"]} px, p90 {rep["offset_px"]["p90"]} px' if rep['offset_px'] else ''))
    print(f'  tracé en trop : {sum(r["px"] for r in rep["false"])} px en {len(rep["false"])} paquets')
    for k, v in rep['false_by_cause'].items():
        print(f'     {v["px"]:6d} px  {v["n"]:3d}×  {k}')
    print(f'  réseau non tracé : {sum(r["px"] for r in rep["stops"])} px derrière {len(rep["stops"])} arrêts')
    for k, v in rep['stops_by_cause'].items():
        print(f'     {v["px"]:6d} px  {v["n"]:3d}×  {k}')
    it = rep['intersections']
    print('  carrefours retrouvés : ' + ' · '.join(f'{k} {it[k]["retrouvés"]}/{it[k]["vrais"]}' for k in kinds) + f' · inventés {it["inventés"]}')
    de = rep['dead_ends']
    print('  bouts : ' + ' · '.join(f'{k} {de[k][list(de[k])[1]]}/{de[k]["vrais"]}' for k in ends)
          + f' · passages fermés franchis {rep["closures"]["franchis"]}/{rep["closures"]["vrais"]}')
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        json.dump(rep, open(os.path.join(out_dir, 'synth_eval.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
        im = T.image(); z = 2
        im = im.resize((im.width * z, im.height * z), Image.BICUBIC)
        dr = ImageDraw.Draw(im); f = A.font(13)
        for a, b in T.upper.edges:
            dr.line([tuple(v * z for v in T.upper.xy(a)), tuple(v * z for v in T.upper.xy(b))], fill=(40, 110, 255), width=1)
        for a, b in tg.edges:
            dr.line([tuple(v * z for v in tg.xy(a)), tuple(v * z for v in tg.xy(b))], fill=(255, 40, 40), width=2)
        for i, r in enumerate(rep['false'][:60]):
            x, y = r['xy'][0] * z, r['xy'][1] * z
            dr.ellipse([x - 12, y - 12, x + 12, y + 12], outline=(255, 150, 0), width=3)
            dr.text((x + 14, y - 8), f'T{i + 1} {r["cause"]}', fill=(190, 90, 0), font=f, stroke_width=2, stroke_fill=(255, 255, 255))
        for i, r in enumerate(rep['stops'][:80]):
            x, y = r['xy'][0] * z, r['xy'][1] * z
            dr.rectangle([x - 10, y - 10, x + 10, y + 10], outline=(150, 0, 200), width=3)
            dr.text((x + 13, y + 4), f'A{i + 1} {r["cause"]} ({r["px"]} px)', fill=(120, 0, 170), font=f, stroke_width=2, stroke_fill=(255, 255, 255))
        im.save(os.path.join(out_dir, 'synth_eval.jpg'), quality=88)
        print(f'  → {os.path.join(out_dir, "synth_eval.json")}, synth_eval.jpg (bleu = vérité, rouge = tracé, rond orange = en trop, carré violet = arrêt)')
    return rep


def simulate_agent(T, sigma, seed=0, spacing=28.0):
    """Un agent idéal par la lecture, imprécis par la main : il connaît chaque galerie vraie mais la désigne par des points
    bruités (écart-type sigma px, bornés à 3 sigma), comme l'agent réel lisant une tuile. Mesure le moteur d'accrochage
    et les raccords de agent.py, sans aucune erreur de lecture."""
    rng = random.Random(seed)
    img = T.image()
    g0 = T.upper
    doc = {'format': A.FORMAT, 'name': 'agent-simulé', 'map': T.doc['map'], 'events': []}
    seen = set()
    chains = []
    for s in g0.nodes:
        if g0.degree(s) == 2:
            continue
        for m in g0.adj[s]:
            if (s, m) in seen:
                continue
            chain = [s, m]; seen.add((s, m))
            while g0.degree(chain[-1]) == 2:
                nxt = next(w for w in g0.adj[chain[-1]] if w != chain[-2])
                seen.add((chain[-1], nxt)); chain.append(nxt)
            seen.add((chain[-1], chain[-2]))
            chains.append(chain)
    chains.sort(key=lambda c: -sum(g0.length(a, b) for a, b in zip(c, c[1:])))
    noisy = lambda p: (p[0] + max(-3 * sigma, min(3 * sigma, rng.gauss(0, sigma))), p[1] + max(-3 * sigma, min(3 * sigma, rng.gauss(0, sigma))))
    for chain in chains:
        way, acc = [g0.xy(chain[0])], 0.0
        for a, b in zip(chain, chain[1:]):
            acc += g0.length(a, b)
            if acc >= spacing or b == chain[-1]:
                way.append(g0.xy(b)); acc = 0.0
        g = A.replay(doc)[0]
        try:
            ev, P = A.path_event(img, g, [noisy(p) for p in way],
                                 end0=g0.degree(chain[0]) == 1 and chain[0] not in g0.open,
                                 end1=g0.degree(chain[-1]) == 1 and chain[-1] not in g0.open)
        except Exception as e:
            print(f'   chemin impossible {way[0]} → {way[-1]} : {type(e).__name__} {e}'); continue
        if ev['runs']:
            doc['events'].append(ev); A.heal(doc, img, P)
    return A.replay(doc)[0], doc


def make_cards(T, batch, n=8, seed=0):
    """Un lot de cartes pour la page de validation : des fenêtres de la fausse carte, la vérité dessinée par-dessus.
    L'humain dit si ça ressemble à une vraie carte et marque ce qui cloche."""
    rng = random.Random(seed)
    img = T.image()
    d = os.path.join(A.REVIEW_DIR, batch)
    os.makedirs(d, exist_ok=True)
    cards, w, h = [], 220, 160
    for i in range(1, n + 1):
        cx, cy = rng.uniform(w / 2 + 20, img.width - w / 2 - 20), rng.uniform(h / 2 + 20, img.height - h / 2 - 20)
        bbox = [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]
        ctx = [int(max(0, bbox[0] - A.CTX_MARGIN)), int(max(0, bbox[1] - A.CTX_MARGIN)), int(min(img.width, bbox[2] + A.CTX_MARGIN)), int(min(img.height, bbox[3] + A.CTX_MARGIN))]
        img.crop(tuple(ctx)).save(os.path.join(d, f'{i:03d}.png'))
        cards.append({'id': i, 'kind': 'fausse carte', 'bbox': [round(v, 1) for v in bbox], 'ctx': ctx, 'img': f'{i:03d}.png',
                      'q': 'Ceci est une FAUSSE carte, dessinée par programme. Ressemble-t-elle à la vraie ? Le tracé magenta est la vérité du '
                           'programme (Espace pour le masquer). Marque ce qui cloche : un signe mal dessiné, un tracé qui ne correspond pas au dessin, '
                           'quelque chose qui n\'existe jamais sur la vraie carte.',
                      'why': f'{T.doc["map"]["name"]} · fenêtre au hasard', 'verdict': None, 'note': '', 'marks': []})
    out = os.path.join(A.REVIEW_DIR, f'{batch}.review.json')
    json.dump({'format': A.REVIEW_FORMAT, 'batch': batch, 'session': f'synth:{T.doc["map"]["id"]}', 'map': T.doc['map']['id'],
               'legend': 'magenta = la vérité du programme (ce qu\'il a voulu dessiner) · cercle orange = carrefour · carré rouge = cul-de-sac · '
                         'cercle bleu clair = galerie qui sort de la carte',
               'graph': A.graph_snapshot(T.upper, [c['ctx'] for c in cards]), 'ref': None, 'cards': cards},
              open(out, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print(f'lot « {batch} » : {n} cartes → {out}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('truth', help='<carte>.truth.json de tools/synth.py')
    ap.add_argument('trace', nargs='?', help='tracé à juger : trace_graph.json, session d\'agent, fichier de zones ou projet')
    ap.add_argument('--agent-sim', type=float, metavar='SIGMA', help='juger un agent simulé qui donne les galeries vraies à SIGMA px près')
    ap.add_argument('--seed', type=int, default=0); ap.add_argument('-o', '--out')
    ap.add_argument('--cards', metavar='LOT', help='créer un lot de cartes pour faire juger la fausse carte par un humain')
    args = ap.parse_args()
    T = Truth(args.truth)
    if args.cards:
        return make_cards(T, args.cards, seed=args.seed)
    if args.agent_sim is not None:
        tg, doc = simulate_agent(T, args.agent_sim, args.seed)
        if args.out:
            os.makedirs(args.out, exist_ok=True)
            json.dump(doc, open(os.path.join(args.out, 'agent-simule.agent.json'), 'w', encoding='utf-8'), ensure_ascii=False)
        evaluate(T, tg, args.out, f'agent simulé (points à ±{args.agent_sim:g} px)')
    elif args.trace:
        evaluate(T, A.load_ref(args.trace), args.out, os.path.basename(args.trace))
    else:
        ap.error('donner un tracé, ou --agent-sim')


if __name__ == '__main__':
    main()
