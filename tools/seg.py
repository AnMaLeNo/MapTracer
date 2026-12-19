#!/usr/bin/env python3
"""Pipeline « axe » : un réseau colorie d'un coup l'axe de toutes les galeries d'une image, puis on en tire le graphe.

Le suiveur (oracle.py, train.py, trace.py) avance pas à pas : un seul doute l'arrête et tout ce qui est derrière est
perdu. Ici, pas de parcours : un réseau entièrement convolutif (U-Net sur ResNet-18) apprend à marquer, pour chaque
pixel, s'il est sur l'axe d'une voie à suivre. Le résultat est squelettisé puis converti en graphe (nœuds, arêtes,
carrefours, bouts), au format maptracer-zones/1.

Cette pipeline demande une vérité pixel par pixel sur des images entières : impossible à annoter à la main, gratuite
avec les fausses cartes de tools/synth.py (leur .truth.json dit où passe chaque voie). Elle s'entraîne donc sur des
fausses cartes seulement, et se juge sur la vraie.

    python3 tools/synth.py out/seg/maps --profile nexus --seed 1 --count 100
    python3 tools/seg.py train out/seg/maps -o out/seg/run1 --steps 8000
    python3 tools/seg.py predict out/seg/run1/model.pt maps/nexus_alkhemia_2011.jpg --bbox 3000,2500,4100,2900 -o out/seg/ho2
    python3 tools/seg.py eval out/seg/run1/model.pt --synth out/lab/data/eval-nexus/maps       # vraie carte + fausses cartes

`eval` mesure, à 3 px près : le rappel (part de l'axe vrai retrouvée) et la précision (part du squelette prédit qui est
sur un axe vrai). Sur la vraie carte l'annotation humaine est incomplète : le rappel y est fiable, la « précision » n'y
est qu'un plancher (ce que le modèle voit en plus peut être vrai).
"""
import argparse, glob, json, math, os, random, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from PIL import Image, ImageDraw

Image.MAX_IMAGE_PIXELS = None
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REAL_MAP = os.path.join(ROOT, 'maps', 'nexus_alkhemia_2011.jpg')
REAL = [(os.path.join(ROOT, 'data', 'projects', 'nexus_alkhemia_2011.maptracer.json'), (4200, 3200, 5800, 3600)),
        (os.path.join(ROOT, 'data', 'projects', 'nexus_alkhemia_2011-0202.maptracer.json'), (3000, 2500, 4100, 2900))]
TOL = 3.0


def build_net():
    import torch, torch.nn as nn, torchvision

    class Up(nn.Module):
        def __init__(self, cin, cskip, cout):
            super().__init__()
            self.conv = nn.Sequential(nn.Conv2d(cin + cskip, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                                      nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))

        def forward(self, x, skip):
            x = nn.functional.interpolate(x, size=skip.shape[-2:], mode='bilinear', align_corners=False)
            return self.conv(torch.cat([x, skip], 1))

    class UNet(nn.Module):
        """Les galeries font 2 à 3 px de large : le premier étage du ResNet (pas de 2, puis max-pool) les écraserait.
        On garde donc une branche à pleine résolution, et le ResNet travaille sans son max-pool."""

        def __init__(self):
            super().__init__()
            r = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.DEFAULT)
            self.full = nn.Sequential(nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
                                      nn.Conv2d(32, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True))
            self.stem = nn.Sequential(r.conv1, r.bn1, r.relu)          # 1/2
            self.l1, self.l2, self.l3, self.l4 = r.layer1, r.layer2, r.layer3, r.layer4      # 1/2, 1/4, 1/8, 1/16
            self.u3, self.u2, self.u1, self.u0 = Up(512, 256, 256), Up(256, 128, 128), Up(128, 64, 64), Up(64, 32, 32)
            self.head = nn.Conv2d(32, 1, 1)

        def forward(self, x):
            f = self.full(x); s1 = self.l1(self.stem(x)); s2 = self.l2(s1); s3 = self.l3(s2); s4 = self.l4(s3)
            y = self.u3(s4, s3); y = self.u2(y, s2); y = self.u1(y, s1); y = self.u0(y, f)
            return self.head(y)
    return UNet()


def norm(x):
    """uint8 B×3×H×W → flottant normalisé (moyenne et écart-type d'ImageNet)."""
    import torch
    m = torch.tensor([0.485, 0.456, 0.406], device=x.device).view(1, 3, 1, 1) * 255
    s = torch.tensor([0.229, 0.224, 0.225], device=x.device).view(1, 3, 1, 1) * 255
    return (x.float() - m) / s


def axis_mask(size, segs, width=3):
    """Le masque de l'axe : les voies à suivre, en trait de `width` px."""
    m = Image.new('L', size, 0); d = ImageDraw.Draw(m)
    for a, b in segs:
        d.line([a, b], fill=255, width=width)
    return np.asarray(m)


def truth_segs(path):
    t = json.load(open(path, encoding='utf-8'))
    ly = t['layers'][t['target']]
    xy = {n['id']: (n['x'], n['y']) for n in ly['nodes']}
    return os.path.join(os.path.dirname(path), t['image']), [(xy[a], xy[b]) for a, b in ly['edges']]


# ---- entraînement ------------------------------------------------------------------------------------------------------
def cmd_train(a):
    import torch, torch.nn.functional as F
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    files = sorted(f for d in a.maps for f in glob.glob(os.path.join(d, '*.truth.json')))
    if a.limit:
        files = files[:a.limit]
    imgs, masks = [], []
    t0 = time.time()
    for f in files:
        ip, segs = truth_segs(f)
        im = Image.open(ip).convert('RGB')
        imgs.append(torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1))
        masks.append(torch.from_numpy(axis_mask(im.size, segs, a.width).copy()))
    print(f'{len(files)} cartes chargées en {time.time() - t0:.0f} s ; part de pixels « axe » : {float(sum((m > 0).float().mean() for m in masks) / len(masks)):.3%} ; appareil {dev}', flush=True)
    net = build_net().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps, pct_start=0.1)
    scaler = torch.amp.GradScaler('cuda', enabled=dev.type == 'cuda')
    os.makedirs(a.out, exist_ok=True)
    C = a.crop; hist = []; t0 = time.time(); run = 0.0
    deadline = float(open(a.deadline).read()) if a.deadline and os.path.isfile(a.deadline) else None
    for step in range(1, a.steps + 1):
        xb = torch.empty((a.bs, 3, C, C), dtype=torch.uint8); yb = torch.empty((a.bs, 1, C, C), dtype=torch.float32)
        for i in range(a.bs):
            k = int(rng.integers(len(imgs))); H, W = masks[k].shape
            y0, x0 = int(rng.integers(0, H - C + 1)), int(rng.integers(0, W - C + 1))
            x = imgs[k][:, y0:y0 + C, x0:x0 + C]; y = masks[k][y0:y0 + C, x0:x0 + C]
            r = int(rng.integers(4))                     # quart de tour et miroir : toutes les orientations
            x, y = torch.rot90(x, r, (1, 2)), torch.rot90(y, r, (0, 1))
            if rng.random() < 0.5:
                x, y = x.flip(2), y.flip(1)
            xb[i] = x; yb[i, 0] = (y > 0).float()
        xb, yb = xb.to(dev), yb.to(dev)
        x = norm(xb)
        gain = 1 + 0.3 * (torch.rand(a.bs, 1, 1, 1, device=dev) - 0.5); bias = 0.3 * (torch.rand(a.bs, 1, 1, 1, device=dev) - 0.5)
        x = x * gain + bias                              # gigue de luminosité et de contraste
        if a.blur_aug:                                   # une part des exemples légèrement floutés : la netteté ne doit pas compter
            k = torch.rand(a.bs, 1, 1, 1, device=dev) < 0.3
            x = torch.where(k, F.avg_pool2d(F.pad(x, (1, 1, 1, 1), mode='replicate'), 3, 1) * 0.5 + x * 0.5, x)
        with torch.autocast('cuda', enabled=dev.type == 'cuda'):
            out = net(x)
            bce = F.binary_cross_entropy_with_logits(out, yb, pos_weight=torch.tensor(a.pos_weight, device=dev))
            p = torch.sigmoid(out.float()); inter = (p * yb).sum((1, 2, 3))
            dice = 1 - (2 * inter + 1) / (p.sum((1, 2, 3)) + yb.sum((1, 2, 3)) + 1)
            loss = bce + dice.mean()
        opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
        run = 0.98 * run + 0.02 * loss.item() if step > 1 else loss.item()
        if step % a.log == 0 or step == a.steps:
            hist.append({'step': step, 'loss': round(run, 4), 's': round(time.time() - t0)})
            print(f'pas {step:6d}  perte {run:.4f}  {time.time() - t0:.0f} s', flush=True)
            torch.save({'model': net.state_dict(), 'meta': {'width': a.width, 'crop': C, 'step': step, 'maps': len(files), 'args': vars(a)}}, os.path.join(a.out, 'model.pt'))
            json.dump(hist, open(os.path.join(a.out, 'history.json'), 'w'))
        if deadline and time.time() > deadline - 120:
            print('heure limite de la carte graphique : arrêt'); break
    print(f'→ {a.out}/model.pt')


# ---- prédiction et graphe ----------------------------------------------------------------------------------------------
def load(path, dev=None):
    import torch
    dev = dev or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ck = torch.load(path, map_location='cpu', weights_only=False)
    net = build_net(); net.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ck['model'].items()}); net.to(dev).eval()
    return net, ck['meta'], dev


def heat(net, dev, img, tile=512, pad=48):
    """Probabilité « axe » pour chaque pixel d'une image (tableau numpy RGB), par tuiles chevauchantes."""
    import torch
    H, W = img.shape[:2]; out = np.zeros((H, W), np.float32)
    t = torch.from_numpy(img.copy()).permute(2, 0, 1)
    with torch.no_grad():
        for y in range(0, H, tile):
            for x in range(0, W, tile):
                y0, x0, y1, x1 = max(0, y - pad), max(0, x - pad), min(H, y + tile + pad), min(W, x + tile + pad)
                xb = t[None, :, y0:y1, x0:x1].to(dev)
                ph, pw = (-xb.shape[2]) % 16, (-xb.shape[3]) % 16
                xb = torch.nn.functional.pad(norm(xb), (0, pw, 0, ph), mode='replicate')
                with torch.autocast('cuda', enabled=dev.type == 'cuda'):
                    p = torch.sigmoid(net(xb).float())[0, 0, :y1 - y0, :x1 - x0].cpu().numpy()
                out[y:min(H, y + tile), x:min(W, x + tile)] = p[y - y0:y - y0 + min(H, y + tile) - y, x - x0:x - x0 + min(W, x + tile) - x]
    return out


def skeleton(p, thr=0.5, min_px=6):
    """Probabilité → squelette d'un pixel de large, sans les miettes de moins de `min_px` pixels."""
    from skimage.morphology import skeletonize, remove_small_objects
    m = remove_small_objects(p >= thr, min_px)
    return skeletonize(m)


def to_graph(sk, off=(0, 0), prune=3.0, simplify=0.6, min_len=14.0):
    """Squelette → graphe : chaque pixel de degré ≠ 2 (bout, carrefour) est un nœud, les chaînes entre eux des arêtes
    simplifiées (Douglas-Peucker). Les barbes de moins de `prune` px sont retirées, ainsi que les morceaux isolés de
    moins de `min_len` px au total (des miettes : un bout de lettre, un signe)."""
    ys, xs = np.nonzero(sk)
    idx = {(int(x), int(y)): i for i, (x, y) in enumerate(zip(xs, ys))}
    nb = [[] for _ in idx]
    for (x, y), i in idx.items():
        for dx, dy in ((1, 0), (0, 1)):
            j = idx.get((x + dx, y + dy))
            if j is not None:
                nb[i].append(j); nb[j].append(i)
        for dx, dy in ((1, 1), (1, -1)):                 # une diagonale doublée par un détour à angle droit n'est pas un lien de plus
            j = idx.get((x + dx, y + dy))
            if j is not None and (x + dx, y) not in idx and (x, y + dy) not in idx:
                nb[i].append(j); nb[j].append(i)
    P = [None] * len(idx)
    for (x, y), i in idx.items():
        P[i] = (x + off[0] + 0.5, y + off[1] + 0.5)      # le centre du pixel
    special = {i for i in range(len(P)) if len(nb[i]) != 2}
    seen, chains = set(), []
    for s in special:
        for m in nb[s]:
            if (s, m) in seen:
                continue
            c = [s, m]; seen.add((s, m))
            while c[-1] not in special:
                nxt = [w for w in nb[c[-1]] if w != c[-2]]
                if not nxt:
                    break
                c.append(nxt[0])
            seen.add((c[-1], c[-2]))
            chains.append(c)
    deg = {i: len(nb[i]) for i in special}
    length = lambda c: sum(math.dist(P[u], P[v]) for u, v in zip(c, c[1:]))
    keep = [c for c in chains if not (length(c) < prune and (deg.get(c[0], 2) == 1) != (deg.get(c[-1], 2) == 1))]
    if min_len > 0:                                      # morceaux isolés : composantes du graphe des chaînes
        root = {}

        def find(u):
            while root.setdefault(u, u) != u:
                root[u] = root[root[u]]; u = root[u]
            return u
        for c in keep:
            root[find(c[0])] = find(c[-1])
        tot = {}
        for c in keep:
            tot[find(c[0])] = tot.get(find(c[0]), 0.0) + length(c)
        keep = [c for c in keep if tot[find(c[0])] >= min_len]

    def dp(pts, eps):
        if len(pts) < 3:
            return pts
        a, b = pts[0], pts[-1]; L = math.dist(a, b) or 1e-9
        d = [abs((b[0] - a[0]) * (a[1] - p[1]) - (a[0] - p[0]) * (b[1] - a[1])) / L for p in pts[1:-1]]
        k = int(np.argmax(d)) + 1
        return dp(pts[:k + 1], eps)[:-1] + dp(pts[k:], eps) if d[k - 1] > eps else [a, b]
    nodes, edges, nid = [], [], {}

    def node(p):
        if p not in nid:
            nid[p] = len(nodes) + 1; nodes.append({'id': nid[p], 'x': float(p[0]), 'y': float(p[1]), 'kind': 'normal'})
        return nid[p]
    sys.setrecursionlimit(100000)
    def smooth(pts, k=2):                                # moyenne glissante : un squelette avance en escalier, pas une galerie
        if len(pts) < 5:
            return pts
        out = [pts[0]]
        for i in range(1, len(pts) - 1):
            w = pts[max(0, i - k):i + k + 1] if k <= i < len(pts) - k else pts[max(0, i - min(i, len(pts) - 1 - i)):i + min(i, len(pts) - 1 - i) + 1]
            out.append((sum(q[0] for q in w) / len(w), sum(q[1] for q in w) / len(w)))
        return out + [pts[-1]]
    for c in keep:
        pts = dp(smooth([P[i] for i in c]), simplify)
        ids = [node(p) for p in pts]
        edges += [[u, v] for u, v in zip(ids, ids[1:]) if u != v]
    d = {}
    for u, v in edges:
        d[u] = d.get(u, 0) + 1; d[v] = d.get(v, 0) + 1
    for n in nodes:
        n['kind'] = 'intersection' if d.get(n['id'], 0) >= 3 else ('end' if d.get(n['id'], 0) == 1 else 'normal')
    return {'nodes': nodes, 'edges': edges}


def niche_junctions(g, max_len=10.0):
    """Les carrefours qui ne sont qu'un départ de niche : une de leurs branches finit en cul-de-sac à moins de `max_len` px."""
    xy = {n['id']: (n['x'], n['y']) for n in g['nodes']}; kind = {n['id']: n['kind'] for n in g['nodes']}
    adj = {}
    for u, v in g['edges']:
        adj.setdefault(u, []).append(v); adj.setdefault(v, []).append(u)
    out = set()
    for j in [n for n, k in kind.items() if k == 'intersection']:
        for m in adj.get(j, ()):
            prev, cur, L = j, m, math.dist(xy[j], xy[m])
            while kind[cur] == 'normal' and L <= max_len:
                nxt = [w for w in adj[cur] if w != prev]
                if not nxt:
                    break
                prev, cur = cur, nxt[0]; L += math.dist(xy[prev], xy[cur])
            if kind[cur] == 'end' and L <= max_len:
                out.add(j); break
    return out


def zones_doc(g, name, size, bbox, model):
    return {'format': 'maptracer-zones/1', 'rev': 1, 'name': name, 'map': {'id': name, 'name': name, 'width': size[0], 'height': size[1]}, 'seeds': [],
            'provenance': {'mode': 'seg', 'model': model, 'generator': 'tools/seg.py'}, 'zones': [{'id': 1, 'bbox': list(bbox), 'nodes': g['nodes'], 'edges': g['edges']}]}


def cmd_predict(a):
    net, meta, dev = load(a.model)
    im = Image.open(a.image).convert('RGB')
    box = [int(v) for v in a.bbox.split(',')] if a.bbox else [0, 0, im.width, im.height]
    arr = np.asarray(im.crop(box))
    t0 = time.time(); p = heat(net, dev, arr); sk = skeleton(p, a.thr)
    g = to_graph(sk, (box[0], box[1]))
    os.makedirs(a.out, exist_ok=True)
    Image.fromarray((p * 255).astype(np.uint8)).save(os.path.join(a.out, 'heat.png'))
    json.dump(zones_doc(g, os.path.basename(a.image), im.size, box, a.model), open(os.path.join(a.out, 'graph.mapzones.json'), 'w'))
    z = a.zoom; view = Image.fromarray(arr).resize((arr.shape[1] * z, arr.shape[0] * z), Image.LANCZOS); d = ImageDraw.Draw(view)
    xy = {n['id']: ((n['x'] - box[0]) * z, (n['y'] - box[1]) * z) for n in g['nodes']}
    for u, v in g['edges']:
        d.line([xy[u], xy[v]], fill=(255, 0, 200), width=2)
    for n in g['nodes']:
        if n['kind'] != 'normal':
            x, y = xy[n['id']]; c = (255, 140, 0) if n['kind'] == 'intersection' else (220, 0, 0)
            d.ellipse([x - 4, y - 4, x + 4, y + 4], outline=c, width=2)
    view.save(os.path.join(a.out, 'view.jpg'), quality=90)
    print(f'{arr.shape[1]}×{arr.shape[0]} px en {time.time() - t0:.1f} s : {len(g["nodes"])} nœuds, {len(g["edges"])} arêtes, '
          f'{sum(n["kind"] == "intersection" for n in g["nodes"])} carrefours, {sum(n["kind"] == "end" for n in g["nodes"])} bouts → {a.out}/ (heat.png, graph.mapzones.json, view.jpg)')


def cmd_export(a):
    """Copie un modèle en demi-précision (deux fois moins lourd, mêmes prédictions à l'arrondi près), pour le versionner."""
    import torch
    ck = torch.load(a.model, map_location='cpu', weights_only=False)
    ck['model'] = {k: v.half() if v.is_floating_point() else v for k, v in ck['model'].items()}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    torch.save(ck, a.out)
    print(f'{a.out} : {os.path.getsize(a.out) / 2 ** 20:.0f} Mo')


def cmd_cards(a):
    """Un lot de cartes pour la page de validation (app/review.html) : des fenêtres de la vraie carte avec le tracé
    proposé. Les marques que l'humain y pose (galerie manquante, tracé hors galerie, cul-de-sac…) sont des faits sur la
    carte : elles servent ensuite à juger n'importe quel modèle."""
    import agent as A, synth_eval as E
    net, meta, dev = load(a.model)
    im = Image.open(a.image).convert('RGB'); rng = random.Random(a.seed)
    region = [int(v) for v in a.bbox.split(',')] if a.bbox else [0, 0, im.width, im.height]
    w, h = 220, 160; cards = []; graphs = []
    d = os.path.join(A.REVIEW_DIR, a.lot); os.makedirs(d, exist_ok=True)
    tries = 0
    while len(cards) < a.n and tries < 400:
        tries += 1
        cx, cy = rng.uniform(region[0] + w, region[2] - w), rng.uniform(region[1] + h, region[3] - h)
        bbox = [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]
        ctx = [int(max(0, bbox[0] - A.CTX_MARGIN)), int(max(0, bbox[1] - A.CTX_MARGIN)), int(min(im.width, bbox[2] + A.CTX_MARGIN)), int(min(im.height, bbox[3] + A.CTX_MARGIN))]
        if any(abs(cx - (c['bbox'][0] + w / 2)) < w and abs(cy - (c['bbox'][1] + h / 2)) < h for c in cards):
            continue
        arr = np.asarray(im.crop(ctx))
        sk = skeleton(heat(net, dev, arr), a.thr)
        inner = sk[int(bbox[1] - ctx[1]):int(bbox[3] - ctx[1]), int(bbox[0] - ctx[0]):int(bbox[2] - ctx[0])]
        if inner.sum() < a.min_px:                       # une fenêtre presque vide n'apprend rien
            continue
        g = to_graph(sk, (ctx[0], ctx[1]))
        for n in g['nodes']:                             # identifiants distincts d'une fenêtre à l'autre
            n['id'] += 1000000 * len(graphs)
        g['edges'] = [[u + 1000000 * len(graphs), v + 1000000 * len(graphs)] for u, v in g['edges']]
        graphs.append(g)
        i = len(cards) + 1
        im.crop(tuple(ctx)).save(os.path.join(d, f'{i:03d}.png'))
        cards.append({'id': i, 'kind': 'pipeline axe', 'bbox': [round(v, 1) for v in bbox], 'ctx': ctx, 'img': f'{i:03d}.png',
                      'q': 'Tracé proposé par la nouvelle pipeline, entraînée sur des fausses cartes seulement (elle n\'a jamais vu cette carte). '
                           'Est-il juste dans le cadre ? Marque ce qui manque (galerie manquante), ce qui est en trop (hors galerie), les culs-de-sac et '
                           'carrefours mal vus. Espace masque le tracé.',
                      'why': f'fenêtre au hasard · modèle {os.path.basename(os.path.dirname(os.path.abspath(a.model)))}', 'verdict': None, 'note': '', 'marks': []})
    full = E.graph_of({'nodes': [n for g in graphs for n in g['nodes']], 'edges': [e for g in graphs for e in g['edges']]})
    out = os.path.join(A.REVIEW_DIR, f'{a.lot}.review.json')
    json.dump({'format': A.REVIEW_FORMAT, 'batch': a.lot, 'session': f'axe:{os.path.basename(os.path.dirname(os.path.abspath(a.model)))}', 'map': a.map_id,
               'legend': 'magenta = le tracé proposé · cercle orange = carrefour · carré rouge = bout',
               'graph': A.graph_snapshot(full, [c['ctx'] for c in cards]), 'ref': None, 'cards': cards},
              open(out, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print(f'lot « {a.lot} » : {len(cards)} cartes → {out}')


# ---- mesure ------------------------------------------------------------------------------------------------------------
def pr(sk, truth_mask):
    """Rappel et précision à TOL px : distance de chaque pixel d'axe vrai au squelette, et inversement."""
    from scipy.ndimage import distance_transform_edt as edt
    if not sk.any() or not truth_mask.any():
        return 0.0, 0.0, int(sk.sum())
    rec = float((edt(~sk)[truth_mask] <= TOL).mean()); prec = float((edt(~truth_mask)[sk] <= TOL).mean())
    return rec, prec, int(sk.sum())


def diag(arr, sk, tm, path, z=3):
    """Image de diagnostic : vert = squelette sur un axe vrai, rouge = squelette hors de tout axe vrai (en trop, ou non
    annoté), bleu = axe vrai non retrouvé."""
    from scipy.ndimage import distance_transform_edt as edt, binary_dilation
    ok = sk & (edt(~tm) <= TOL); fp = sk & ~ok; fn = tm & (edt(~sk) > TOL)
    out = (np.asarray(Image.fromarray(arr).convert('L').convert('RGB')).astype(np.float32) * 0.5 + 127)
    for m, c in ((binary_dilation(fn), (0, 90, 255)), (ok, (0, 170, 0)), (binary_dilation(fp), (235, 0, 0))):
        out[m] = c
    im = Image.fromarray(out.astype(np.uint8)); im = im.resize((im.width * z, im.height * z), Image.NEAREST)
    os.makedirs(os.path.dirname(path), exist_ok=True); im.save(path, quality=90)


def complete_zone():
    """La zone de la vraie carte annotée presque entièrement (humain + agent) : (boîte, masque de l'axe)."""
    import agent as A, mt_graph as G
    box = (3560, 2500, 4100, 2830); segs = []; junc = []
    for g in (A.replay(json.load(open(os.path.join(ROOT, 'data', 'agent', 'ho2-corrige.agent.json'), encoding='utf-8')))[0], G.load_graphs(REAL[1][0])[1][0][1]):
        segs += [((g.xy(u)[0] - box[0], g.xy(u)[1] - box[1]), (g.xy(v)[0] - box[0], g.xy(v)[1] - box[1])) for u, v in g.edges]
        for n in g.nodes:                                # carrefours annotés, dans la zone, sans doublon entre les deux annotations
            x, y = g.xy(n)
            if g.degree(n) >= 3 and box[0] + 6 <= x <= box[2] - 6 and box[1] + 6 <= y <= box[3] - 6 and all(math.dist((x, y), q) > 8 for q in junc):
                junc.append((x, y))
    return box, axis_mask((box[2] - box[0], box[3] - box[1]), segs, 1) > 0, junc


def junction_score(found, truth, tol=7.0):
    """Carrefours : combien d'annotés sont retrouvés à `tol` px, combien de trouvés ne correspondent à aucun annoté."""
    hit = sum(1 for t in truth if any(math.dist(t, f) <= tol for f in found))
    extra = sum(1 for f in found if all(math.dist(t, f) > tol for t in truth))
    return {'carrefours retrouvés': f'{hit}/{len(truth)}', 'carrefours en plus': extra}


def cmd_evalgraph(a):
    """Un graphe quelconque (tracé du suiveur, session d'agent, zones) jugé sur la zone complète, avec la même mesure."""
    import agent as A
    box, tm, junc = complete_zone()
    g = A.load_ref(a.graph)
    segs = [((g.xy(u)[0] - box[0], g.xy(u)[1] - box[1]), (g.xy(v)[0] - box[0], g.xy(v)[1] - box[1])) for u, v in g.edges]
    sk = axis_mask((box[2] - box[0], box[3] - box[1]), segs, 1) > 0
    r, p, n = pr(sk, tm)
    fj = [g.xy(m) for m in g.nodes if g.degree(m) >= 3 and box[0] <= g.xy(m)[0] <= box[2] and box[1] <= g.xy(m)[1] <= box[3]]
    fj = [q for i, q in enumerate(fj) if all(math.dist(q, o) > 5 for o in fj[:i])]
    print(f'{a.graph} sur la zone complète : rappel {r:.4f} · précision {p:.4f} · axe annoté {int(tm.sum())} px · tracé {n} px · {junction_score(fj, junc)}')
    if a.view:
        diag(np.asarray(Image.open(REAL_MAP).convert('RGB').crop(box)), sk, tm, a.view)


def cmd_eval(a):
    import mt_graph as G
    net, meta, dev = load(a.model)
    res = {}
    real = Image.open(REAL_MAP).convert('RGB')
    for i, (proj, box) in enumerate(REAL, 1):
        g = G.load_graphs(proj)[1][0][1]
        arr = np.asarray(real.crop(box))
        segs = [((g.xy(u)[0] - box[0], g.xy(u)[1] - box[1]), (g.xy(v)[0] - box[0], g.xy(v)[1] - box[1])) for u, v in g.edges]
        tm = axis_mask((arr.shape[1], arr.shape[0]), segs, 1) > 0
        sk = skeleton(heat(net, dev, arr), a.thr)
        r, p, n = pr(sk, tm)
        res[f'vraie ho{i}'] = {'rappel': round(r, 4), 'précision (plancher)': round(p, 4), 'axe annoté px': int(tm.sum()), 'squelette px': n}
    # La seule zone de la vraie carte annotée presque entièrement : l'humain, plus l'agent (session ho2-corrige, corrigée
    # par les marques de l'humain). La précision y veut dire quelque chose.
    box, tm, junc = complete_zone()
    arr = np.asarray(real.crop(box))
    sk = skeleton(heat(net, dev, arr), a.thr)
    if a.views:
        diag(arr, sk, tm, os.path.join(a.views, 'vraie-zone-complete.jpg'))
    r, p, n = pr(sk, tm)
    g = to_graph(sk, (box[0], box[1])); nj = niche_junctions(g)
    fj = [(m['x'], m['y']) for m in g['nodes'] if m['kind'] == 'intersection']
    fj = [q for i, q in enumerate(fj) if all(math.dist(q, o) > 5 for o in fj[:i])]
    js = junction_score(fj, junc)
    hard = [(m['x'], m['y']) for m in g['nodes'] if m['kind'] == 'intersection' and m['id'] not in nj]
    hard = [q for i, q in enumerate(hard) if all(math.dist(q, o) > 5 for o in hard[:i])]
    js['dont hors niches'] = junction_score(hard, junc)['carrefours en plus']
    res['vraie, zone complète'] = {'rappel': round(r, 4), 'précision': round(p, 4), 'axe annoté px': int(tm.sum()), 'squelette px': n} | js
    # Une zone de la vraie carte où il n'y a rien à suivre (un paragraphe de texte) : tout ce qui y est tracé est en trop.
    nbox = (2860, 1050, 3680, 1330)
    g = to_graph(skeleton(heat(net, dev, np.asarray(real.crop(nbox))), a.thr))
    xy = {m['id']: (m['x'], m['y']) for m in g['nodes']}
    res['vraie, zone de texte'] = {'tracé à tort px': int(sum(math.dist(xy[u], xy[v]) for u, v in g['edges'])), 'morceaux': sum(m['kind'] == 'end' for m in g['nodes']) // 2}
    for d in a.synth or []:
        R = P = N = T = 0
        for f in sorted(glob.glob(os.path.join(d, '*.truth.json')))[:a.max_maps]:
            ip, segs = truth_segs(f)
            arr = np.asarray(Image.open(ip).convert('RGB'))
            tm = axis_mask((arr.shape[1], arr.shape[0]), segs, 1) > 0
            sk = skeleton(heat(net, dev, arr), a.thr)
            if a.views and not N:
                diag(arr, sk, tm, os.path.join(a.views, f'{os.path.basename(f)[:-11]}.jpg'), 2)
            r, p, n = pr(sk, tm); R += r * tm.sum(); P += p * n; N += n; T += tm.sum()
        res[os.path.basename(os.path.dirname(d.rstrip('/'))) or d] = {'rappel': round(R / max(T, 1), 4), 'précision': round(P / max(N, 1), 4), 'axe vrai px': int(T), 'squelette px': int(N)}
    for k, v in res.items():
        print(f'{k:22s} ' + ' · '.join(f'{a_} {b}' for a_, b in v.items()))
    if a.out:
        json.dump(res, open(a.out, 'w'), ensure_ascii=False, indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest='cmd', required=True)
    p = sp.add_parser('train'); p.add_argument('maps', nargs='+', help='dossiers de fausses cartes (synth.py)'); p.add_argument('-o', '--out', default='out/seg/run')
    p.add_argument('--steps', type=int, default=8000); p.add_argument('--bs', type=int, default=24); p.add_argument('--crop', type=int, default=256)
    p.add_argument('--lr', type=float, default=1e-3); p.add_argument('--width', type=int, default=3, help='épaisseur de l\'axe à apprendre (px)')
    p.add_argument('--pos-weight', type=float, default=4.0); p.add_argument('--blur-aug', action='store_true'); p.add_argument('--limit', type=int)
    p.add_argument('--seed', type=int, default=0); p.add_argument('--log', type=int, default=500); p.add_argument('--deadline', help='fichier contenant l\'heure Unix limite')
    p.set_defaults(f=cmd_train)
    p = sp.add_parser('predict'); p.add_argument('model'); p.add_argument('image'); p.add_argument('--bbox'); p.add_argument('-o', '--out', default='out/seg/pred')
    p.add_argument('--thr', type=float, default=0.5); p.add_argument('--zoom', type=int, default=3); p.set_defaults(f=cmd_predict)
    p = sp.add_parser('eval'); p.add_argument('model'); p.add_argument('--synth', nargs='*'); p.add_argument('--thr', type=float, default=0.5)
    p.add_argument('--max-maps', type=int, default=6); p.add_argument('-o', '--out'); p.add_argument('--views', help='dossier où écrire les images de diagnostic')
    p.set_defaults(f=cmd_eval)
    p = sp.add_parser('cards'); p.add_argument('model'); p.add_argument('lot'); p.add_argument('--image', default=REAL_MAP); p.add_argument('--map-id', default='nexus_alkhemia_2011')
    p.add_argument('-n', type=int, default=10); p.add_argument('--bbox'); p.add_argument('--seed', type=int, default=0); p.add_argument('--thr', type=float, default=0.5)
    p.add_argument('--min-px', type=int, default=120); p.set_defaults(f=cmd_cards)
    p = sp.add_parser('export'); p.add_argument('model'); p.add_argument('out'); p.set_defaults(f=cmd_export)
    p = sp.add_parser('evalgraph'); p.add_argument('graph'); p.add_argument('--view'); p.set_defaults(f=cmd_evalgraph)
    a = ap.parse_args(); a.f(a)


if __name__ == '__main__':
    main()
