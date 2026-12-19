#!/usr/bin/env python3
"""Banc d'expériences : entraîner un modèle sur des fausses cartes et le juger sur la vraie.

Le juge est toujours la vraie carte : les états des deux zones de validation (holdouts) que personne n'a montrés à
l'entraînement. Une expérience = un jeu de fausses cartes (un profil de tools/synth.py, éventuellement modifié par
--set), un entraînement, une mesure. Deux jeux qui ne diffèrent que d'un réglage, deux modèles, la mesure sur la vraie
carte dit quel réglage ressemble le plus à la réalité : c'est le test A/B qui permet de régler le générateur sans
demander à un humain.

    python3 tools/synth_lab.py real                                  # une fois : états de la vraie carte (train + validation)
    python3 tools/synth_lab.py data base --profile nexus --maps 24   # un jeu de fausses cartes et ses états
    python3 tools/synth_lab.py data sans-regle --maps 24 --set "layers.étage supérieur.layout.near_miss=allow"
    python3 tools/synth_lab.py train s-base --data base              # entraîné sur les fausses cartes seules
    python3 tools/synth_lab.py train m-base --data base --real --init models/v6-ft/model.pt     # mêlé au vrai, affinage
    python3 tools/synth_lab.py eval v6-ft models/v6-ft/model.pt      # un modèle existant, mêmes mesures
    python3 tools/synth_lab.py trace s-base                          # suivi en boucle sur les deux holdouts
    python3 tools/synth_lab.py fails s-base -n 48                    # planche des états réels les plus ratés
    python3 tools/synth_lab.py table                                 # tous les résultats

Tout est rangé dans out/lab/ (non versionné) : real/, data/<jeu>/, runs/<essai>/, results.jsonl. Un fichier
out/lab/deadline (heure Unix) interdit de lancer ou de prolonger un calcul sur la carte graphique après cette heure.
"""
import argparse, concurrent.futures, glob, json, math, os, random, shutil, subprocess, sys, time

TOOLS = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(TOOLS)
sys.path.insert(0, TOOLS)
LAB = os.environ.get('MAPTRACER_LAB', os.path.join(ROOT, 'out', 'lab'))
PY = sys.executable
REAL_MAP = os.path.join(ROOT, 'maps', 'nexus_alkhemia_2011.jpg')
REAL_PROJECTS = [os.path.join(ROOT, 'data', 'projects', 'nexus_alkhemia_2011.maptracer.json'),
                 os.path.join(ROOT, 'data', 'projects', 'nexus_alkhemia_2011-0202.maptracer.json')]
HOLDOUTS = ['4200,3200,5800,3600', '3000,2500,4100,2900']
ORACLE = ['--window', '128', '--step', '2', '--lookahead', '6', '--near', '6', '--sectors', '32']


def remaining():
    """Secondes avant l'heure limite de la carte graphique (None : pas de limite)."""
    p = os.path.join(LAB, 'deadline')
    if not os.path.isfile(p):
        return None
    return float(open(p).read().strip()) - time.time()


def guard(need=60):
    r = remaining()
    if r is not None and r < need:
        sys.exit(f'heure limite de la carte graphique atteinte ({r / 60:.0f} min restantes, {need / 60:.0f} nécessaires) : rien n\'est lancé')
    return r


def run(cmd, timeout=None, quiet=True):
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=timeout)
    if p.returncode:
        sys.exit(f'échec ({p.returncode}) : {" ".join(cmd[:4])} …\n{p.stdout[-1500:]}')
    return p.stdout


def rows_abs(root, name):
    """Les lignes d'un samples*.jsonl, chemins d'images rendus absolus (pour mêler plusieurs dossiers)."""
    p = os.path.join(root, name)
    out = []
    for l in open(p, encoding='utf-8') if os.path.isfile(p) else ():
        r = json.loads(l)
        r['image'] = os.path.join(root, r['image']); r['trace'] = os.path.join(root, r['trace'])
        out.append(r)
    return out


def save_result(rec):
    p = os.path.join(LAB, 'results.jsonl')
    rows = [json.loads(l) for l in open(p, encoding='utf-8')] if os.path.isfile(p) else []
    old = next((r for r in rows if r['run'] == rec['run']), {})
    rows = [r for r in rows if r['run'] != rec['run']] + [old | rec]
    with open(p, 'w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')


# ---- données -----------------------------------------------------------------------------------------------------------
def cmd_real(a):
    d = os.path.join(LAB, 'real')
    if os.path.isfile(os.path.join(d, 'meta.json')) and not a.force:
        print(f'{d} existe déjà (--force pour refaire)'); return
    zones = sorted(glob.glob(os.path.join(ROOT, 'data', 'zones', '*.mapzones.json')))
    cmd = [PY, os.path.join(TOOLS, 'oracle.py')] + REAL_PROJECTS + zones + [REAL_MAP, '-o', d] + ORACLE + ['--aug', '2', '--zone-aug', '6']
    for h in HOLDOUTS:
        cmd += ['--holdout', h]
    print(run(cmd).strip().splitlines()[-1])


def _oracle_one(args):
    zones, img, out, spacing, aug, seed = args
    return run([PY, os.path.join(TOOLS, 'oracle.py'), zones, img, '-o', out] + ORACLE +
               ['--spacing', str(spacing), '--aug', '0', '--zone-aug', str(aug), '--seed', str(seed)]).strip().splitlines()[-1]


def _synth_chunk(args):
    return run([PY, os.path.join(TOOLS, 'synth.py')] + args)


def cmd_clean(a):
    """Supprime les images d'états d'un jeu (4 Go pour 24 cartes) ; les cartes, leur vérité et la recette restent, et
    `data` sait le refaire à l'identique."""
    for name in a.names:
        d = os.path.join(LAB, 'data', name)
        for sub in ('oracle', 'samples.jsonl'):
            p = os.path.join(d, sub)
            shutil.rmtree(p) if os.path.isdir(p) else (os.remove(p) if os.path.isfile(p) else None)
        sp = os.path.join(d, 'spec.json')
        if os.path.isfile(sp):
            spec = json.load(open(sp)); spec['cleaned'] = True; json.dump(spec, open(sp, 'w'), ensure_ascii=False, indent=1)
        print(f'jeu « {name} » : images d\'états supprimées')


def cmd_data(a):
    free = shutil.disk_usage(LAB).free / 2 ** 30
    if free < 20:
        sys.exit(f'{free:.0f} Go libres seulement sur ce disque partagé : nettoyer des jeux (synth_lab.py clean …) avant d\'en créer')
    d = os.path.join(LAB, 'data', a.name)
    spec = {'profile': a.profile, 'maps': a.maps, 'seed': a.seed, 'size': a.size, 'set': a.set, 'spacing': a.spacing, 'aug': a.aug}
    if os.path.isfile(os.path.join(d, 'spec.json')):
        old = json.load(open(os.path.join(d, 'spec.json')))
        if {k: old.get(k) for k in spec} == spec and not a.force and not old.get('cleaned'):
            print(f'jeu « {a.name} » déjà fait : {old["examples"]} exemples'); return
        shutil.rmtree(d)
    t0 = time.time()
    mdir = os.path.join(d, 'maps'); os.makedirs(mdir, exist_ok=True)
    opts = ['--profile', a.profile] + (['--size', a.size] if a.size else []) + [x for s in a.set for x in ('--set', s)]
    seeds = list(range(a.seed, a.seed + a.maps)); nw = min(a.workers, a.maps)
    with concurrent.futures.ProcessPoolExecutor(nw) as ex:      # une carte par graine, en parallèle
        list(ex.map(_synth_chunk, [[mdir] + opts + ['--name', f'm-{s:05d}', '--seed', str(s)] for s in seeds]))
    jobs = [(os.path.join(mdir, f'm-{s:05d}.mapzones.json'), os.path.join(mdir, f'm-{s:05d}.jpg'), os.path.join(d, 'oracle', f'm-{s:05d}'),
             a.spacing, a.aug, s) for s in seeds]
    with concurrent.futures.ProcessPoolExecutor(nw) as ex:
        list(ex.map(_oracle_one, jobs))
    n = 0; px = 0.0
    with open(os.path.join(d, 'samples.jsonl'), 'w', encoding='utf-8') as f:
        for j in jobs:
            for r in rows_abs(j[2], 'samples.jsonl'):
                r['src'] = a.name; f.write(json.dumps(r, ensure_ascii=False) + '\n'); n += 1
            px += json.load(open(os.path.join(j[2], 'meta.json')))['graph_length_px']
    shutil.copy(os.path.join(jobs[0][2], 'meta.json'), os.path.join(d, 'meta.json'))
    json.dump(spec | {'examples': n, 'network_px': round(px), 'time_s': round(time.time() - t0)}, open(os.path.join(d, 'spec.json'), 'w'), ensure_ascii=False, indent=1)
    print(f'jeu « {a.name} » : {a.maps} cartes, {px:.0f} px de réseau, {n} exemples, {time.time() - t0:.0f} s → {d}')


# ---- entraînement et mesures -------------------------------------------------------------------------------------------
def val_summary(v):
    return {'f1': v['dir_f1'], 'P': v['dir_precision'], 'R': v['dir_recall'], 'fin': v['end_accuracy'], 'carrefours': v['intersection_recall'],
            'angle': v['mean_angle_err_deg'], 'bce': v['bce']}


def cmd_train(a):
    real = os.path.join(LAB, 'real')
    if not os.path.isfile(os.path.join(real, 'meta.json')):
        sys.exit('lancer d\'abord : synth_lab.py real')
    r = os.path.join(LAB, 'runs', a.run)
    if os.path.isfile(os.path.join(r, 'result.json')) and not a.force:
        print(f'essai « {a.run} » déjà fait (--force pour refaire)'); return
    left = guard(600)
    os.makedirs(r, exist_ok=True)
    rng = random.Random(a.seed)
    train, parts = [], {}
    for name in a.data or []:
        rows = rows_abs(os.path.join(LAB, 'data', name), 'samples.jsonl')
        if not rows:
            sys.exit(f'jeu inconnu ou vide : {name}')
        if a.n and len(rows) > a.n // len(a.data):
            rows = rng.sample(rows, a.n // len(a.data))
        parts[name] = len(rows); train += rows
    if a.real:
        rows = rows_abs(real, 'samples.jsonl')
        if a.real < 1:
            rows = rng.sample(rows, int(len(rows) * a.real))
        parts['vraie carte'] = len(rows); train += rows
    if not train:
        sys.exit('aucune donnée : --data et/ou --real')
    val = rows_abs(real, 'samples_val.jsonl')
    for name, rows in (('samples.jsonl', train), ('samples_val.jsonl', val)):
        with open(os.path.join(r, name), 'w', encoding='utf-8') as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + '\n')
    shutil.copy(os.path.join(real, 'meta.json'), os.path.join(r, 'meta.json'))
    cmd = [PY, os.path.join(TOOLS, 'train.py'), r, '-o', r, '--epochs', str(a.epochs), '--lr', str(a.lr), '--seed', str(a.seed), '--bs', str(a.bs)]
    if a.init:
        cmd += ['--init', a.init]
    t0 = time.time()
    log = run(cmd, timeout=left)
    open(os.path.join(r, 'train.txt'), 'w').write(log)
    hist = json.load(open(os.path.join(r, 'history.json')))
    best = max(hist, key=lambda h: h['val']['dir_f1'])
    tail = hist[-min(3, len(hist)):]                     # moyenne des 3 dernières époques : moins bruitée que la meilleure
    mean = {k: round(sum(val_summary(h['val'])[k] or 0 for h in tail) / len(tail), 4) for k in val_summary(tail[0]['val'])}
    rec = {'run': a.run, 'data': a.data or [], 'parts': parts, 'init': a.init, 'epochs': a.epochs, 'lr': a.lr, 'seed': a.seed, 'n_train': len(train),
           'best_epoch': best['epoch'], 'val': val_summary(best['val']), 'val_last': val_summary(hist[-1]['val']), 'val_mean3': mean, 'train_s': round(time.time() - t0),
           'specs': {n: json.load(open(os.path.join(LAB, 'data', n, 'spec.json'))) for n in a.data or []}}
    rec['mesures'] = measure(os.path.join(r, 'model.pt'))
    json.dump(rec, open(os.path.join(r, 'result.json'), 'w'), ensure_ascii=False, indent=1)
    save_result(rec)
    os.remove(os.path.join(r, 'samples.jsonl'))          # les lignes se retrouvent dans les jeux ; on ne garde que la liste de validation
    if a.clean:
        cmd_clean(argparse.Namespace(names=a.data or []))
    v = rec['val']
    print(f'essai « {a.run} » : {len(train)} exemples {parts}, {rec["train_s"]} s · vraie carte : F1 {v["f1"]:.3f} (P {v["P"]:.3f} R {v["R"]:.3f}) '
          f'fin {v["fin"]} carrefours {v["carrefours"]} · moyenne des 3 dernières époques : F1 {mean["f1"]:.3f} carrefours {mean["carrefours"]:.3f} fin {mean["fin"]:.3f}')


def model_of(x):
    return x if os.path.isfile(x) else os.path.join(LAB, 'runs', x, 'model.pt')


def evalsets():
    """Les jeux de fausses cartes mis de côté pour l'évaluation (out/lab/evalsets.json : liste de noms de jeux)."""
    p = os.path.join(LAB, 'evalsets.json')
    return json.load(open(p)) if os.path.isfile(p) else []


def predict(model_path, root, name):
    import torch
    import model as M, train as T
    rows, X, Y = T.load_split(root, name)
    dev = M.pick_device(None)
    net, meta = M.load_checkpoint(model_path, dev)
    net.eval(); probs = []
    with torch.no_grad():
        for i in range(0, len(X), 256):
            probs.extend(torch.sigmoid(net(M.normalize(X[i:i + 256].to(dev)))).cpu().tolist())
    return rows, X, probs, meta


def predict_val(model_path):
    return predict(model_path, os.path.join(LAB, 'real'), 'samples_val.jsonl')


def kinds_of_failure(rows, probs, K):
    """Chaque état raté, rangé par sorte. Sur la vraie carte, « manque » est fiable (une galerie annotée existe) ;
    « en trop » ne l'est pas : l'annotation humaine est incomplète (niches, petits culs-de-sac non tracés), le modèle
    peut avoir raison. Renvoie (comptes, liste détaillée)."""
    import mt_graph as G
    scored, cnt = [], {}
    near = lambda u, vs: any(abs((u - v + math.pi) % (2 * math.pi) - math.pi) <= math.radians(17) for v in vs)
    for i, (r, p) in enumerate(zip(rows, probs)):
        pred = [x for x, _ in G.peaks(p, K, 0.5)]; tgt = [math.radians(t['angle_deg']) for t in r['targets']]
        miss = sum(1 for t in tgt if not near(t, pred)); extra = sum(1 for q in pred if not near(q, tgt))
        kind = 'fin' if not tgt else ('carrefour' if len(tgt) >= 2 else 'simple')
        if miss or extra:
            key = f'{kind} {"manque" if miss else "en trop"}'
            cnt[key] = cnt.get(key, 0) + 1
            scored.append((miss * 2 + extra, i, kind, miss, extra, pred, tgt))
    n = len(rows)
    cnt['manques pour 1000'] = round(1000 * sum(1 for s_ in scored if s_[3]) / n, 1)       # fiable sur la vraie carte
    cnt['en trop pour 1000'] = round(1000 * sum(1 for s_ in scored if not s_[3]) / n, 1)   # à regarder à l'œil sur la vraie carte
    return cnt, scored


def measure(model_path):
    """Un modèle jugé deux fois : sur la vraie carte (annotation humaine, incomplète) et sur des fausses cartes mises de
    côté (vérité exacte, mais elles ne contiennent que ce que le générateur sait dessiner)."""
    import train as T
    out = {}
    sets = [('vraie', os.path.join(LAB, 'real'), 'samples_val.jsonl')] + [(n, os.path.join(LAB, 'data', n), 'samples.jsonl') for n in evalsets()]
    for name, root, f in sets:
        if not os.path.isfile(os.path.join(root, f)):
            continue
        rows, X, probs, meta = predict(model_path, root, f)
        m = T.direction_metrics(rows, probs, meta['sectors'], 0.5, 17.0)
        cnt, _ = kinds_of_failure(rows, probs, meta['sectors'])
        out[name] = {'f1': m['dir_f1'], 'P': m['dir_precision'], 'R': m['dir_recall'], 'fin': m['end_accuracy'], 'carrefours': m['intersection_recall'],
                     'angle': m['mean_angle_err_deg'], 'n': len(rows), 'ratés': cnt}
    return out


def cmd_eval(a):
    guard(120)
    mp = model_of(a.model or a.run)
    res = measure(mp)
    rec = {'run': a.run, 'mesures': res}
    if not os.path.isfile(os.path.join(LAB, 'runs', a.run, 'result.json')):
        rec |= {'model': a.model, 'val': {k: res['vraie'][k] for k in ('f1', 'P', 'R', 'fin', 'carrefours', 'angle')} | {'bce': None}}
    save_result(rec)
    for name, v in res.items():
        print(f'« {a.run} » sur {name:12s} ({v["n"]:5d} états) : F1 {v["f1"]:.3f} P {v["P"]:.3f} R {v["R"]:.3f} fin {v["fin"]} carrefours {v["carrefours"]} · '
              f'manques {v["ratés"]["manques pour 1000"]}/1000, en trop {v["ratés"]["en trop pour 1000"]}/1000')


def cmd_trace(a):
    left = guard(300)
    mp = model_of(a.run); out = {}
    for i, (proj, ho) in enumerate(zip(REAL_PROJECTS, HOLDOUTS), 1):
        o = os.path.join(LAB, 'runs', a.run, f'trace-ho{i}') if not os.path.isfile(a.run) else os.path.join(LAB, 'trace', a.name or 'modele', f'ho{i}')
        run([PY, os.path.join(TOOLS, 'trace.py'), proj, REAL_MAP, '--model', mp, '--bbox', ho, '--seed', 'auto', '--reseed', '3', '-o', o], timeout=left)
        rep = json.load(open(os.path.join(o, 'report.json')))
        out[f'ho{i}'] = {k: rep.get(k) for k in ('coverage', 'precision', 'intersections', 'reasons', 'steps') if k in rep} | {'rapport': o}
        print(f'ho{i} : ' + ', '.join(f'{k} {v}' for k, v in out[f"ho{i}"].items() if k != 'rapport'))
    save_result({'run': a.name or a.run, 'trace': out})


def cmd_fails(a):
    """Planche des états de la vraie carte les plus ratés : c'est là qu'on voit ce que les fausses cartes n'apprennent pas."""
    from PIL import Image, ImageDraw
    import mt_graph as G
    guard(120)
    rows, X, probs, meta = predict_val(model_of(a.run)); K = meta['sectors']
    _, scored = kinds_of_failure(rows, probs, K)
    by = {}
    for s in scored:
        by.setdefault((s[2], 'manque' if s[3] else 'en trop'), []).append(s)
    print(f'{len(scored)} états ratés sur {len(rows)} : ' + ', '.join(f'{k[0]} {k[1]} {len(v)}' for k, v in sorted(by.items(), key=lambda kv: -len(kv[1]))))
    rng = random.Random(0); z = 3; W = meta['window']; cols = 8
    pick = []
    for k, v in sorted(by.items(), key=lambda kv: -len(kv[1])):          # chaque sorte d'erreur a sa part de la planche
        pick += rng.sample(v, min(len(v), max(4, a.n * len(v) // max(1, len(scored)))))
    pick = pick[:a.n]
    sheet = Image.new('RGB', (cols * (W * z + 6), ((len(pick) + cols - 1) // cols) * (W * z + 22)), 'white'); dr = ImageDraw.Draw(sheet)
    for j, (_, i, kind, miss, extra, pred, tgt) in enumerate(pick):
        im = Image.fromarray(X[i][:3].permute(1, 2, 0).numpy()).resize((W * z, W * z), Image.LANCZOS)
        tr = Image.fromarray(X[i][3].numpy()).resize((W * z, W * z), Image.NEAREST)
        im.paste(Image.new('RGB', im.size, (255, 200, 0)), (0, 0), tr.point(lambda v: 110 if v else 0))
        d = ImageDraw.Draw(im); c = W * z / 2
        for ang, color, ln in [(t, (0, 170, 0), 60) for t in tgt] + [(q, (230, 0, 0), 46) for q in pred]:      # 0 = devant (haut), horaire
            d.line([c, c, c + ln * math.sin(ang), c - ln * math.cos(ang)], fill=color, width=3)
        x0, y0 = (j % cols) * (W * z + 6), (j // cols) * (W * z + 22)
        sheet.paste(im, (x0, y0 + 18))
        dr.text((x0 + 2, y0 + 3), f'{kind} · {"manque " + str(miss) if miss else ""} {"en trop " + str(extra) if extra else ""} · ({rows[i]["map_pos"][0]:.0f},{rows[i]["map_pos"][1]:.0f})', fill=(0, 0, 0))
    out = a.out or os.path.join(LAB, 'runs', a.run if not os.path.isfile(a.run) else '.', f'fails-{os.path.basename(a.run)}.jpg')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    sheet.save(out, quality=88)
    print(f'→ {out} (vert = vérité, rouge = modèle, jaune = déjà tracé ; le cap est vers le haut)')
    save_result({'run': a.run if not os.path.isfile(a.run) else os.path.basename(os.path.dirname(a.run)),
                 'fails': {f'{k[0]} {k[1]}': len(v) for k, v in by.items()} | {'total': len(scored), 'états': len(rows)}})


def cmd_table(a):
    p = os.path.join(LAB, 'results.jsonl')
    rows = [json.loads(l) for l in open(p, encoding='utf-8')] if os.path.isfile(p) else []
    rows = [r for r in rows if 'val' in r and (not a.filter or a.filter in r['run'])]
    names = evalsets()
    key = lambda r: -(r.get('mesures', {}).get('vraie', {}).get('R') or r.get('val_mean3', r['val'])['R'])
    rows.sort(key=key)
    print('Vraie carte (holdouts, annotation humaine incomplète) : R = part des galeries annotées que le modèle voit (fiable) ; '
          '« en trop » = ce qu\'il voit sans que ce soit annoté (à regarder à l\'œil, pas une faute en soi).')
    print('Fausses cartes mises de côté (vérité exacte) : F1, culs-de-sac reconnus, carrefours.')
    print(f'{"essai":24s} | {"R":>5s} {"carr.":>5s} {"manq.":>5s} {"trop":>5s} {"F1":>5s} | ' + ' | '.join(f'{n[:14]:14s} F1   fin  carr.' for n in names) + ' | données')
    f = lambda x: f'{x:5.3f}' if isinstance(x, (int, float)) else '    –'
    for r in rows:
        m = r.get('mesures', {}); v = m.get('vraie') or r.get('val_mean3', r['val'])
        ra = v.get('ratés', {})
        syn = ' | '.join(f'{"":8s}{f(m[n]["f1"])} {f(m[n]["fin"])} {f(m[n]["carrefours"])}' if n in m else ' ' * 26 for n in names)
        parts = ' + '.join(f'{k} {n}' for k, n in r.get('parts', {}).items()) + (f' ← {os.path.basename(os.path.dirname(r["init"]))}' if r.get('init') else '')
        print(f'{r["run"]:24s} | {f(v["R"])} {f(v["carrefours"])} {ra.get("manques pour 1000", "–"):>5} {ra.get("en trop pour 1000", "–"):>5} {f(v["f1"])} | {syn} | {parts or r.get("model", "")}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest='cmd', required=True)
    p = sp.add_parser('real'); p.add_argument('--force', action='store_true'); p.set_defaults(f=cmd_real)
    p = sp.add_parser('data'); p.add_argument('name'); p.add_argument('--profile', default='nexus'); p.add_argument('--maps', type=int, default=24)
    p.add_argument('--seed', type=int, default=1000); p.add_argument('--size'); p.add_argument('--set', action='append', default=[])
    p.add_argument('--spacing', type=float, default=16, help='distance entre deux états le long du réseau (px)')
    p.add_argument('--aug', type=int, default=1, help='copies perturbées par état'); p.add_argument('--workers', type=int, default=12)
    p.add_argument('--force', action='store_true'); p.set_defaults(f=cmd_data)
    p = sp.add_parser('train'); p.add_argument('run'); p.add_argument('--data', nargs='*'); p.add_argument('--real', type=float, nargs='?', const=1.0, default=0.0,
                                                                                                    help='ajouter les exemples de la vraie carte (une fraction)')
    p.add_argument('--init'); p.add_argument('--epochs', type=int, default=10); p.add_argument('--lr', type=float, default=3e-4); p.add_argument('--bs', type=int, default=64)
    p.add_argument('--seed', type=int, default=0); p.add_argument('--n', type=int, help='nombre total d\'exemples de fausses cartes (tirés au hasard)')
    p.add_argument('--clean', action='store_true', help='supprimer les images d\'états des jeux utilisés une fois l\'entraînement fini')
    p.add_argument('--force', action='store_true'); p.set_defaults(f=cmd_train)
    p = sp.add_parser('clean'); p.add_argument('names', nargs='+'); p.set_defaults(f=cmd_clean)
    p = sp.add_parser('eval'); p.add_argument('run'); p.add_argument('model', nargs='?'); p.set_defaults(f=cmd_eval)
    p = sp.add_parser('trace'); p.add_argument('run'); p.add_argument('--name'); p.set_defaults(f=cmd_trace)
    p = sp.add_parser('fails'); p.add_argument('run'); p.add_argument('-n', type=int, default=48); p.add_argument('-o', '--out'); p.set_defaults(f=cmd_fails)
    p = sp.add_parser('table'); p.add_argument('filter', nargs='?'); p.set_defaults(f=cmd_table)
    a = ap.parse_args()
    os.makedirs(LAB, exist_ok=True)
    a.f(a)


if __name__ == '__main__':
    main()
