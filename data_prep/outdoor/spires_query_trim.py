#!/usr/bin/env python3
"""spires_query_trim.py -- shrink the Spires query maps that exceed a line budget (Ruey 2026-11-07: "do the same with outdoor
query map", "you can also change the size of the submap to see if it fit into the cap").

    python data_prep/outdoor/spires_query_trim.py run   [--budget 3200]     # SLAM arms on the units over budget
    python data_prep/outdoor/spires_query_trim.py score [--budget 3200]     # -> evaluation/spires_query_trim/score.json
    python data_prep/outdoor/spires_query_trim.py pairs --arm m30           # -> test_data/spires/pairs_v1m_q30_<arm>/

Units = usable pairs of test_data/spires/pairs_v1m_q30 whose query map has > budget lines (6 quarters + 7 full walks at 3200).
Arms (all on top of the outdoor variant SPLP_LINEFIX=cap,obs,cull, pipeline.VARIANTS['capobscull']):
  m30 / m40  SPLP_LINEMATCH=30,200,10 / 40,300,10 (triangulation line-match gate, mapping_module.cc), same sequence;
  half       quarters only: the quarter cut into two halves by time (<quarter>h0 / h1, same rule as pipeline.cmd_quarters).
Maps: test_data/spires/mono/lm_<arm>/<name>.db (+ .log).  Validity = pipeline.pose_valid (the ScanNet++ GT-pose rule).
GT correspondences against the unit's q30 reference (for a half: that reference cropped to the half's GT trajectory box
+ 30 m, the build_pairs_ref --crop rule), PERP 0.25 as the cell.
"""
import argparse, glob, json, os, shutil, subprocess, sys, time
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [f'{R}/data_prep/outdoor', f'{R}/data_prep/common']
import numpy as np

SP = f'{R}/test_data/spires'
CELL = f'{SP}/pairs_v1m_q30'
S = f'{R}/third_party/Structure-PLP-SLAM'
OUTD = f'{R}/evaluation/spires_query_trim'
GATES = {'m30': '30,200,10', 'm40': '40,300,10'}


def say(*a):
    print(time.strftime('[%F %T]'), *a, flush=True)


def units(budget):
    out = []
    for c in ('spires_submap', 'spires_full'):
        for f in sorted(glob.glob(f'{CELL}/{c}/*.npz')):
            g = np.load(f)
            if bool(g['usable']) and len(g['q1']) > budget:
                out.append((c, os.path.basename(f)[:-4], len(g['q1'])))
    return out


def part_names(q, K):
    return [f'{q}h{k}' for k in range(2)] if K == 2 else [f'{q}p{K}{k}' for k in range(K)]


def make_halves(q, K=2):
    """The quarter cut into K equal time pieces (K = 2: halves <q>h0/h1; else <q>p<K><i>)."""
    d = f'{SP}/seq/{q}'
    rows = [l for l in open(f'{d}/rgb.txt') if l.strip() and not l.startswith('#')]
    gts = [l for l in open(f'{d}/gt_tum.txt') if l.strip() and not l.startswith('#')]
    n, names = len(rows), []
    for k, nm in enumerate(part_names(q, K)):
        h = f'{SP}/seq/{nm}'; names.append(nm)
        if os.path.exists(f'{h}/meta.json'):
            continue
        os.makedirs(h, exist_ok=True)
        if not os.path.exists(f'{h}/rgb'):
            os.symlink(os.path.realpath(f'{d}/rgb'), f'{h}/rgb')
        sl = slice(k * n // K, (k + 1) * n // K)
        t0, t1 = float(rows[sl][0].split()[0]), float(rows[sl][-1].split()[0])
        hdr = '# color images\n# file: oxford spires half quarter\n# timestamp filename\n'
        open(f'{h}/rgb.txt', 'w').write(hdr + ''.join(rows[sl]))
        open(f'{h}/depth.txt', 'w').write(hdr + ''.join(rows[sl]))
        open(f'{h}/gt_tum.txt', 'w').write('# camera -> TLS map\n' + ''.join(
            g for g in gts if t0 - 1e-6 <= float(g.split()[0]) <= t1 + 1e-6))
        shutil.copy(f'{d}/K.txt', f'{h}/K.txt')
        json.dump(dict(quarter=q, part=k, n_parts=K, n_frames=len(rows[sl])), open(f'{h}/meta.json', 'w'))
    return names


def slam(name, arm, tries=2):
    import pipeline as PL
    out = f'{SP}/mono/lm_{arm}/{name}.db'
    if os.path.exists(out) and os.path.getsize(out):
        return 'skip'
    os.makedirs(os.path.dirname(out), exist_ok=True)
    cfg = PL.write_cfg(name)
    env = dict(os.environ, LD_LIBRARY_PATH=f'{S}/build2/lib:' + os.environ.get('LD_LIBRARY_PATH', ''),
               SPLP_LINEFIX=PL.VARIANTS['capobscull'])
    env.pop('SPLP_LINEMATCH', None)
    if arm in GATES:
        env['SPLP_LINEMATCH'] = GATES[arm]
    t0 = time.time()
    for t in range(tries):
        with open(out[:-3] + '.log', 'w') as lg:
            rc = subprocess.call(['timeout', '5400', 'nice', '-n', '15', f'{S}/build2/run_tum_rgbd_slam_with_line',
                                  '-v', f'{S}/orb_vocab/orb_vocab.dbow2', '-c', cfg, '-d', f'{SP}/seq/{name}',
                                  '--no-sleep', '--auto-term', '--frame-skip', '1', '-p', out],
                                 cwd=S, env=env, stdout=lg, stderr=subprocess.STDOUT)
        if os.path.exists(out) and os.path.getsize(out):
            return f'ok rc={rc} try={t + 1} {time.time() - t0:.0f}s'
    return f'FAIL rc={rc}'


def cmd_run(a):
    U = units(a.budget)
    say(len(U), 'units over', a.budget, [u[1] for u in U])
    jobs = [(n, 'm30') for _, n, _ in U]
    jobs += [(h, 'half') for c, n, _ in U if c == 'spires_submap' for h in make_halves(n)]
    jobs += [(n, 'm40') for _, n, _ in U]
    for n, arm in jobs:
        say(n, arm, slam(n, arm))


def evaluate(name, arm, parent, cell):
    """-> (record, pair dict or None) for one map."""
    import pipeline as PL
    from space_common import read_db, apply
    db = f'{SP}/mono/lm_{arm}/{name}.db'
    rec = dict(name=name, arm=arm, parent=parent)
    if not os.path.exists(db) or not os.path.getsize(db):
        return dict(rec, status='no map'), None
    P, ts, C, Rwc = read_db(db, with_rot=True)
    ok, al, rot, rel = PL.pose_valid(name, (P, ts, C, Rwc))
    rec.update(n=int(len(P)), status='ok' if ok else 'invalid pose', rot_res=rot, ate_rel=rel)
    if not ok:
        return rec, None
    g = dict(np.load(f'{CELL}/{cell}/{parent}.npz', allow_pickle=True))
    L = np.c_[g['r1'], g['r2']].astype(float)
    if name != parent:                                    # half: crop the quarter's reference to the half's GT box + 30 m
        gt = np.loadtxt(f'{SP}/seq/{name}/gt_tum.txt')[:, 1:4]
        lo, hi = gt.min(0) - 30, gt.max(0) + 30
        mid = (L[:, :3] + L[:, 3:]) / 2
        L = L[np.all((mid >= lo) & (mid <= hi), 1)]
    qi, ri = PL.gt_corr_blocked(apply(P, *al[:3]), L, PL.PERP)
    rec.update(n_ref=int(len(L)), gt_corr=int(len(qi)))
    g.update(q1=P[:, :3], q2=P[:, 3:6], r1=L[:, :3], r2=L[:, 3:6], s_gt=al[0], R_gt=al[1], t_gt=al[2], qi=qi, ri=ri,
             usable=bool(len(L) >= 8), map=f'lm_{arm}')
    return rec, g


def cmd_score(a):
    os.makedirs(OUTD, exist_ok=True)
    recs = []
    for c, n, nq in units(a.budget):
        g = np.load(f'{CELL}/{c}/{n}.npz')
        recs.append(dict(name=n, arm='cell', parent=n, n=nq, gt_corr=int(len(g['qi'])), n_ref=int(len(g['r1'])), status='ok'))
        for arm in ('m30', 'm40'):
            recs.append(evaluate(n, arm, n, c)[0])
        if c == 'spires_submap':
            for k in range(2):
                recs.append(evaluate(f'{n}h{k}', 'half', n, c)[0])
    json.dump(recs, open(f'{OUTD}/score.json', 'w'), indent=1, default=float)
    for r in recs:
        print(f"{r['name']:42s} {r['arm']:5s} lines {r.get('n', 0):6d} GT {r.get('gt_corr', 0):4d} ref {r.get('n_ref', 0):6d} {r['status']}")


def cmd_pairs(a):
    """Copy of pairs_v1m_q30 where each over-budget unit's query is the arm's map (cell file kept if the map fails the
    pose rule).  --arm half replaces each over-budget quarter by its two halves (full walks keep the cell file)."""
    out = f'{SP}/pairs_v1m_q30_{a.arm}'
    for c in ('spires_submap', 'spires_full'):
        os.makedirs(f'{out}/{c}', exist_ok=True)
        for f in glob.glob(f'{CELL}/{c}/*.npz'):
            shutil.copy(f, f'{out}/{c}/')
    for c, n, _ in units(a.budget):
        names = [f'{n}h0', f'{n}h1'] if a.arm == 'half' and c == 'spires_submap' else [n]
        arm = a.arm if a.arm != 'half' or c == 'spires_submap' else None
        if arm is None:
            continue
        got = [(m, evaluate(m, arm, n, c)[1]) for m in names]
        if all(g is not None for _, g in got):
            if a.arm == 'half':
                os.remove(f'{out}/{c}/{n}.npz')
            for m, g in got:
                np.savez_compressed(f'{out}/{c}/{m}.npz', **g)
            print(n, '->', [m for m, _ in got])
        else:
            print(n, 'kept the cell map (a new map fails the pose rule)')


def cmd_pieces(a):
    """--units q:K,... -> SLAM on the K time pieces (arm 'pieces', stock gate + capobscull), then pair files for the pieces (all
    valid) in OUTD/pieces_pairs/<cell>/ (reference = the quarter's q30 reference cropped to the piece's GT box + 30 m)."""
    from concurrent.futures import ThreadPoolExecutor
    for item in a.units.split(','):
        q, K = item.split(':'); K = int(K)
        names = make_halves(q, K)
        with ThreadPoolExecutor(a.jobs) as ex:
            for n, st in zip(names, ex.map(lambda n: slam(n, 'pieces'), names)):
                say(n, 'pieces', st)
        got = [(n, evaluate(n, 'pieces', q, 'spires_submap')) for n in names]
        for n, (rec, _) in got:
            say(rec)
        if all(g is not None for _, (_, g) in got):
            os.makedirs(f'{OUTD}/pieces_pairs/spires_submap', exist_ok=True)
            for n, (_, g) in got:
                np.savez_compressed(f'{OUTD}/pieces_pairs/spires_submap/{n}.npz', **g)
            say(q, '->', names)
        else:
            say(q, 'a piece fails the pose rule; keeping the halves')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['run', 'score', 'pairs', 'pieces'])
    ap.add_argument('--units', default='')
    ap.add_argument('--jobs', type=int, default=3)
    ap.add_argument('--budget', type=int, default=3200)
    ap.add_argument('--arm', default='m30')
    a = ap.parse_args()
    dict(run=cmd_run, score=cmd_score, pairs=cmd_pairs, pieces=cmd_pieces)[a.cmd](a)


if __name__ == '__main__':
    main()
