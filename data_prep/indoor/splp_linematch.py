#!/usr/bin/env python3
"""splp_linematch.py -- re-run Structure-PLP-SLAM on the ScanNet++ scenes whose query map exceeds a line budget, with a
stricter keyframe line-match gate (SPLP_LINEMATCH="ham,px,deg[,mutual]", mapping_module.cc; unset = the fork's 50,400,20).

    python data_prep/indoor/splp_linematch.py run   --scenes 2c7c10379b,... --arms stock=,m40=40,300,10 --jobs 2
    python data_prep/indoor/splp_linematch.py score --arms stock,m40 [--scenes ...]    # -> evaluation/splp_linematch/score.jsonl
    python data_prep/indoor/splp_linematch.py pairs --arm m40 --out evaluation/pairs_gt/scannetpp_render_lm40

Ruey 2026-11-07: "rerun the slam at a config that reduce the number of lines" + "you can just rerun the case that got capped
by 3600".  Why the maps are big: query size tracks sequence length (corr with keyframes 0.78); per line the big maps look
like the rest (81% < 0.3 m; lines found in < 10 frames match the reference 6-9% vs 23% for >= 50).  The loosened
triangulation gate (Hamming 50, 400 px, 20 deg vs upstream 30 / 200 / 5) was measured 2026-09-24 as the main source of
off-mesh lines.  Frames are re-extracted per scene to ext4 (FRAMES; never /mnt/crucial, exFAT) and deleted afterwards.
Split (Ruey 2026-11-07, "if it's too big maybe we can split it into two sequences per scene"): `run --split` cuts the frame list
into two halves by time (<scene>h0 / h1, same rule as Spires; `--scenes sc:K` = K pieces <scene>p<K><i>) and runs each with the arm's gate; each half's GT slice is kept in
OUTD/half_gt/ so the GT-pose rule judges the half on its own trajectory.  `score` / `pairs` treat a name ending in h0/h1 the same way.
Maps: evaluation/mono_maps/SPLP_lm_<arm>/scannetpp/<scene>.db (+ .log).  Validity = the cell's GT-pose rule
(build_scannetpp_pairs_gt.validate); GT correspondences against the rendered-mesh reference (as scannetpp_render).
"""
import argparse, glob, json, os, shutil, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [f'{R}/data_prep/indoor', f'{R}/data_prep/common']
import numpy as np

S = f'{R}/third_party/Structure-PLP-SLAM'
BIN, VOC = f'{S}/build2/run_tum_rgbd_slam_with_line', f'{S}/orb_vocab/orb_vocab.dbow2'
CFG = f'{R}/evaluation/configs_splp'
FRAMES = '/home/rueyday/scannetpp_frames_s4'
MAPS = f'{R}/evaluation/mono_maps'
CELL = f'{R}/evaluation/pairs_gt/scannetpp_render'
REF = f'{R}/evaluation/lidar_maps_scannetpp_render'
OUTD = f'{R}/evaluation/splp_linematch'


def gt_path(name):
    """GT trajectory of a scene or of a half (<scene>h0 / h1, sliced at run time)."""
    if len(name) > 10:                                 # <scene>h0/h1 (halves) or <scene>p<K><i> (K time pieces)
        return f'{OUTD}/half_gt/{name}.txt'
    return f'/mnt/crucial/scannetpp_seq/{name}/gt_tum.txt'


def part_names(sc, K):
    return [f'{sc}h{k}' for k in range(2)] if K == 2 else [f'{sc}p{K}{k}' for k in range(K)]


def make_halves(sc, seq, K=2):
    """Cut the frame list into K equal time pieces (K = 2: the halves)."""
    rows = [l for l in open(f'{seq}/rgb.txt') if l.strip() and not l.startswith('#')]
    gts = [l for l in open(f'{seq}/gt_tum.txt') if l.strip() and not l.startswith('#')]
    n, out = len(rows), []
    os.makedirs(f'{OUTD}/half_gt', exist_ok=True)
    for k, name in enumerate(part_names(sc, K)):
        h = f'{FRAMES}/{name}'; os.makedirs(h, exist_ok=True)
        if not os.path.exists(f'{h}/rgb'):
            os.symlink(f'{seq}/rgb', f'{h}/rgb')
        part = rows[k * n // K:(k + 1) * n // K]
        t0, t1 = float(part[0].split()[0]), float(part[-1].split()[0])
        hdr = '# color images\n# timestamp filename\n#\n'
        open(f'{h}/rgb.txt', 'w').write(hdr + ''.join(part))
        open(f'{h}/depth.txt', 'w').write(hdr + ''.join(part))
        gt = '# timestamp tx ty tz qx qy qz qw\n' + ''.join(g for g in gts if t0 - 1e-6 <= float(g.split()[0]) <= t1 + 1e-6)
        open(f'{h}/gt_tum.txt', 'w').write(gt); open(f'{OUTD}/half_gt/{name}.txt', 'w').write(gt)
        shutil.copy(f'{seq}/K.txt', f'{h}/K.txt')
        out.append((name, h))
    return out


def say(*a):
    print(time.strftime('[%F %T]'), *a, flush=True)


def slam(scene, arm, spec, seq, tries=3):
    out = f'{MAPS}/SPLP_lm_{arm}/scannetpp/{scene}.db'
    if os.path.exists(out) and os.path.getsize(out) > 0:
        return arm, 'skip'
    os.makedirs(os.path.dirname(out), exist_ok=True)
    env = dict(os.environ, LD_LIBRARY_PATH=f'{S}/build2/lib:' + os.environ.get('LD_LIBRARY_PATH', ''))
    env.pop('SPLP_LINEMATCH', None)
    if spec:
        env['SPLP_LINEMATCH'] = spec
    t0 = time.time()
    for t in range(tries):
        with open(out[:-3] + '.log', 'w') as lg:
            rc = subprocess.call(['timeout', '5400', 'nice', '-n', '15', BIN, '-v', VOC, '-c', f'{CFG}/scannetpp_{scene[:10]}.yaml',
                                  '-d', seq, '--no-sleep', '--auto-term', '--frame-skip', '1', '-p', out],
                                 cwd=S, env=env, stdout=lg, stderr=subprocess.STDOUT)
        if os.path.exists(out) and os.path.getsize(out) > 0:
            return arm, f'ok rc={rc} try={t + 1} {time.time() - t0:.0f}s'
    return arm, f'FAIL rc={rc}'


def cmd_run(a):
    import prep_scannetpp as P
    arms = dict(x.split('=', 1) for x in a.arms.split(';'))
    P.OUT = FRAMES
    for item in a.scenes.split(','):
        sc, K = (item.split(':')[0], int(item.split(':')[1])) if ':' in item else (item, 2 if a.split else 1)
        names = part_names(sc, K) if K > 1 else [sc]
        todo = {k: v for k, v in arms.items() if not all(os.path.exists(f'{MAPS}/SPLP_lm_{k}/scannetpp/{n}.db') for n in names)}
        if not todo:
            say(sc, 'all arms done'); continue
        if a.claim:                       # shared work queue: several units take the same list, each scene goes to one unit
            cd = f'{OUTD}/claims/{a.claim}'; os.makedirs(cd, exist_ok=True)
            try:
                os.close(os.open(f'{cd}/{sc}', os.O_CREAT | os.O_EXCL))
            except FileExistsError:
                continue
        info, err = P.prep_scene(sc, 4, 960, force=True)
        seq = f'{FRAMES}/{sc}'
        if err:
            say(sc, 'prep failed:', err); continue
        gt_old = open(f'/mnt/crucial/scannetpp_seq/{sc}/gt_tum.txt').read()
        assert open(f'{seq}/gt_tum.txt').read() == gt_old, f'{sc}: re-extracted gt_tum differs from the canonical one'
        shutil.copy(f'{seq}/rgb.txt', f'{seq}/depth.txt')
        say(sc, 'frames', info['n'], 'arms', list(todo))
        units = make_halves(sc, seq, K) if K > 1 else [(sc, seq)]
        tasks = [(n, d, k, v) for n, d in units for k, v in todo.items()]
        with ThreadPoolExecutor(a.jobs) as ex:
            for (n, _, _, _), (arm, st) in zip(tasks, ex.map(lambda t: slam(t[0], t[2], t[3], t[1]), tasks)):
                say(' ', n, arm, st)
        for n, d in units:
            if d != seq:
                shutil.rmtree(d)
        shutil.rmtree(seq)


def score_one(task):
    from build_scannetpp_pairs_gt import validate
    from space_common import apply, gt_corr
    sc, arm = task
    db = f'{MAPS}/SPLP_lm_{arm}/scannetpp/{sc}.db' if arm != 'cell' else None
    rec = dict(scene=sc, arm=arm)
    gtp = gt_path(sc)
    if arm == 'cell':
        g = np.load(f'{CELL}/{sc[:10]}.npz')
        return dict(rec, status='ok', n=len(g['q1']), gt_corr=len(g['qi']), n_kf=int(g['n_kf']), rot_res=float(g['rot_res_med']),
                    ate_rel=float(g['ate_rel']))
    if not os.path.exists(db):
        return dict(rec, status='no map')
    status, f = validate(db, gtp)
    rec.update(status=status, n=len(f.get('M', [])), n_kf=len(f.get('ts', [])))
    if status != 'ok':
        return rec
    L = np.load(f'{REF}/{sc[:10]}.npz')['lines'].astype(float)
    Mt = apply(f['M'].astype(float), f['s'], f['Rm'], f['t'])
    nq = sum(len(gt_corr(Mt[k:k + 1000], L, perp=0.15)[0]) for k in range(0, len(Mt), 1000))
    return dict(rec, gt_corr=int(nq), rot_res=f['rot_res_med'], ate_rel=f['ate_rel'])


def cmd_score(a):
    from multiprocessing import Pool
    scenes = a.scenes.split(',') if a.scenes else sorted({os.path.basename(f)[:-3] for arm in a.arms.split(',') if arm != 'cell'
                                                          for f in glob.glob(f'{MAPS}/SPLP_lm_{arm}/scannetpp/*.db')})
    tasks = [(sc, arm) for sc in scenes for arm in ['cell'] + [x for x in a.arms.split(',') if x != 'cell']]
    os.makedirs(OUTD, exist_ok=True)
    with Pool(a.procs) as p:
        recs = p.map(score_one, tasks)
    with open(f'{OUTD}/score.jsonl', 'a') as fh:
        for r in recs:
            fh.write(json.dumps(r) + '\n')
    by = {}
    for r in recs:
        by.setdefault(r['scene'], {})[r['arm']] = r
    arms = ['cell'] + [x for x in a.arms.split(',') if x != 'cell']
    print('scene       ' + ''.join(f'{x:>22s}' for x in arms) + '     (lines / GT corr / valid)')
    for sc, d in by.items():
        print(f'{sc}  ' + ''.join(f"{d[x].get('n', 0):>9d}/{d[x].get('gt_corr', 0):>5d}/{'ok' if d[x]['status'] == 'ok' else 'X':>4s}  "
                                    for x in arms))


def cmd_pairs(a):
    """Pair files for the re-run scenes with arm a.arm, same format as scannetpp_render (query + GT Sim(3) from the new map)."""
    from build_scannetpp_pairs_gt import validate
    from space_common import apply, gt_corr
    os.makedirs(a.out, exist_ok=True)
    n = 0
    for db in sorted(glob.glob(f'{MAPS}/SPLP_lm_{a.arm}/scannetpp/*.db')):
        sc = os.path.basename(db)[:-3]
        status, f = validate(db, gt_path(sc))
        if status != 'ok':
            print(sc, status); continue
        g = dict(np.load(f'{CELL}/{sc[:10]}.npz', allow_pickle=True))
        L = np.load(f'{REF}/{sc[:10]}.npz')['lines'].astype(float)
        M = f['M'].astype(float); Mt = apply(M, f['s'], f['Rm'], f['t'])
        qs, rs = [], []
        for k in range(0, len(Mt), 1000):
            q, r = gt_corr(Mt[k:k + 1000], L, perp=0.15); qs.append(q + k); rs.append(r)
        g.update(q1=M[:, :3], q2=M[:, 3:6], s_gt=f['s'], R_gt=f['Rm'], t_gt=f['t'], qi=np.concatenate(qs).astype(int),
                 ri=np.concatenate(rs).astype(int), map=f'SPLP_lm_{a.arm}', ate=f['ate'], ate_rel=f['ate_rel'],
                 rot_res_med=f['rot_res_med'], n_kf=len(f['ts']))
        np.savez_compressed(f'{a.out}/{sc}.npz', **g); n += 1
    print(n, 'pairs ->', a.out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['run', 'score', 'pairs'])
    ap.add_argument('--scenes', default='')
    ap.add_argument('--arms', default='', help="run: 'name=spec;name=spec' (empty spec = fork default); score: comma list")
    ap.add_argument('--arm', default='')
    ap.add_argument('--out', default='')
    ap.add_argument('--jobs', type=int, default=2)
    ap.add_argument('--claim', default='', help='run: queue name; units sharing it split the scene list (claim files)')
    ap.add_argument('--split', action='store_true', help='run: two time halves per scene (<scene>h0 / h1)')
    ap.add_argument('--procs', type=int, default=4)
    a = ap.parse_args()
    dict(run=cmd_run, score=cmd_score, pairs=cmd_pairs)[a.cmd](a)


if __name__ == '__main__':
    main()
