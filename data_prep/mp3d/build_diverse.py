#!/usr/bin/env python3
"""DIVERSE MP3D rendered-SLAM pairs (Ruey 2026-11-29: "a more diverse set that include our distribution range can help").
Per house, walk k (render_diverse.py: camera / motion / duration / image / SLAM config drawn per walk) -> Structure-PLP-SLAM build2
with the walk's own slam.yaml -> ScanNet++ GT-pose rule -> > CAP lines: SLAM on time halves, then thirds (as v1 / ScanNet++ q3200)
-> pair with a REFERENCE REGIME drawn per query (full range, not calibrated):
   crease angle 25 / 35 / 50 deg (.25 / .5 / .25; 35 = the ScanNet++ recipe)
   crop  room (.35: trajectory xy box + U(0.5, 3) m, storey z) / storey (.35: v1) / partial (.15: box of a random 30-70% time slice of
         the trajectory + U(1, 4) m, storey z -> part of the query has no reference) / house (.15: every storey); > CAP -> trajectory box
         + 4 m (v1 rule); < 30 lines -> storey
-> labels = space_common.gt_corr (benchmark rule, perp 0.15) -> evaluation/mp3d/pairs_div/<house>_d<k>[_p..].npz (+ regime fields),
funnel.jsonl; frames and the SLAM db deleted.
    python build_diverse.py --houses all --walks 40 --procs 6
"""
import argparse, glob, json, os, shutil, subprocess, sys, zlib
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mp3d_build as B

OUT = f'{B.R}/evaluation/mp3d/pairs_div'
REF = f'{B.R}/evaluation/mp3d/ref'
CAP, PERP = 3200, 0.15
CPUS = os.environ.get('MP3D_CPUS', '0-23')


def slam(seq, db):
    env = dict(os.environ, LD_LIBRARY_PATH=f'{B.SP}/build2/lib:' + os.environ.get('LD_LIBRARY_PATH', ''))
    for _ in range(2):
        with open(db[:-3] + '.log', 'w') as lg:
            subprocess.run(['timeout', '1800', 'nice', '-n', '15', 'taskset', '-c', CPUS, f'{B.SP}/build2/run_tum_rgbd_slam_with_line',
                            '-v', f'{B.SP}/orb_vocab/orb_vocab.dbow2', '-c', f'{seq}/slam.yaml', '-d', seq, '--no-sleep', '--auto-term',
                            '--frame-skip', '1', '-p', db], cwd=B.SP, env=env, stdout=lg, stderr=subprocess.STDOUT)
        if os.path.exists(db) and os.path.getsize(db) > 0:
            return True
    return False


def sub_seq(seq, i, n):
    d = B.sub_seq(seq, i, n)
    for f in ('slam.yaml', 'walk.json'):
        shutil.copy(f'{seq}/{f}', f'{d}/{f}')
    return d


def ref_regime(refs, floor, traj, rng):
    deg = [25, 35, 50][rng.choice(3, p=[.25, .5, .25])]
    L = refs[deg]; crop = ['room', 'storey', 'partial', 'house'][rng.choice(4, p=[.35, .35, .15, .15])]
    z0, z1 = np.minimum(L[:, 2], L[:, 5]), np.maximum(L[:, 2], L[:, 5])
    storey = (z1 > floor - 0.3) & (z0 < floor + 3.2)
    mid = (L[:, :2] + L[:, 3:5]) / 2
    def box(P, m):
        lo, hi = P.min(0)[:2] - m, P.max(0)[:2] + m
        return np.all((mid >= lo) & (mid <= hi), axis=1)
    info = dict(ref_deg=deg, ref_crop=crop)
    if crop == 'room':
        m = rng.uniform(0.5, 3); keep = storey & box(traj, m); info['ref_margin'] = float(m)
    elif crop == 'partial':
        fr = rng.uniform(0.3, 0.7); a = rng.uniform(0, 1 - fr); n = len(traj)
        sl = traj[int(a * n):max(int((a + fr) * n), int(a * n) + 2)]; m = rng.uniform(1, 4)
        keep = storey & box(sl, m); info.update(ref_margin=float(m), ref_slice=float(fr))
    elif crop == 'house':
        keep = np.ones(len(L), bool)
    else:
        keep = storey
    if keep.sum() > CAP:
        keep &= box(traj, 4)
    if keep.sum() < 30:
        keep = storey; info['ref_crop'] = 'storey(fallback)'
        if keep.sum() > CAP:
            keep &= box(traj, 4)
    return L[keep], info


def make_pair(db, seq, refs, floor, name, rng):
    from build_scannetpp_pairs_gt import validate
    from space_common import apply, gt_corr
    st, f = validate(db, f'{seq}/gt_tum.txt')
    if st != 'ok':
        return dict(name=name, status=st)
    M = f['M'].astype(float)
    if len(M) > CAP:
        return dict(name=name, status='over cap', n_lines=len(M))
    gt = np.loadtxt(f'{seq}/gt_tum.txt', comments='#')[:, 1:4]
    L, info = ref_regime(refs, floor, gt, rng)
    Mt = apply(M, f['s'], f['Rm'], f['t'])
    qs, rs = [], []
    for k in range(0, len(Mt), 1000):
        q, r = gt_corr(Mt[k:k + 1000], L, perp=PERP); qs.append(q + k); rs.append(r)
    qi, ri = np.concatenate(qs).astype(int), np.concatenate(rs).astype(int)
    w = json.load(open(f'{seq}/walk.json'))
    np.savez_compressed(f'{OUT}/{name}.npz', q1=M[:, :3], q2=M[:, 3:6], r1=L[:, :3], r2=L[:, 3:6], s_gt=f['s'], R_gt=f['Rm'], t_gt=f['t'],
                        qi=qi, ri=ri, perp=PERP, usable=True, ate=f['ate'], ate_rel=f['ate_rel'], rot_res_med=f['rot_res_med'],
                        n_kf=len(f['ts']), regime=json.dumps(dict(info, mode=w['mode'], slam=w['slam'], fps=w['cam']['FPS'], W=w['cam']['W'])))
    return dict(name=name, status='ok', n_lines=len(M), n_ref=len(L), gt_corr=len(qi), q_cov=len(set(qi.tolist())) / max(len(M), 1),
                ate_rel=float(f['ate_rel']), mode=w['mode'], slam=w['slam'], **info)


def do_walk(seq, refs, floor, recs, rng, depth=0, name=None):
    name = name or os.path.basename(seq)
    db = f'{seq}.db'
    if not slam(seq, db):
        recs.append(dict(name=name, status='SLAM failed')); return
    r = make_pair(db, seq, refs, floor, name, rng)
    os.remove(db)
    if r['status'] == 'over cap' and depth < 2:
        n = 2 if depth == 0 else 3
        for i in range(n):
            do_walk(sub_seq(seq, i, n), refs, floor, recs, rng, depth + 1, f'{name}_p{i}of{n}')
        return
    recs.append(r)


def house_job(args):
    house, walks, seed = args
    import render_diverse as RD
    refs = {d: np.load(f'{REF}/{house}__crease{"" if d == 35 else d}.npz')['lines'].astype(float) for d in (25, 35, 50)}
    for k in range(walks):
        seq = f'{B.SEQ}/{house}_d{k}'
        if os.path.exists(f'{OUT}/done/{house}_d{k}'):
            continue
        shutil.rmtree(seq, ignore_errors=True)
        for d in glob.glob(f'{seq}_p*'):
            shutil.rmtree(d, ignore_errors=True)
        recs = []
        sys.argv = ['render_diverse.py', '--houses', house, '--walks', str(k + 1), '--out', B.SEQ, '--seed', str(seed), '--only_walk', str(k)]
        try:
            RD.main()
        except Exception as e:                                        # noqa: BLE001
            recs.append(dict(name=f'{house}_d{k}', status=f'render failed: {e!r}'[:200]))
        if os.path.exists(f'{seq}/gt_tum.txt'):
            try:                                                      # one bad walk must never kill the pool (2026-11-29 crash)
                floor = json.load(open(f'{seq}/walk.json'))['floor']
                do_walk(seq, refs, floor, recs, np.random.default_rng(zlib.crc32(f'divref|{house}|{seed}|{k}'.encode())))
            except Exception as e:                                    # noqa: BLE001
                recs.append(dict(name=f'{house}_d{k}', status=f'build failed: {e!r}'[:200]))
        shutil.rmtree(seq, ignore_errors=True)
        for d in glob.glob(f'{seq}_p*'):
            shutil.rmtree(d, ignore_errors=True)
        with open(f'{OUT}/funnel.jsonl', 'a') as f:
            for r in recs:
                f.write(json.dumps(dict(r, house=house)) + '\n')
        open(f'{OUT}/done/{house}_d{k}', 'w').close()
        print(house, k, flush=True)
    return house


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--houses', default='all'); ap.add_argument('--walks', type=int, default=40)
    ap.add_argument('--procs', type=int, default=6); ap.add_argument('--seed', type=int, default=1)
    a = ap.parse_args()
    os.makedirs(f'{OUT}/done', exist_ok=True); os.makedirs(B.SEQ, exist_ok=True)
    hs = sorted(os.path.basename(p).split('__')[0] for p in glob.glob(f'{REF}/*__crease.npz')) if a.houses == 'all' else a.houses.split(',')
    with Pool(a.procs, maxtasksperchild=1) as p:
        for h in p.imap_unordered(house_job, [(h, a.walks, a.seed) for h in hs]):
            print('house done', h, flush=True)
