#!/usr/bin/env python3
"""MP3D rendered-SLAM training pairs (Ruey 2026-11-28: render idea for indoor, "remember the around 3200 cap (same way do the scannet)").

Per house (one process; houses in parallel), for each walk k:
  render (render_walks.py) -> Structure-PLP-SLAM build2 stock ScanNet++ config -> GT-pose rule of the ScanNet++ cell
  (build_scannetpp_pairs_gt.validate: >= 10 keyframes matched, rot residual <= 10 deg, centre error <= 10% of the trajectory)
  -> if the map has > CAP lines: re-run SLAM on the two time halves (then K pieces, as assemble_q3200 did for ScanNet++), each
  judged by the same rule on its own GT slice -> pair npz (pairs_cap4000_all layout: q1 q2 r1 r2 s_gt R_gt t_gt qi ri perp; labels =
  space_common.gt_corr, the benchmark rule, perp 0.15) -> delete frames and the SLAM db (disk).
Reference = the house crease lines (build_crease_ref.py) on the walk's storey (z within floor-0.3 .. floor+3.2); if still > CAP, the
walk's xy box + 4 m.  The evaluator / trainer then subsample to 3200 uniformly, as for ScanNet++.
    python mp3d_build.py --houses all --walks 24 --procs 4   -> evaluation/mp3d/pairs/<house>_w<k>[_p<i>of<n>].npz, funnel.jsonl
"""
import argparse, glob, json, os, shutil, subprocess, sys
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np
from multiprocessing import Pool
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [f'{R}/data_prep/indoor', f'{R}/data_prep/common', f'{R}/data_prep/mp3d']
SP = f'{R}/third_party/Structure-PLP-SLAM'
CFG = f'{R}/evaluation/mp3d/splp_mp3d.yaml'
SEQ = os.path.expanduser('~/mp3d_seq')
OUT = f'{R}/evaluation/mp3d/pairs'
CAP, PERP = 3200, 0.15
CPUS = os.environ.get('MP3D_CPUS', '8-15,18-23')


def slam(seq, db):
    env = dict(os.environ, LD_LIBRARY_PATH=f'{SP}/build2/lib:' + os.environ.get('LD_LIBRARY_PATH', ''))
    for _ in range(2):
        with open(db[:-3] + '.log', 'w') as lg:
            subprocess.run(['timeout', '1800', 'nice', '-n', '15', 'taskset', '-c', CPUS, f'{SP}/build2/run_tum_rgbd_slam_with_line',
                            '-v', f'{SP}/orb_vocab/orb_vocab.dbow2', '-c', CFG, '-d', seq, '--no-sleep', '--auto-term',
                            '--frame-skip', '1', '-p', db], cwd=SP, env=env, stdout=lg, stderr=subprocess.STDOUT)
        if os.path.exists(db) and os.path.getsize(db) > 0:
            return True
    return False


def sub_seq(seq, i, n):
    """Time piece i of n of a rendered sequence (frames shared by relative path symlink)."""
    rows = [l for l in open(f'{seq}/rgb.txt') if not l.startswith('#')]
    gts = [l for l in open(f'{seq}/gt_tum.txt') if not l.startswith('#')]
    a, b = len(rows) * i // n, len(rows) * (i + 1) // n
    d = f'{seq}_p{i}of{n}'; os.makedirs(d, exist_ok=True)
    if not os.path.exists(f'{d}/rgb'):
        os.symlink(f'{seq}/rgb', f'{d}/rgb')
    hdr = '# color images\n# timestamp filename\n#\n'
    for f in ('rgb.txt', 'depth.txt'):
        open(f'{d}/{f}', 'w').write(hdr + ''.join(rows[a:b]))
    open(f'{d}/gt_tum.txt', 'w').write('# timestamp tx ty tz qx qy qz qw\n' + ''.join(gts[a:b]))
    return d


def ref_for(L, floor, traj):
    z = np.minimum(L[:, 2], L[:, 5]), np.maximum(L[:, 2], L[:, 5])
    keep = (z[1] > floor - 0.3) & (z[0] < floor + 3.2)
    L = L[keep]
    if len(L) > CAP:
        lo, hi = traj.min(0)[:2] - 4, traj.max(0)[:2] + 4
        mid = (L[:, :2] + L[:, 3:5]) / 2
        L = L[np.all((mid >= lo) & (mid <= hi), axis=1)]
    return L


def make_pair(db, seq, L_all, floor, name):
    from build_scannetpp_pairs_gt import validate
    from space_common import apply, gt_corr
    st, f = validate(db, f'{seq}/gt_tum.txt')
    if st != 'ok':
        return dict(name=name, status=st)
    M = f['M'].astype(float)
    if len(M) > CAP:
        return dict(name=name, status='over cap', n_lines=len(M))
    gt = np.loadtxt(f'{seq}/gt_tum.txt', comments='#')[:, 1:4]
    L = ref_for(L_all, floor, gt)
    Mt = apply(M, f['s'], f['Rm'], f['t'])
    qs, rs = [], []
    for k in range(0, len(Mt), 1000):
        q, r = gt_corr(Mt[k:k + 1000], L, perp=PERP); qs.append(q + k); rs.append(r)
    qi, ri = np.concatenate(qs).astype(int), np.concatenate(rs).astype(int)
    np.savez_compressed(f'{OUT}/{name}.npz', q1=M[:, :3], q2=M[:, 3:6], r1=L[:, :3], r2=L[:, 3:6], s_gt=f['s'], R_gt=f['Rm'], t_gt=f['t'],
                        qi=qi, ri=ri, perp=PERP, usable=True, ate=f['ate'], ate_rel=f['ate_rel'], rot_res_med=f['rot_res_med'],
                        n_kf=len(f['ts']))
    return dict(name=name, status='ok', n_lines=len(M), n_ref=len(L), gt_corr=len(qi), q_cov=len(set(qi.tolist())) / max(len(M), 1),
                ate_rel=float(f['ate_rel']), rot_res=float(f['rot_res_med']))


def do_walk(seq, L_all, floor, recs, depth=0, name=None):
    """SLAM one (piece of a) sequence; split into halves / thirds while over the cap (max 2 levels: up to 6 pieces)."""
    name = name or os.path.basename(seq)
    db = f'{seq}.db'
    if not slam(seq, db):
        recs.append(dict(name=name, status='SLAM failed')); return
    r = make_pair(db, seq, L_all, floor, name)
    os.remove(db)
    if r['status'] == 'over cap' and depth < 2:
        n = 2 if depth == 0 else 3
        for i in range(n):
            do_walk(sub_seq(seq, i, n), L_all, floor, recs, depth + 1, f'{name}_p{i}of{n}')
        return
    recs.append(r)


def house_job(args):
    house, walks, seed = args
    import render_walks as RW
    L_all = np.load(f'{R}/evaluation/mp3d/ref/{house}__crease.npz')['lines'].astype(float)
    recs = []
    for k in range(walks):
        seq = f'{SEQ}/{house}_w{k}'
        if os.path.exists(f'{OUT}/done/{house}_w{k}'):
            continue
        shutil.rmtree(seq, ignore_errors=True)
        for d in glob.glob(f'{seq}_p*'):
            shutil.rmtree(d, ignore_errors=True)
        sys.argv = ['render_walks.py', '--houses', house, '--walks', str(k + 1), '--out', SEQ, '--seed', str(seed), '--dur', '40,150', '--only_walk', str(k)]
        try:
            RW.main()
        except Exception as e:                                        # noqa: BLE001
            recs.append(dict(name=f'{house}_w{k}', status=f'render failed: {e!r}'[:200]))
        if os.path.exists(f'{seq}/gt_tum.txt'):
            floor = json.load(open(f'{seq}/walk.json'))['floor']
            walk_recs = []
            do_walk(seq, L_all, floor, walk_recs)
            recs += walk_recs
        shutil.rmtree(seq, ignore_errors=True)
        for d in glob.glob(f'{seq}_p*'):
            shutil.rmtree(d, ignore_errors=True)
        with open(f'{OUT}/funnel.jsonl', 'a') as f:
            for r in recs:
                f.write(json.dumps(dict(r, house=house)) + '\n')
        recs = []
        open(f'{OUT}/done/{house}_w{k}', 'w').close()
        print(house, k, flush=True)
    return house


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--houses', default='all'); ap.add_argument('--walks', type=int, default=24)
    ap.add_argument('--procs', type=int, default=4); ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    os.makedirs(f'{OUT}/done', exist_ok=True); os.makedirs(SEQ, exist_ok=True)
    hs = sorted(os.path.basename(p).split('__')[0] for p in glob.glob(f'{R}/evaluation/mp3d/ref/*__crease.npz')) if a.houses == 'all' else a.houses.split(',')
    with Pool(a.procs, maxtasksperchild=1) as p:
        for h in p.imap_unordered(house_job, [(h, a.walks, a.seed) for h in hs]):
            print('house done', h, flush=True)
