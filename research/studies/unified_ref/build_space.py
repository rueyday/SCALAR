#!/usr/bin/env python3
"""Space pairs (cad / flash_same / flash_cross) with a different reference; queries, GT poses and perp untouched, qi/ri
recomputed (space_common.gt_corr).  Reference item: cad -> <model>, flash -> <model>__<reference pass> (pid X__to__Y -> Y).
Only usable pairs whose query map passes MAP_GATE 0.3.  --ref copy = the current reference (control).
    python build_space.py --cad DIR|copy --flash DIR|copy --out DIR
"""
import argparse, glob, json, os, shutil, sys
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np
from multiprocessing import Pool
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, f'{R}/data_prep/common')
from space_common import apply, gt_corr
SRC = f'{R}/test_data/space/pairs_best_cap4000_all'
Q = json.load(open(f'{R}/test_data/query_map_quality.json'))['space']


def build(t):
    f, cell, ref, out = t
    pid = os.path.basename(f)[:-4]; parts = pid.split('__')
    if ref == 'copy':
        shutil.copy(f, f'{out}/{cell}/{pid}.npz'); g = np.load(f); return dict(cell=cell, pid=pid, n_ref=len(g['r1']), gt=len(g['qi']))
    item = parts[0] if cell == 'cad' else f'{parts[0]}__{parts[-1]}'
    rf = f'{ref}/{item}.npz'
    if not os.path.exists(rf):
        return dict(cell=cell, pid=pid, status='no reference')
    g = dict(np.load(f, allow_pickle=True)); L = np.load(rf)['lines'].astype(float)
    if len(L) < 3:
        return dict(cell=cell, pid=pid, status='empty reference')
    Mt = apply(np.c_[g['q1'], g['q2']].astype(float), float(g['s_gt']), np.asarray(g['R_gt']), np.asarray(g['t_gt']).reshape(3))
    q, r = gt_corr(Mt, L, perp=float(g['perp']))
    g.update(r1=L[:, :3], r2=L[:, 3:6], qi=np.asarray(q, int), ri=np.asarray(r, int))
    np.savez_compressed(f'{out}/{cell}/{pid}.npz', **g)
    return dict(cell=cell, pid=pid, n_ref=len(L), gt=len(g['qi']))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cad', required=True); ap.add_argument('--flash', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--procs', type=int, default=6)
    a = ap.parse_args()
    tasks = []
    for cell in ('cad', 'flash_same', 'flash_cross'):
        os.makedirs(f'{a.out}/{cell}', exist_ok=True)
        for f in sorted(glob.glob(f'{SRC}/{cell}/*.npz')):
            pid = os.path.basename(f)[:-4]
            if bool(np.load(f)['usable']) and Q['__'.join(pid.split('__')[:2])] >= 0.3:
                tasks.append((f, cell, a.cad if cell == 'cad' else a.flash, a.out))
    with Pool(a.procs) as p:
        res = p.map(build, tasks)
    json.dump(res, open(f'{a.out}/build.json', 'w'))
    for cell in ('cad', 'flash_same', 'flash_cross'):
        ok = [r for r in res if r['cell'] == cell and 'gt' in r]
        print(f'{cell:12s} {len(ok)} pairs, ref median {np.median([r["n_ref"] for r in ok]):.0f}, GT median '
              f'{np.median([r["gt"] for r in ok]):.0f}, >= 3 GT {sum(r["gt"] >= 3 for r in ok)}  (missing {sum("gt" not in r for r in res if r["cell"] == cell)})')


if __name__ == '__main__':
    main()
