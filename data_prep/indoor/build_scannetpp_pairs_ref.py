#!/usr/bin/env python3
"""build_scannetpp_pairs_ref.py -- the ScanNet++ cell with a DIFFERENT laser reference, same pairs otherwise.

    python data_prep/indoor/build_scannetpp_pairs_ref.py --ref evaluation/lidar_maps_scannetpp_render --out evaluation/pairs_gt/scannetpp_render

Takes every pair of evaluation/pairs_gt/scannetpp (the 948 GT-pose-valid pairs, build_scannetpp_pairs_gt.py) and keeps
its query map, GT Sim(3) and metadata untouched; only r1/r2 come from <ref>/<scene>.npz (`lines` (N,6)) and the GT
correspondences qi/ri are recomputed on them with the same rule (space_common.gt_corr, perp 0.15). Inclusion is by GT
pose only, so the reference change cannot change the pair set. A scene whose new reference is missing is reported, not
written. The current cell is never modified.
"""
import argparse, glob, json, os, sys
from multiprocessing import Pool
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np
import sys
import os
sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), d) for d in ('data_prep/common',)]   # repo layout 2026-11-06
from space_common import apply, gt_corr

R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = f'{R}/evaluation/pairs_gt/scannetpp'


def build(task):
    f, ref, out = task
    sc = os.path.basename(f)[:-4]
    rf = f'{ref}/{sc}.npz'
    if not os.path.exists(rf):
        return dict(scene=sc, status='no reference')
    g = dict(np.load(f, allow_pickle=True))
    L = np.load(rf)['lines'].astype(float)
    M = np.c_[g['q1'], g['q2']].astype(float)
    Mt = apply(M, float(g['s_gt']), np.asarray(g['R_gt']), np.asarray(g['t_gt']).reshape(3))
    qs, rs = [], []
    for k in range(0, len(Mt), 1000):                       # blocked as in build_scannetpp_pairs_gt
        q, r = gt_corr(Mt[k:k + 1000], L, perp=float(g['perp']))
        qs.append(q + k); rs.append(r)
    g.update(r1=L[:, :3], r2=L[:, 3:6], qi=np.concatenate(qs).astype(int), ri=np.concatenate(rs).astype(int))
    np.savez_compressed(f'{out}/{sc}.npz', **g)
    return dict(scene=sc, status='ok', n_ref=len(L), gt_corr=len(g['qi']))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ref', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--procs', type=int, default=4)
    a = ap.parse_args()
    ref, out = os.path.abspath(a.ref), os.path.abspath(a.out)
    assert os.path.realpath(out) != os.path.realpath(SRC), 'never overwrite the current cell'
    os.makedirs(out, exist_ok=True)
    with Pool(a.procs) as p:
        recs = p.map(build, [(f, ref, out) for f in sorted(glob.glob(f'{SRC}/*.npz'))], chunksize=4)
    with open(f'{out}_build.jsonl', 'w') as fh:
        for r in recs:
            fh.write(json.dumps(r) + '\n')
    from collections import Counter
    ok = [r for r in recs if r['status'] == 'ok']
    print(f'{len(recs)} pairs:', dict(Counter(r['status'] for r in recs)),
          'median ref lines', np.median([r['n_ref'] for r in ok]) if ok else '-',
          'median GT corr', np.median([r['gt_corr'] for r in ok]) if ok else '-')


if __name__ == '__main__':
    main()
