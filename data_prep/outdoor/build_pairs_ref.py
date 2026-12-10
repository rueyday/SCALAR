#!/usr/bin/env python3
"""build_pairs_ref.py -- the Oxford Spires cell with a DIFFERENT TLS reference, same pairs otherwise.

    python data_prep/outdoor/build_pairs_ref.py --ref test_data/spires/ref_v1m --out test_data/spires/pairs_v1m
    python data_prep/outdoor/build_pairs_ref.py --ref test_data/spires/ref_v1m --out test_data/spires/pairs_v1m_q30 --crop 30

Takes every pair of test_data/spires/pairs_best_cap4000_all/{spires_submap,spires_full} (the 97 usable pairs of the
2026-11-03 rebuild, every raw segment) and keeps its query map, GT Sim(3), perp and flags untouched; only r1/r2 come from
<ref>/<walk>__tls.npz (`lines` (N,6), one reference per walk) and qi/ri are recomputed with the same rule
(space_common.gt_corr). Inclusion is by GT pose only, so the reference cannot change the pair set. The current cell is
never modified.
--crop M (Ruey 2026-11-05, option 1): a SUBMAP pair's reference keeps only the segments whose midpoint lies in its own
quarter's GT trajectory box + M m -- the rule pipeline.walk_area already applies to the walk reference (M = 30), applied
per unit; full-walk pairs are unchanged. The adopted reference (Ruey 2026-11-05) is ref_v1m = pipeline.ref_tls + the stage-3 reference-only merge
(data_prep/outdoor/outdoor_refs.py arm v1m: ang 10, tol 1%, gap 2% of extent, seed linkage, median representative).
"""
import argparse, glob, json, os, sys
from multiprocessing import Pool
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import sys
import os
sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), d) for d in ('data_prep/common',)]   # repo layout 2026-11-06
from space_common import apply, gt_corr

SRC = f'{R}/test_data/spires/pairs_best_cap4000_all'
CELLS = ('spires_submap', 'spires_full')


def build(task):
    f, ref, out, crop = task
    cell, pid = f.split('/')[-2], os.path.basename(f)[:-4]
    rf = f"{ref}/{pid.split('__')[0]}__tls.npz"
    if not os.path.exists(rf):
        return dict(cell=cell, pid=pid, status='no reference')
    g = dict(np.load(f, allow_pickle=True))
    L = np.load(rf)['lines'].astype(float)
    n_walk = len(L)
    if crop and '__q' in pid:
        tr = np.loadtxt(f"{R}/test_data/spires/seq/{pid}/gt_tum.txt")[:, 1:4]
        mid = (L[:, :3] + L[:, 3:6]) / 2
        L = L[np.all((mid > tr.min(0) - crop) & (mid < tr.max(0) + crop), axis=1)]
    Mt = apply(np.c_[g['q1'], g['q2']].astype(float), float(g['s_gt']), np.asarray(g['R_gt']),
               np.asarray(g['t_gt']).reshape(3))
    qs, rs = [], []
    for k in range(0, len(Mt), 256):
        q, r = gt_corr(Mt[k:k + 256], L, perp=float(g['perp']))
        qs.append(q + k); rs.append(r)
    g.update(r1=L[:, :3], r2=L[:, 3:6], qi=np.concatenate(qs).astype(int), ri=np.concatenate(rs).astype(int))
    np.savez_compressed(f'{out}/{cell}/{pid}.npz', **g)
    return dict(cell=cell, pid=pid, status='ok', usable=bool(g['usable']), n_ref=len(L), n_walk=n_walk, gt_corr=len(g['qi']))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ref', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--procs', type=int, default=4)
    ap.add_argument('--crop', type=float, default=0.0, help='submap reference = quarter trajectory box + CROP m (0: walk)')
    a = ap.parse_args()
    ref, out = os.path.abspath(a.ref), os.path.abspath(a.out)
    assert not os.path.realpath(out).startswith(os.path.realpath(SRC)), 'never overwrite the current cell'
    for c in CELLS:
        os.makedirs(f'{out}/{c}', exist_ok=True)
    tasks = [(f, ref, out, a.crop) for c in CELLS for f in sorted(glob.glob(f'{SRC}/{c}/*.npz'))]
    with Pool(a.procs) as p:
        recs = p.map(build, tasks)
    with open(f'{out}_build.jsonl', 'w') as fh:
        for r in recs:
            fh.write(json.dumps(r) + '\n')
    for c in CELLS:
        ok = [r for r in recs if r['cell'] == c and r['status'] == 'ok']
        print(f"{c}: {len(ok)} built ({sum(r['usable'] for r in ok)} usable), median ref lines "
              f"{np.median([r['n_ref'] for r in ok]):.0f}, median GT corr {np.median([r['gt_corr'] for r in ok]):.0f}; "
              f"missing {[r['pid'] for r in recs if r['cell'] == c and r['status'] != 'ok']}")


if __name__ == '__main__':
    main()
