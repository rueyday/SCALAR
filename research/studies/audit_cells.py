#!/usr/bin/env python3
"""audit_cells.py -- how many pairs actually clear the GT-correspondence minimum?

A scene that produced a map is NOT yet a benchmark pair. The rule applied here is
the one already in `baseline_tables.build_pairs`: transform the query lines by the
GT Sim(3), match to the nearest reference line within the cell's perpendicular
gate (0.15 m ScanNet++, 5 m KITTI -- an ABSOLUTE distance, so it must track scene
size), and require >= MIN correspondences. Anything short is dropped, because a
pair with 3 correspondences measures noise, not registration.

Prints the per-cell counts before and after the rule, and lists what was dropped
and why, so the benchmark's growth is auditable rather than asserted.
"""
import os, sys, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'third_party/ScalePluckerNet'))
import numpy as np
MIN = int(os.environ.get('MIN_CORR', 12))

import glob
import sys
sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), d) for d in ('data_prep/common',)]   # repo layout 2026-11-06
from space_common import gt_corr
from splp_cells import splp_pairs
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def kitti_npz(pat):
    for f in sorted(glob.glob(pat)):
        g = np.load(f)
        yield (os.path.basename(f)[:-4],
               np.hstack([g['q1'], g['q2']]).astype(float),
               np.hstack([g['r1'], g['r2']]).astype(float),
               float(g['s_gt']), np.asarray(g['R_gt']),
               np.asarray(g['t_gt']).reshape(3))


def main():
    cand = []
    for cell, pid, M, L, sg, Rg, tg, _ in splp_pairs('scannetpp', cap=1500):
        cand.append(('ScanNet++', pid, M, L, sg, Rg, tg, 0.15))
    for pid, M, L, sg, Rg, tg in kitti_npz(f'{R}/test_data/kitti/gt_corr/*_mono_best.npz'):
        cand.append(('KITTI full', pid, M, L, sg, Rg, tg, 5.0))
    for pid, M, L, sg, Rg, tg in kitti_npz(f'{R}/test_data/kitti/submap_gt_corr/*_Q*.npz'):
        cand.append(('KITTI submap', pid, M, L, sg, Rg, tg, 5.0))

    tot, kept = collections.Counter(), collections.Counter()
    ncorr = collections.defaultdict(list)
    dropped = []
    for cell, pid, M, L, sg, Rg, tg, perp in cand:
        tot[cell] += 1
        Mt = np.hstack([sg * (Rg @ M[:, :3].T).T + tg,
                        sg * (Rg @ M[:, 3:6].T).T + tg])
        qi, _ = gt_corr(Mt, L, perp=perp)
        if len(qi) >= MIN:
            kept[cell] += 1
            ncorr[cell].append(len(qi))
        else:
            dropped.append((cell, pid, len(qi)))

    print(f'\n=== GT-correspondence audit (minimum {MIN}) ===')
    for cell in ['ScanNet++', 'KITTI full', 'KITTI submap']:
        v = ncorr[cell]
        med = int(np.median(v)) if v else 0
        print(f'  {cell:<14} candidates {tot[cell]:4d}  KEPT {kept[cell]:4d}  '
              f'median corr {med}')
    if dropped:
        print(f'\n  dropped {len(dropped)} (below {MIN} correspondences):')
        for cell, pid, n in dropped[:40]:
            print(f'    {cell:<14} {pid:<14} {n}')
        if len(dropped) > 40:
            print(f'    ... and {len(dropped)-40} more')
    print(f'\n  TOTAL usable pairs: {sum(kept.values())}  (was 48)')


if __name__ == '__main__':
    main()
