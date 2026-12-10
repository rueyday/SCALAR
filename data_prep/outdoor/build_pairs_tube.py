#!/usr/bin/env python3
"""build_pairs_tube.py -- Spires submap reference = a corridor around the walk (Ruey 2026-11-07: "reduce the reference line count
while making sure there's at least some gt for matching").

    python data_prep/outdoor/build_pairs_tube.py --src test_data/spires/pairs_v1m_q30 --out test_data/spires/pairs_v1m_tube15

Keeps reference segments whose midpoint lies within R metres (horizontal, XY) of the unit's GT camera trajectory
(seq/<name>/gt_tum.txt, camera -> TLS), R = the largest of RADII that leaves <= --budget lines (else the smallest).  Same
prior as the q30 box crop (GT trajectory + margin), only tighter.  Why: GT-matched reference lines lie a median 4.4 m from
the walk vs 13.5 m for all reference lines; on the 77 submaps the corridor keeps 96% of GT (median) with every reference
<= 3200 lines (57 at 15 m).  qi/ri are remapped (no GT is recomputed).  spires_submap only (spires_full dropped).
"""
import argparse, glob, os, shutil
import numpy as np
from scipy.spatial import cKDTree
R0 = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SEQ = f'{R0}/test_data/spires/seq'
RADII = (15, 12, 10, 8, 6, 5, 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--budget', type=int, default=3200)
    a = ap.parse_args()
    src = a.src if os.path.isabs(a.src) else f'{R0}/{a.src}'
    out = a.out if os.path.isabs(a.out) else f'{R0}/{a.out}'
    os.makedirs(f'{out}/spires_submap', exist_ok=True)
    for f in sorted(glob.glob(f'{src}/spires_submap/*.npz')):
        n = os.path.basename(f)[:-4]
        g = dict(np.load(f, allow_pickle=True))
        T = np.loadtxt(f'{SEQ}/{n}/gt_tum.txt')[:, 1:3]
        mid = (g['r1'] + g['r2']) / 2
        d = cKDTree(T).query(mid[:, :2])[0]
        for rad in RADII:
            keep = d < rad
            if keep.sum() <= a.budget:
                break
        new = -np.ones(len(keep), int); new[keep] = np.arange(keep.sum())
        k = keep[g['ri']]
        n0 = len(g['r1'])
        g.update(r1=g['r1'][keep], r2=g['r2'][keep], qi=g['qi'][k], ri=new[g['ri'][k]], tube_r=rad,
                 usable=bool(g['usable']) and keep.sum() >= 8)
        np.savez_compressed(f'{out}/spires_submap/{n}.npz', **g)
        print(f'{n:42s} r={rad:2d} ref {n0:6d} -> {keep.sum():5d}  GT {len(k):4d} -> {k.sum():4d}')


if __name__ == '__main__':
    main()
