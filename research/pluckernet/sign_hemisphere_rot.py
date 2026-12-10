#!/usr/bin/env python3
"""Does the hemisphere sign canon keep matched lines sign-consistent when the relative rotation grows past 90 deg?
Semantic3D pairs as stored (no new pairs).  For each pair the GT rotation R (axis k, angle th) is replaced by the same axis at
c*th (c = 1, 2): cloud 2's directions are rotated by R_k(c*th) R^T, so the pair's relative rotation becomes R_k(c*th).
Then both clouds go through a hemisphere canon (paper: d_x > 0; ours: largest |component| > 0), and a GT match (i, j) is
sign-consistent when (R_new d1_i) . d2_j > 0 after the canon.  Directions only (signs do not depend on moments).
    python research/pluckernet/sign_hemisphere_rot.py"""
import pickle, sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as Rot
D = Path(__file__).resolve().parents[2] / 'third_party/PlueckerNet/dataset'


def canon_x(d):
    s = np.sign(d[:, 0]); s[s == 0] = 1; return d * s[:, None]


def canon_max(d):
    a = np.abs(d).argmax(1); s = np.sign(d[np.arange(len(d)), a]); s[s == 0] = 1; return d * s[:, None]


def run(split):
    L = {k: pickle.load(open(D / f'semantic3D_{split}/{k}.pkl', 'rb'), encoding='latin1') for k in ('matches', 'plucker1', 'plucker2', 'R_gt')}
    n = len(L['R_gt'])
    # convention: which way does R_gt map?  pick the one that aligns matched directions
    unit = lambda v: v / np.linalg.norm(v, axis=1, keepdims=True)
    agree = {True: [], False: []}
    for i in range(n):
        m = np.asarray(L['matches'][i]).astype(int); d1 = unit(L['plucker1'][i][m[0], 3:]); d2 = unit(L['plucker2'][i][m[1], 3:]); R = L['R_gt'][i]
        agree[True].append(np.abs(np.sum((d1 @ R.T) * d2, 1)).mean()); agree[False].append(np.abs(np.sum((d2 @ R.T) * d1, 1)).mean())
    fwd = np.mean(agree[True]) >= np.mean(agree[False])
    print(f'{split}: {n} pairs; R_gt maps cloud {"1->2" if fwd else "2->1"} (mean |cos| {np.mean(agree[fwd]):.4f} vs {np.mean(agree[not fwd]):.4f})')
    out = {}
    for c in (1, 1.5, 2):
        rows = []
        for i in range(n):
            m = np.asarray(L['matches'][i]).astype(int)
            d1 = unit(L['plucker1'][i][:, 3:].astype(float)); d2 = unit(L['plucker2'][i][:, 3:].astype(float))
            R = L['R_gt'][i] if fwd else L['R_gt'][i].T                     # R: cloud 1 -> cloud 2
            rv = Rot.from_matrix(R).as_rotvec(); th = np.linalg.norm(rv)
            Rn = Rot.from_rotvec(rv * c).as_matrix()                           # same axis, c x angle
            d2n = d2 @ (Rn @ R.T).T                                            # cloud 2 re-posed: relative rotation now Rn
            r = [np.degrees(th * c)]
            for f in (lambda x: x, canon_x, canon_max):                        # stored signs, paper canon, our canon
                a, b = f(d1), f(d2n)
                r.append(100 * np.mean(np.sum((a[m[0]] @ Rn.T) * b[m[1]], 1) > 0))
            rows.append(r)
        A = np.array(rows); out[c] = A
        print(f'  rotation x{c}: angle min/med/max {A[:,0].min():.0f}/{np.median(A[:,0]):.0f}/{A[:,0].max():.0f} deg | '
              f'GT matches sign-consistent (mean over pairs): stored {A[:,1].mean():.1f}%  hemisphere d_x>0 {A[:,2].mean():.1f}%  largest-comp {A[:,3].mean():.1f}%')
        bins = [0, 45, 90, 135, 180.1]
        for lo, hi in zip(bins[:-1], bins[1:]):
            s = (A[:, 0] >= lo) & (A[:, 0] < hi)
            if s.any():
                print(f'     {lo:3.0f}-{min(hi,180):3.0f} deg: {s.sum():4d} pairs  d_x>0 {A[s,2].mean():5.1f}% (min {A[s,2].min():5.1f})  largest {A[s,3].mean():5.1f}% (min {A[s,3].min():5.1f})')
    return out


if __name__ == '__main__':
    res = {s: run(s) for s in ('valid', 'train')}
    np.savez(Path(__file__).resolve().parents[2] / 'evaluation/pluckernet/sign_hemisphere_rot.npz', **{f'{s}_x{c}': res[s][c] for s in res for c in res[s]})
