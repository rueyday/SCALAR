#!/usr/bin/env python3
"""PlueckerNet on a PAIR-LEVEL INVARIANT FRAME (2026-11-20; fork frozen, wraps train_pn.py).
Both maps in T+s coordinates (LS centre, RMS radius); map 2 rotated into map 1's coordinates by the kernel-correlation estimate
(evaluation/frame_study/kc_precompute.py: sign-invariant line-kernel correlation, 5000-rotation grid + PCA sign candidates + local
refinement; 88% of valid pairs within 5 deg of GT, median 0.9); then both into map 1's PCA frame.  Invariant to an independent
Sim(3) of each map and to per-line signs, up to the search resolution (refined to ~1 deg).  Train: + random <= --jit deg on map 2.
Run with --smin 1 --smax 1 --max_rot_deg 0 (augmentation is a no-op for an invariant pipeline; the estimate is per stored pair)."""
import sys
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / 'third_party/PlueckerNet/evaluation'))
JIT = 3.0
if '--jit' in sys.argv:
    k = sys.argv.index('--jit'); JIT = float(sys.argv[k + 1]); del sys.argv[k:k + 2]
import train_pn as T  # noqa: E402
import pn_model  # noqa: E402
KC = {s: np.load(R / f'evaluation/frame_study/kc_{s}.npz')['R'] for s in ('train', 'valid')}


def ts(P):
    m, dd = P[:, :3].astype(np.float64), P[:, 3:].astype(np.float64); dd /= np.linalg.norm(dd, axis=1, keepdims=True)
    p0 = np.cross(dd, m); A = len(P) * np.eye(3) - dd.T @ dd
    c = np.linalg.solve(A + 1e-9 * np.trace(A) * np.eye(3), p0.sum(0)); q = p0 - c; q -= dd * (dd * q).sum(1, keepdims=True)
    return dd, q / np.sqrt((q ** 2).sum(1).mean())


def pca(dd, q):
    w, E = np.linalg.eigh(dd.T @ dd); E = E[:, ::-1].copy()
    for j in range(2):
        s = np.sign(((q @ E[:, j]) ** 3).sum()); E[:, j] *= s or 1
    E[:, 2] = np.cross(E[:, 0], E[:, 1]); return E


plk = lambda d, q: pn_model.canon(np.c_[np.cross(q, d), d]).astype(np.float32)
_get = T.ScaledPairs.__getitem__


def getitem(self, j):
    M, p1, p2, Rg, tg = _get(self, j)
    i = j % self.n; Rk = KC[self.phase][i]
    d1, q1 = ts(p1); d2, q2 = ts(p2); E1 = pca(d1, q1)
    d2, q2 = d2 @ Rk.T, q2 @ Rk.T                                   # map 2 -> map 1 coordinates (kernel-correlation estimate)
    if self.phase == 'train' and JIT > 0:
        Rx = T.rand_rot(np.random, JIT); d2, q2 = d2 @ Rx.T, q2 @ Rx.T
    return M, plk(d1 @ E1, q1 @ E1), plk(d2 @ E1, q2 @ E1), Rg, tg


T.ScaledPairs.__getitem__ = getitem
if __name__ == '__main__':
    print(f'pair-level kernel-correlation frame, train jitter {JIT} deg', flush=True)
    T.main()
