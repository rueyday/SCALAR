#!/usr/bin/env python3
"""SE(3) PlueckerNet WITHOUT the shared-origin assumption (Ruey 2026-12-03: "train an SE(3) pluckernet without the close aligned
assumption, so align them based on Midpoint (assume we don't know how well they are)").  Wraps the frozen fork's
third_party/PlueckerNet/evaluation/train_pn.py.  Every map, train and valid, is translated so that ITS OWN centre is the origin:
centre = least-squares point closest to all of the map's lines (Semantic3D stores infinite Plücker lines, no segment endpoints, so
this is the midpoint analogue; it is translation-equivariant, unlike the mean foot point).  No scale normalisation, no rotation
frame: the two maps share no origin any more, and their relative rotation is whatever the data + augmentation give.  Then the
usual hemisphere sign canon (train_pn.py --canon 1).
    arm A (their rotations only):   --smin 1 --smax 1 --max_rot_deg 0
    arm B (no rotation prior):      --smin 1 --smax 1 --max_rot_deg 180
"""
import sys
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / 'third_party/PlueckerNet/evaluation'))
import train_pn as T  # noqa: E402
import pn_model  # noqa: E402


def centre(P):
    m, d = P[:, :3].astype(np.float64), P[:, 3:].astype(np.float64)
    d = d / np.linalg.norm(d, axis=1, keepdims=True)
    p0 = np.cross(d, m)                                           # foot from the stored origin
    A = len(P) * np.eye(3) - d.T @ d
    c = np.linalg.solve(A + 1e-9 * np.trace(A) * np.eye(3), p0.sum(0))
    return pn_model.canon(np.c_[np.cross(p0 - c, d), d]).astype(np.float32)   # moment about the map's own centre


_get = T.ScaledPairs.__getitem__
def getitem(self, j):
    M, p1, p2, Rg, tg = _get(self, j)
    return M, centre(p1), centre(p2), Rg, tg
T.ScaledPairs.__getitem__ = getitem

if __name__ == '__main__':
    print('per-map centring (LS centre), SE(3)', flush=True)
    T.main()
