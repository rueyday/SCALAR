#!/usr/bin/env python3
"""Centred SE(3) PlueckerNet with each pair's GT rotation SCALED (Ruey 2026-12-03: "scale the rotation to over 90 so like 1.5 make
it up to 120").  No new pairs: for pair i with GT rotation R (cloud 1 -> cloud 2, axis k, angle th), cloud 2 is re-posed by
Q = R_k(c th) R^T, so the pair's relative rotation becomes R_k(c th) (c = PN_ROT_SCALE; Semantic3D train 2-82 deg -> 3-123 at 1.5).
Train AND valid.  Then each map about its own LS centre (train_pn_centre.py) and a hemisphere sign rule on both maps
(PN_SIGN_RULE = largest: pn_model.canon, largest |component| > 0; x: the paper's Sec. 3.1 rule, d_x > 0).
Run with train_pn's flags --smin 1 --smax 1 --max_rot_deg 0 --canon 1 (the rule here overrides the canon: sign-only)."""
import os
import sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as Rot
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / 'third_party/PlueckerNet/evaluation'))
import train_pn as T  # noqa: E402
import pn_model  # noqa: E402

C = float(os.environ.get('PN_ROT_SCALE', '1.5'))
RULE = os.environ.get('PN_SIGN_RULE', 'largest')


def rule(q):
    if RULE == 'largest':
        return pn_model.canon(q)
    s = np.sign(q[:, 3]); s[s == 0] = 1
    return q * s[:, None]


def centre(P):
    m, d = P[:, :3].astype(np.float64), P[:, 3:].astype(np.float64)
    d = d / np.linalg.norm(d, axis=1, keepdims=True)
    p0 = np.cross(d, m)
    A = len(P) * np.eye(3) - d.T @ d
    c = np.linalg.solve(A + 1e-9 * np.trace(A) * np.eye(3), p0.sum(0))
    return rule(np.c_[np.cross(p0 - c, d), d]).astype(np.float32)


_get = T.ScaledPairs.__getitem__
def getitem(self, j):
    M, p1, p2, Rg, tg = _get(self, j)
    Rg = Rg.astype(np.float64)
    Rn = Rot.from_rotvec(Rot.from_matrix(Rg).as_rotvec() * C).as_matrix()
    Q = Rn @ Rg.T                                                     # whole-map rotation of cloud 2 about its origin
    p2 = np.c_[p2[:, :3].astype(np.float64) @ Q.T, p2[:, 3:].astype(np.float64) @ Q.T]
    return M, centre(p1), centre(p2), Rn.astype(np.float32), (Q @ tg.astype(np.float64)).astype(np.float32)
T.ScaledPairs.__getitem__ = getitem

if __name__ == '__main__':
    print(f'per-map centring + rotation x{C} + sign rule {RULE}, SE(3)', flush=True)
    T.main()
