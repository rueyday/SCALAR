#!/usr/bin/env python3
"""Centred SE(3) PlueckerNet with the PAPER's sign rule (Ruey 2026-12-03: "apply their rules ... hemisphere, largest-component
rule ... retrain on top of the centering idea").  = train_pn_centre.py (each map about its own LS centre) but the hemisphere is the
paper's Sec. 3.1 rule, d_x > 0, instead of pn_model.canon's largest-|component| rule (the latter arm = pn_sem3d_se3_centre).
Sign-only, so it overrides train_pn's --canon 1 output exactly."""
import sys
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / 'third_party/PlueckerNet/evaluation'))
import train_pn as T  # noqa: E402


def centre_x(P):
    m, d = P[:, :3].astype(np.float64), P[:, 3:].astype(np.float64)
    d = d / np.linalg.norm(d, axis=1, keepdims=True)
    p0 = np.cross(d, m)
    A = len(P) * np.eye(3) - d.T @ d
    c = np.linalg.solve(A + 1e-9 * np.trace(A) * np.eye(3), p0.sum(0))
    q = np.c_[np.cross(p0 - c, d), d]
    s = np.sign(q[:, 3]); s[s == 0] = 1
    return (q * s[:, None]).astype(np.float32)


_get = T.ScaledPairs.__getitem__
def getitem(self, j):
    M, p1, p2, Rg, tg = _get(self, j)
    return M, centre_x(p1), centre_x(p2), Rg, tg
T.ScaledPairs.__getitem__ = getitem

if __name__ == '__main__':
    print('per-map centring (LS centre) + paper hemisphere d_x > 0, SE(3)', flush=True)
    T.main()
