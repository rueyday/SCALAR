#!/usr/bin/env python3
"""PlueckerNet on CANONICALIZED maps (2026-11-20, closing the Semantic3D gap invariantly; the fork stays frozen -- this wraps
third_party/PlueckerNet/evaluation/train_pn.py).  Every map, train and valid, is re-expressed in its own frame before the network:
  T+s  : origin = least-squares centre of its lines, unit = RMS foot radius  -> exactly translation + scale invariant
  +R   : axes = eigenvectors of sum d d^T (descending), each sign = sign of the third moment of the feet along it, e3 = e1 x e2
         -> exactly Sim(3)-invariant (up to degenerate / symmetric maps)
    python research/pluckernet/train_pn_canon.py --canon_frame Ts  --name pn_sem3d_canonTs  --smin 1 --smax 1 --max_rot_deg 0
    python research/pluckernet/train_pn_canon.py --canon_frame TsR --name pn_sem3d_canonTsR --smin 1 --smax 10 --max_rot_deg 180
(other flags = train_pn.py's).  Then the usual hemisphere sign canon."""
import sys
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / 'third_party/PlueckerNet/evaluation'))
FRAME = 'Ts'
if '--canon_frame' in sys.argv:
    k = sys.argv.index('--canon_frame'); FRAME = sys.argv[k + 1]; del sys.argv[k:k + 2]
import train_pn as T  # noqa: E402
import pn_model  # noqa: E402


def canon_frame(P, frame):
    m, d = P[:, :3].astype(np.float64), P[:, 3:].astype(np.float64)
    d = d / np.linalg.norm(d, axis=1, keepdims=True)
    p0 = np.cross(d, m)                                           # foot from the original origin
    A = len(P) * np.eye(3) - d.T @ d
    c = np.linalg.solve(A + 1e-9 * np.trace(A) * np.eye(3), p0.sum(0))
    q = p0 - c; q -= d * (d * q).sum(1, keepdims=True)
    q /= max(np.sqrt((q ** 2).sum(1).mean()), 1e-12)
    if 'R' in frame:
        w, E = np.linalg.eigh(d.T @ d); E = E[:, ::-1]
        for j in range(2):
            s = np.sign(((q @ E[:, j]) ** 3).sum()); E[:, j] *= s if s != 0 else 1.0
        E[:, 2] = np.cross(E[:, 0], E[:, 1])
        d, q = d @ E, q @ E
    return pn_model.canon(np.c_[np.cross(q, d), d]).astype(np.float32)


_get = T.ScaledPairs.__getitem__
def getitem(self, j):
    M, p1, p2, Rg, tg = _get(self, j)
    return M, canon_frame(p1, FRAME), canon_frame(p2, FRAME), Rg, tg
T.ScaledPairs.__getitem__ = getitem

if __name__ == '__main__':
    print(f'canonical frame {FRAME}', flush=True)
    T.main()
