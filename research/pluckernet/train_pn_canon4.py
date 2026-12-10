#!/usr/bin/env python3
"""PlueckerNet on canonical T+s+R frames WITH SIGN-CANDIDATE SELECTION (2026-11-20; fork frozen, wraps train_pn.py).
Diagnosis (Semantic3D valid): the PCA frames of the two maps agree within 10 deg for 57% of pairs and are FLIPPED for 28%; the
best of map 2's 4 proper sign variants agrees for 72% (84% within 20 deg).  So:
  candidates  map 2's 4 proper sign variants of its frame (a set that depends on map 2 alone -> invariance kept)
  train       the candidate closest to consistency with the GT pose, then a random extra rotation <= --jit deg (frame jitter)
  validate    all 4 candidates; reported: SELECTED by plan confidence (sum of the top-100 entries; the invariant number, used as
              avg_inlier_ratio for checkpoint selection), ORACLE (best candidate by GT), PLAIN (the skewness frame)
    python research/pluckernet/train_pn_canon4.py --name pn_sem3d_canon4 --jit 30 --smin 1 --smax 10 --max_rot_deg 180"""
import sys
from itertools import product
from pathlib import Path
import numpy as np
import torch
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / 'third_party/PlueckerNet/evaluation'))
JIT = 30.0
if '--jit' in sys.argv:
    k = sys.argv.index('--jit'); JIT = float(sys.argv[k + 1]); del sys.argv[k:k + 2]
import train_pn as T  # noqa: E402
import pn_model  # noqa: E402
SIGNS = list(product([1.0, -1.0], [1.0, -1.0]))


def frame(P):
    m, d = P[:, :3].astype(np.float64), P[:, 3:].astype(np.float64)
    d = d / np.linalg.norm(d, axis=1, keepdims=True); p0 = np.cross(d, m)
    A = len(P) * np.eye(3) - d.T @ d
    c = np.linalg.solve(A + 1e-9 * np.trace(A) * np.eye(3), p0.sum(0))
    q = p0 - c; q -= d * (d * q).sum(1, keepdims=True); q /= max(np.sqrt((q ** 2).sum(1).mean()), 1e-12)
    w, E = np.linalg.eigh(d.T @ d); E = E[:, ::-1].copy()
    for j in range(2):
        s = np.sign(((q @ E[:, j]) ** 3).sum()); E[:, j] *= s if s != 0 else 1.0
    E[:, 2] = np.cross(E[:, 0], E[:, 1])
    return d, q, E


def variant(E, sa, sb):
    F = E.copy(); F[:, 0] *= sa; F[:, 1] *= sb; F[:, 2] = np.cross(F[:, 0], F[:, 1]); return F


def express(d, q, F, Rx=None):
    d2, q2 = d @ F, q @ F
    if Rx is not None:
        d2, q2 = d2 @ Rx.T, q2 @ Rx.T
    return pn_model.canon(np.c_[np.cross(q2, d2), d2]).astype(np.float32)


ang = lambda Rm: np.degrees(np.arccos(np.clip((np.trace(Rm) - 1) / 2, -1, 1)))
_get = T.ScaledPairs.__getitem__


def getitem(self, j):
    M, p1, p2, Rg, tg = _get(self, j)
    d1, q1, E1 = frame(p1); d2, q2, E2 = frame(p2)
    a = express(d1, q1, E1)
    if self.phase == 'train':
        Rg64 = Rg.astype(np.float64)
        F = min((variant(E2, *s) for s in SIGNS), key=lambda F: ang(F.T @ Rg64 @ E1))
        Rx = T.rand_rot(np.random, JIT) if JIT > 0 else None
        return M, a, express(d2, q2, F, Rx), Rg, tg
    return M, a, np.stack([express(d2, q2, variant(E2, *s)) for s in SIGNS]), Rg, tg   # (4,N,6); SIGNS[0] = plain


def _valid_epoch(self):
    self.model.eval(); sel, ora, pla = [], [], []
    with torch.no_grad():
        for b, (matches, p1, p2s, _, _) in enumerate(self.val_data_loader):
            if 0 < self.val_max_iter <= b:
                break
            if p1.size(1) > 3000:
                continue
            rs, conf = [], []
            for k in range(p2s.size(1)):
                prob = self.model(p1.to(self.device), p2s[:, k].to(self.device))[0]
                kk = min(100, prob.size(-1) * prob.size(-2))
                v, top = torch.topk(prob.flatten(start_dim=-2), k=kk, dim=-1)
                top = top[0].cpu(); i1, i2 = top // prob.size(-1), top % prob.size(-1)
                rs.append(float(matches[0, i1, i2].sum()) / kk * 100.0); conf.append(float(v.sum()))
            sel.append(rs[int(np.argmax(conf))]); ora.append(max(rs)); pla.append(rs[0])
    r = float(np.mean(sel))
    print(f"validation: avg_inlier_ratio {r:.2f} over {len(sel)} pairs | oracle {np.mean(ora):.2f} | plain {np.mean(pla):.2f}", flush=True)
    return {"avg_inlier_ratio": r}


T.ScaledPairs.__getitem__ = getitem
T.Trainer._valid_epoch = _valid_epoch

if __name__ == '__main__':
    print(f'canonical T+s+R frame, 4 sign candidates, train jitter {JIT} deg', flush=True)
    T.main()
