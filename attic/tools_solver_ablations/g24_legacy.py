"""Legacy G(2,4) primitives removed from lib/sim3_solver.py when PROP scoring
became the only shipped mode (2026-08-19): the 3-rung LADDER counter, the
per-pair cosine helper, and the Cauchy-FD manifold refine. Kept ONLY for the
experiment harness (eval_sim3_table / ransac_hypogen / signsearch /
gralt_solver ablation rows) — the shipped solver uses none of these.
Verbatim copies of the removed lib code."""
import numpy as np
import sys
sys.path.insert(0, 'third_party/ScalePluckerNet')
from lib.sim3_solver import _yz_np, _s2_np

def _g24_count_batch(dq, mq, dr, mr, Rs, ts, ss, cost):
    """LEGACY primitive (pre-2026-08-19 ladder counting) kept for the
    experiment harness; the shipped scorer is _score_prop."""
    Yr = _yz_np(np.cross(mr.T, dr.T), dr.T)
    out = np.empty(len(Rs))
    for lo in range(0, len(Rs), 1024):
        Rc, tc, sc = Rs[lo:lo + 1024], ts[lo:lo + 1024], ss[lo:lo + 1024]
        d_t = np.einsum('hij,jn->hin', Rc, dq)
        m_t = sc[:, None, None] * np.einsum('hij,jn->hin', Rc, mq) \
            + np.cross(tc[:, :, None], d_t, axis=1)
        Yq = _yz_np(np.transpose(np.cross(m_t, d_t, axis=1), (0, 2, 1)),
                    np.transpose(d_t, (0, 2, 1)))
        cs = _s2_np(np.einsum('hkai,kaj->hkij', Yq, Yr))
        out[lo:lo + 1024] = (cs[:, :, None] > cost[None, None, :]).sum(1).sum(1)
    return out

def _g24_cos_all(plq, plr, R, t, s):
    mq, dq, mr, dr = plq[:3], plq[3:], plr[:3], plr[3:]
    d_t = R @ dq; m_t = s * (R @ mq) + np.cross(t[None, :], d_t.T).T
    Yq = _yz_np(np.cross(m_t.T, d_t.T), d_t.T)
    Yr = _yz_np(np.cross(mr.T, dr.T), dr.T)
    return _s2_np(np.einsum('nak,nal->nkl', Yq, Yr))

def _expm_so3(w):
    th = np.linalg.norm(w)
    if th < 1e-12:
        return np.eye(3)
    k = w / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K

def _refine_g24(plq, plr, idx, R, t, s, rb, n_iter=200, tol=1e-4):
    """Cauchy-robust joint (R,t,s) ascent of the G(2,4) agreement over the
    strict inlier pool (finite differences + backtracking). Essential in
    high-noise regimes; the plain/IRLS alternation refine is within ~1 pair
    but this keeps the edge (measured 2026-08-18)."""
    mq, dq, mr, dr = plq[:3, idx], plq[3:, idx], plr[:3, idx], plr[3:, idx]
    Yr = _yz_np(np.cross(mr.T, dr.T), dr.T)

    def g(R, t, s):
        d_t = R @ dq; m_t = s * (R @ mq) + np.cross(t[None, :], d_t.T).T
        Yq = _yz_np(np.cross(m_t.T, d_t.T), d_t.T)
        M = np.einsum('nak,nal->nkl', Yq, Yr)
        th = np.arccos(np.clip(_s2_np(M), -1, 1))
        return ((M ** 2).sum((1, 2)) / (1 + (th / rb) ** 2)).sum()

    eps = 1e-4; step = .05; cur = g(R, t, s)
    for _ in range(n_iter):
        gr = np.zeros(7)
        for k in range(3):
            w = np.zeros(3); w[k] = eps
            gr[k] = (g(_expm_so3(w) @ R, t, s) - g(_expm_so3(-w) @ R, t, s)) / (2 * eps)
        for k in range(3):
            e = np.zeros(3); e[k] = eps
            gr[3 + k] = (g(R, t + e, s) - g(R, t - e, s)) / (2 * eps)
        gr[6] = (g(R, t, s * np.exp(eps)) - g(R, t, s * np.exp(-eps))) / (2 * eps)
        if np.linalg.norm(gr) < 1e-9:
            break
        for _bt in range(20):
            Rn = _expm_so3(step * gr[:3]) @ R
            tn = t + step * gr[3:6]; sn = s * np.exp(step * gr[6])
            v = g(Rn, tn, sn)
            if v > cur:
                gain = v - cur; R, t, s, cur = Rn, tn, sn, v; step *= 1.3
                if gain < tol * max(cur, 1e-9):
                    return R, np.asarray(t), s
                break
            step *= .5
        else:
            break
    return R, np.asarray(t), s

