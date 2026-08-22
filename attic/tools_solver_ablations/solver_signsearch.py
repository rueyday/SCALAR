"""solve_sim3_unified_ss — sign-SEARCH variant of the shipped unified solver.

The shipped solver canonicalizes Plucker signs per line by max-|component|
hemisphere in each map's own frame. That canon's cross-map agreement decays
from ~90% at 20 deg relative rotation to ~36% at 180 deg (coordinate-frame
dependent), so under large relative rotations (scrambled submaps, frame-
agnostic use) 3-line samples are almost never sign-consistent and flip-
consistent wrong triples win the G(2,4) consensus (the measured ~176 deg
flip-lock). Here each triple instead SEARCHES the 4 sign combos of lines
2..3 relative to line 1 (joint [m;d] flips; ref stays canon) and keeps the
combo with the lowest batched-Procrustes direction residual. Rotation is
~3% of solver runtime, so the 4x cost there is negligible.

Everything downstream (joint (t,s) solve, G(2,4) ladder, strict gate,
manifold refine) is identical to lib.sim3_solver.solve_sim3_unified.
"""
import sys

import numpy as np

sys.path.insert(0, 'third_party/ScalePluckerNet')
from lib.sim3_solver import (_maxabs_sign, _procrustes_batch, _solve_ts_batch)
from g24_legacy import _g24_count_batch, _g24_cos_all, _refine_g24

_COMBOS = np.array([[1, 1, 1], [1, 1, -1], [1, -1, 1], [1, -1, -1]], float)


def solve_sim3_unified_ss(solver, prob, topk=200, nsamp=4000, taus=(1.0, 2.0),
                          refit_tau_deg=4.0, refine_rb_deg=1.0,
                          refine_tol=1e-4, seed=0, smin=0.05, smax=20.0):
    cost = np.array([np.cos(np.deg2rad(a)) for a in taus])
    nq = prob.shape[1]
    k = min(topk, prob.size)
    flat = np.argpartition(prob.ravel(), -k)[-k:]
    ir = flat // nq; iq = flat % nq
    plq = solver.p_q[iq].T.astype(float)
    plr = solver.p_r[ir].T.astype(float)
    K = plq.shape[1]
    rng = np.random.default_rng(seed)
    T = rng.integers(0, K, (nsamp, 3))
    T = T[(T[:, 0] != T[:, 1]) & (T[:, 0] != T[:, 2]) & (T[:, 1] != T[:, 2])]
    if len(T) == 0:
        return np.eye(3), np.zeros(3), 1.0
    Dq = np.stack([plq[3:, T[:, l]].T for l in range(3)], 1)   # (N,3,3)
    Dr = np.stack([plr[3:, T[:, l]].T for l in range(3)], 1)
    Mq = np.stack([plq[:3, T[:, l]].T for l in range(3)], 1)
    Mr = np.stack([plr[:3, T[:, l]].T for l in range(3)], 1)
    # ref side: hemisphere canon (any fixed per-line choice is fine — the
    # search on the query side absorbs the relative sign)
    sr = _maxabs_sign(Dr)
    Drc, Mrc = Dr * sr[..., None], Mr * sr[..., None]
    # query side: search the 4 sign combos of lines 2..3
    N = len(T)
    best_res = np.full(N, np.inf)
    best_R = np.zeros((N, 3, 3))
    best_sq = np.ones((N, 3))
    for combo in _COMBOS:
        Dqs = Dq * combo[None, :, None]
        Rs = _procrustes_batch(Dqs, Drc)
        res = ((np.einsum('nij,nlj->nli', Rs, Dqs) - Drc) ** 2).sum((1, 2))
        m = res < best_res
        best_res[m] = res[m]; best_R[m] = Rs[m]; best_sq[m] = combo
    Rs = best_R
    Dqs = Dq * best_sq[..., None]
    Mqs = Mq * best_sq[..., None]
    ts, ss = _solve_ts_batch(Mqs, Dqs, Mrc, Rs)
    ok = (ss > smin) & (ss < smax)
    if not ok.any():
        return np.eye(3), np.zeros(3), 1.0
    Rs, ts, ss = Rs[ok], ts[ok], ss[ok]
    sc = _g24_count_batch(plq[3:], plq[:3], plr[3:], plr[:3], Rs, ts, ss, cost)
    bi = int(np.argmax(sc))
    R, t, s = Rs[bi], ts[bi], float(ss[bi])
    if refit_tau_deg > 0:
        cs = _g24_cos_all(plq, plr, R, np.asarray(t), s)
        idx = np.where(cs > np.cos(np.deg2rad(refit_tau_deg)))[0]
        if len(idx) < 6:
            idx = np.argpartition(cs, -min(20, len(cs)))[-min(20, len(cs)):]
        R, t, s = _refine_g24(plq, plr, idx, R.copy(), np.asarray(t).copy(), s,
                              np.deg2rad(refine_rb_deg), tol=refine_tol)
    return R, np.asarray(t) / solver.alpha, s
