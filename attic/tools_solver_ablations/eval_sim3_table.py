"""2-line vs 3-line RANSAC table eval on a matcher cache (paper table).
Standalone re-implementation of the unified pipeline (same G(2,4) ladder select
+ manifold refine, via lib primitives) with pluggable minimal-set size and sign
strategy:

  --nline 2               2-line minimal sets; ref hemisphere-canonicalized,
                          query line 1 hemisphere-canonicalized, BOTH signs of
                          query line 2 proposed -> 2 hypotheses/sample, all
                          G(2,4)-scored.
  --nline 3 --sign hemi   per-map max-|comp| hemisphere canon (1 hyp/sample)
  --nline 3 --sign search 4 query sign combos, keep lowest Procrustes direction
                          residual (lib default since 2026-08-15)
  --nline 3 --sign enum   all 4 combos become hypotheses, G(2,4) decides
  --nline 3 --sign geom   geometric winding canon (closest-point ordering),
                          hemi fallback on degenerate pairs

--snorm: extent-ratio query prenorm for benchmarks whose true scale exceeds the
(0.05, 20) clamp (submaps ~8-42x, mono_best ~39x); estimate rescaled back.

Usage: eval_sim3_table.py <cache.pkl> --nline {2,3} [--sign hemi] [--taus 1,2]
       [--refit_tau 4] [--rb 1] [--nsamp 4000] [--topk 200] [--snorm] [--per_pair]
"""
import argparse
import os
import pickle
import sys
import time

import numpy as np

sys.path.insert(0, 'third_party/ScalePluckerNet')
from lib.sim3_solver import (Sim3Solver, _maxabs_sign, _procrustes_batch,
                             _solve_ts_batch)
from g24_legacy import _g24_count_batch, _g24_cos_all, _refine_g24

ap = argparse.ArgumentParser()
ap.add_argument('cache')
ap.add_argument('--nline', type=int, required=True, choices=[2, 3, 23],
                help='23 = MIXED pool: 50%% 2-line + 50%% 3-line samples in one '
                     'RANSAC (2L gets alt_iters>=100, 3L gets --alt_iters; '
                     'per-size cost_max 0.12/0.19 when --cost_max>0); the '
                     'G(2,4) ladder arbitrates between the families')
ap.add_argument('--sign', default='hemi',
                choices=['hemi', 'search', 'enum', 'geom'])   # nline=3 only
ap.add_argument('--solver', default='svd', choices=['svd', 'gralt'],
                help='svd = shipped Procrustes+4x4 LS; gralt = closed-form '
                     'alternating Grassmann Sim(3) solver (projection cost, '
                     'sign-INVARIANT — no canon needed)')
ap.add_argument('--init', default='procrustes', choices=['procrustes', 'neutral'],
                help='gralt initializer: procrustes = polish the shipped '
                     'minimal solve; neutral = foot-centroid/extent + 4 '
                     'spread rotation starts, best projection cost wins')
ap.add_argument('--alt_iters', type=int, default=15)
ap.add_argument('--cost_max', type=float, default=0.0,
                help='gralt only: drop hypotheses whose converged projection '
                     'cost exceeds this (self-consistency reject; calibrated '
                     'on noisy-corr 15%%: 3L 0.19 keeps 89%% pure/rejects 96%% '
                     'contaminated, 2L 0.12 -> 90%%/65%%). 0 = off.')
ap.add_argument('--skew_min', type=float, default=0.0,
                help='2-line only: drop samples whose line pair is near-'
                     'coplanar/parallel — scale-OBSERVABILITY gate '
                     '|(d1 x d2).(f2-f1)| > skew_min on BOTH clouds '
                     '(prenormed units; coplanar pairs are scale-degenerate '
                     'yet have ~zero consistency cost, so cost_max cannot '
                     'catch them). 0 = off.')
ap.add_argument('--smin', type=float, default=0.05,
                help='candidate scale clamp lower bound (s->0 collapse guard).')
ap.add_argument('--smax', type=float, default=20.0,
                help='candidate scale clamp upper bound (lower = 1/smax '
                     'floor kept at 0.05). Widen (e.g. 100) to test dropping '
                     'the SNORM extent-ratio prenorm on large-scale regimes.')
ap.add_argument('--skew_rel', action='store_true',
                help='make the skew gate SCALE-FREE: normalize each cloud\'s '
                     'triple product by that cloud\'s median foot radius — '
                     'required when running large-scale regimes without '
                     '--snorm (query feet shrink by ~1/s_true).')
ap.add_argument('--par_min', type=float, default=0.0,
                help='2-line only: drop pairs with ||d1 x d2|| (= sin pair '
                     'angle) below this — the note Sec.13 parallel-geometry '
                     'indicator for R; the direction half of our skew gate. '
                     '0 = off.')
ap.add_argument('--sx_min', type=float, default=0.0,
                help="gralt only: drop hypotheses with converged S_x below "
                     "this — the derivation note's Sec.13 scale-observability "
                     "indicator (their filter, vs our geometric skew gate). "
                     "0 = off.")
ap.add_argument('--refine', default='g24',
                choices=['g24', 'gralt', 'ts', 'its', 'none'],
                help='final refine on the strict G(2,4) inlier pool: g24 = '
                     'shipped FD manifold ascent; gralt = closed-form '
                     'alternating blocks (L2 projection cost); none')
ap.add_argument('--taus', default='1,2')
ap.add_argument('--refit_tau', type=float, default=4.0)
ap.add_argument('--rb', type=float, default=1.0)
ap.add_argument('--nsamp', type=int, default=4000)
ap.add_argument('--topk', type=int, default=200)
ap.add_argument('--snorm', action='store_true')
ap.add_argument('--exhaustive', action='store_true',
                help='enumerate ALL C(K,nline) minimal sets instead of nsamp '
                     'random draws (chunked scoring, running argmax)')
ap.add_argument('--score', default='ladder',
                choices=['ladder', 'hard', 'prop', 'flat'],
                help='G(2,4) selection kernel on the max principal angle th: '
                     'ladder = summed counts at --taus rungs (shipped); '
                     'hard = count(th < tau1); prop = sum clip(1 - th/tau1); '
                     'flat = 1 for th < tau0, linear to 0 at tau1.')
ap.add_argument('--tau0', type=float, default=1.0)
ap.add_argument('--tau1', type=float, default=3.0)
ap.add_argument('--tmid', action='store_true',
                help='after solving, correct t along the WEAK eigendirections '
                     'of M = mean(I - dd^T) (translation the line geometry '
                     'cannot observe) using inlier segment MIDPOINT residuals '
                     '— midpoints carry the along-line position lines lack.')
ap.add_argument('--per_pair', action='store_true')
args = ap.parse_args()
TAUS = tuple(float(x) for x in args.taus.split(','))
COST = np.array([np.cos(np.deg2rad(a)) for a in TAUS])
COMBOS3 = np.array([[1, 1, 1], [1, 1, -1], [1, -1, 1], [1, -1, -1]], float)


def rerr(R, Rg):
    return float(np.degrees(np.arccos(np.clip((np.trace(R @ Rg.T) - 1) / 2, -1, 1))))


def _extent(a1, a2):
    p0 = (np.asarray(a1) + np.asarray(a2)) / 2
    c = np.median(p0, 0)
    return float(np.median(np.linalg.norm(p0 - c, axis=1))) + 1e-9


def _closest_pt(p0i, di, p0j, dj):
    n = np.cross(di, dj); n2 = (n * n).sum(-1, keepdims=True)
    with np.errstate(invalid='ignore', divide='ignore'):
        t = (np.cross(p0j - p0i, dj) * n).sum(-1, keepdims=True) / n2
    return p0i + di * t


def _geom_signs(M, D):
    """Winding canon (test_hemi_vs_geom): sign each direction toward the vector
    between its closest points to the other two triple lines; hemi fallback."""
    p0 = np.cross(D, M); sg = np.empty((len(D), 3))
    for i in range(3):
        j, k = (i + 1) % 3, (i - 1) % 3
        w = _closest_pt(p0[:, i], D[:, i], p0[:, j], D[:, j]) \
            - _closest_pt(p0[:, i], D[:, i], p0[:, k], D[:, k])
        proj = (D[:, i] * w).sum(-1); s = np.sign(proj)
        bad = ~np.isfinite(proj) | (np.abs(proj) < 1e-6)
        sg[:, i] = np.where(bad, _maxabs_sign(D[:, i:i + 1])[:, 0], s)
    return sg


def _gralt_iterate(dq, fq, dr, fr, R, t, s, n_iter):
    """Batched closed-form alternating Sim(3) solver on the Grassmann projection
    cost (derivation note, Downloads/sim3_grassmann_closed_form_solver.pdf).
    Lines as affine subspaces: unit direction dq/dr, perpendicular foot offset
    fq/fr. Exactly sign-invariant: projectors, foot offsets, and the latent
    coefficients all co-flip with the Plucker sign.
    dq,fq,dr,fr: (NS,L,3); R:(NS,3,3); t:(NS,3); s:(NS,) -> updated R,t,s + cost."""
    eta = 1.0 / np.sqrt(1.0 + (fr ** 2).sum(-1))            # (NS,L)
    y = eta[..., None] * fr                                  # embedded target offset
    for _ in range(n_iter):
        u = np.einsum('nij,nlj->nli', R, dq)                 # R dq
        q = s[:, None, None] * np.einsum('nij,nlj->nli', R, fq) + t[:, None, :]
        lam = (u * dr).sum(-1) / s[:, None]                  # direction latents
        qp = q - u * (u * q).sum(-1, keepdims=True)          # (I-P) q
        yp = y - u * (u * y).sum(-1, keepdims=True)
        gam = ((qp * yp).sum(-1) + eta) / ((qp ** 2).sum(-1) + 1.0)
        alp = (u * (y - gam[..., None] * q)).sum(-1) / s[:, None]
        x_dir = dq * lam[..., None]                          # h=0 residuals
        x_aff = dq * alp[..., None] + gam[..., None] * fq    # h=gamma residuals
        H = (gam ** 2).sum(1)                                # (NS,)
        bad = H < 1e-12
        Hs = np.where(bad, 1.0, H)
        mux = (gam[..., None] * x_aff).sum(1) / Hs[:, None]
        muy = (gam[..., None] * y).sum(1) / Hs[:, None]
        xa = x_aff - gam[..., None] * mux[:, None, :]
        ya = y - gam[..., None] * muy[:, None, :]
        M = np.einsum('nli,nlj->nij', dr, x_dir) + np.einsum('nli,nlj->nij', ya, xa)
        U, S_, Vt = np.linalg.svd(M)
        dt_ = np.linalg.det(U @ Vt)
        D = np.zeros_like(M); D[:, 0, 0] = D[:, 1, 1] = 1; D[:, 2, 2] = dt_
        Rn = U @ D @ Vt
        Sx = (x_dir ** 2).sum((1, 2)) + (xa ** 2).sum((1, 2))
        trDS = S_[:, 0] + S_[:, 1] + dt_ * S_[:, 2]
        sn = np.clip(trDS / np.where(Sx < 1e-12, 1.0, Sx), 1e-3, 1e3)
        tn = muy - sn[:, None] * np.einsum('nij,nj->ni', Rn, mux)
        keep = ~(bad | (Sx < 1e-12) | ~np.isfinite(sn))
        R = np.where(keep[:, None, None], Rn, R)
        s = np.where(keep, sn, s)
        t = np.where(keep[:, None], tn, t)
    # final projection cost (for multi-init selection): direction + affine part
    u = np.einsum('nij,nlj->nli', R, dq)
    q = s[:, None, None] * np.einsum('nij,nlj->nli', R, fq) + t[:, None, :]
    cdir = (1.0 - (u * dr).sum(-1) ** 2).sum(1)
    qp = q - u * (u * q).sum(-1, keepdims=True)
    yp = y - u * (u * y).sum(-1, keepdims=True)
    gam = ((qp * yp).sum(-1) + eta) / ((qp ** 2).sum(-1) + 1.0)
    caff = ((yp - gam[..., None] * qp) ** 2).sum((1, 2)) + ((eta - gam) ** 2).sum(1)
    # note's Sec.13 degeneracy indicators at the converged latents:
    # S_x = sum ||xbar_m||^2 (scale observability), H_h = sum h_m^2 (translation)
    lam = (u * dr).sum(-1) / s[:, None]
    x_dir = dq * lam[..., None]
    alp = (u * (y - gam[..., None] * q)).sum(-1) / s[:, None]
    x_aff = dq * alp[..., None] + gam[..., None] * fq
    Hh = (gam ** 2).sum(1)
    mux = (gam[..., None] * x_aff).sum(1) / np.where(Hh < 1e-12, 1.0, Hh)[:, None]
    xa = x_aff - gam[..., None] * mux[:, None, :]
    Sx = (x_dir ** 2).sum((1, 2)) + (xa ** 2).sum((1, 2))
    return R, t, s, cdir + caff, Sx


_KLEIN = [np.eye(3), np.diag([1., -1., -1.]), np.diag([-1., 1., -1.]),
          np.diag([-1., -1., 1.])]


def gralt_hypotheses(plq, plr, T, nline, init, n_iter):
    """Sign-invariant alternating-solver hypotheses. No sign canon anywhere."""
    dq = np.stack([plq[3:, T[:, l]].T for l in range(nline)], 1)
    dr = np.stack([plr[3:, T[:, l]].T for l in range(nline)], 1)
    mq = np.stack([plq[:3, T[:, l]].T for l in range(nline)], 1)
    mr = np.stack([plr[:3, T[:, l]].T for l in range(nline)], 1)
    fq, fr = np.cross(dq, mq), np.cross(dr, mr)              # sign-invariant feet
    NS = len(T)
    cq, cr = fq.mean(1), fr.mean(1)
    sq_ = np.sqrt(((fq - cq[:, None, :]) ** 2).sum((1, 2)))
    sr_ = np.sqrt(((fr - cr[:, None, :]) ** 2).sum((1, 2)))
    s0 = np.clip(sr_ / np.where(sq_ < 1e-9, 1.0, sq_), 1e-3, 1e3)
    if init == 'procrustes':                                 # polish the shipped solve
        sgq, sgr = _maxabs_sign(dq), _maxabs_sign(dr)
        R0 = _procrustes_batch(dq * sgq[..., None], dr * sgr[..., None])
        t0, s0p = _solve_ts_batch(mq * sgq[..., None], dq * sgq[..., None],
                                  mr * sgr[..., None], R0)
        s0p = np.clip(np.abs(s0p), 1e-3, 1e3)
        return _gralt_iterate(dq, fq, dr, fr, R0, t0, s0p, n_iter)
    best = None                                              # neutral: 4 spread starts
    for R0k in _KLEIN:
        R0 = np.broadcast_to(R0k, (NS, 3, 3)).copy()
        t0 = cr - s0[:, None] * np.einsum('nij,nj->ni', R0, cq)
        R, t, s, cost, Sx = _gralt_iterate(dq, fq, dr, fr, R0, t0, s0.copy(), n_iter)
        if best is None:
            best = [R, t, s, cost, Sx]
        else:
            m = cost < best[3]
            best[0] = np.where(m[:, None, None], R, best[0])
            best[1] = np.where(m[:, None], t, best[1])
            best[2] = np.where(m, s, best[2])
            best[3] = np.where(m, cost, best[3])
            best[4] = np.where(m, Sx, best[4])
    return tuple(best)


def refine_ts_pool(plq, plr, idx, R, n_irls=3):
    """(t,s)-ONLY refine, R LOCKED: the moment constraint is LINEAR in (t,s),
    so this is a closed-form weighted LS on the strict G(2,4) inlier pool,
    Cauchy-IRLS robustified. Cannot damage rotation by construction."""
    m1, d1 = plq[:3, idx], plq[3:, idx]
    m2, d2 = plr[:3, idx], plr[3:, idx]
    Rm1, Rd1 = R @ m1, R @ d1
    # the G(2,4) gate is sign-INVARIANT but the moment LS is not: sign-align
    # each pool pair via R (inliers are within the gate, so Rd1.d2 >> 0)
    sg = np.sign((Rd1 * d2).sum(0)); sg[sg == 0] = 1.0
    Rm1, Rd1 = Rm1 * sg, Rd1 * sg
    N = m1.shape[1]
    A = np.zeros((N, 3, 4))
    A[:, 0, 1] = Rd1[2]; A[:, 0, 2] = -Rd1[1]
    A[:, 1, 0] = -Rd1[2]; A[:, 1, 2] = Rd1[0]
    A[:, 2, 0] = Rd1[1]; A[:, 2, 1] = -Rd1[0]
    A[:, :, 3] = Rm1.T
    b = m2.T                                       # (N,3)
    w = np.ones(N)
    for _ in range(n_irls):
        Aw = A * w[:, None, None]
        AtA = np.einsum('nij,nik->jk', Aw, A) + 1e-9 * np.eye(4)
        Atb = np.einsum('nij,ni->j', Aw, b)
        x = np.linalg.solve(AtA, Atb)
        r = np.linalg.norm(np.einsum('nij,j->ni', A, x) - b, axis=1)
        c = 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-9
        w = 1.0 / (1.0 + (r / c) ** 2)
    return x[:3], float(x[3])


def refine_iter_pool(plq, plr, R, t, s, gate_deg, n_it=5):
    """ITERATIVE least squares: alternate sign-aligned direction Procrustes
    (R) and the Cauchy-IRLS moment LS (t,s), RE-GATING the G(2,4) inlier pool
    every round so the pool improves with the pose. Both solves closed-form."""
    for _ in range(n_it):
        cs = _g24_cos_all(plq, plr, R, np.asarray(t), s)
        idx = np.where(cs > np.cos(np.deg2rad(gate_deg)))[0]
        if len(idx) < 6:
            k2 = min(20, len(cs)); idx = np.argpartition(cs, -k2)[-k2:]
        d1, d2 = plq[3:, idx], plr[3:, idx]
        sg = np.sign(((R @ d1) * d2).sum(0)); sg[sg == 0] = 1.0
        M = d2 @ (d1 * sg).T
        U, _, Vt = np.linalg.svd(M)
        D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
        Rn = U @ D @ Vt
        tn, sn = refine_ts_pool(plq, plr, idx, Rn)
        dR = np.degrees(np.arccos(np.clip((np.trace(Rn @ R.T) - 1) / 2, -1, 1)))
        R, t, s = Rn, np.asarray(tn), sn
        if dR < 0.01:
            break
    return R, t, s


def gralt_refine_pool(plq, plr, idx, R, t, s, n_iter=80):
    """Closed-form alternating refine of the winner on its strict inlier pool."""
    dq, mq = plq[3:, idx].T[None], plq[:3, idx].T[None]
    dr, mr = plr[3:, idx].T[None], plr[:3, idx].T[None]
    fq, fr = np.cross(dq, mq), np.cross(dr, mr)
    Rn, tn, sn, _ = _gralt_iterate(dq, fq, dr, fr, R[None].copy(),
                                   np.asarray(t)[None].copy(),
                                   np.array([s], float), n_iter)
    return Rn[0], tn[0], float(sn[0])


def score_kernel(plq, plr, Rs, ts, ss, mode, tau0, tau1, chunk=1024):
    """G(2,4) selection with alternative kernels on the max principal angle."""
    from lib.sim3_solver import _yz_np, _s2_np
    dq, mq, dr, mr = plq[3:], plq[:3], plr[3:], plr[:3]
    Yr = _yz_np(np.cross(mr.T, dr.T), dr.T)
    out = np.empty(len(Rs))
    for lo in range(0, len(Rs), chunk):
        Rc, tc, sc_ = Rs[lo:lo + chunk], ts[lo:lo + chunk], ss[lo:lo + chunk]
        d_t = np.einsum('hij,jn->hin', Rc, dq)
        m_t = sc_[:, None, None] * np.einsum('hij,jn->hin', Rc, mq) \
            + np.cross(tc[:, :, None], d_t, axis=1)
        Yq = _yz_np(np.transpose(np.cross(m_t, d_t, axis=1), (0, 2, 1)),
                    np.transpose(d_t, (0, 2, 1)))
        th = np.arccos(np.clip(_s2_np(np.einsum('hkai,kaj->hkij', Yq, Yr)),
                               -1.0, 1.0))
        if mode == 'hard':
            w = (th < tau1).astype(float)
        elif mode == 'prop':
            w = np.clip(1.0 - th / tau1, 0.0, 1.0)
        else:                                    # flat: plateau then linear
            w = np.clip((tau1 - th) / max(tau1 - tau0, 1e-9), 0.0, 1.0)
        out[lo:lo + chunk] = w.sum(1)
    return out


def hypotheses(plq, plr, T, nline, sign):
    """-> Rs, ts, ss stacked over all proposed sign variants."""
    Dq = np.stack([plq[3:, T[:, l]].T for l in range(nline)], 1)
    Dr = np.stack([plr[3:, T[:, l]].T for l in range(nline)], 1)
    Mq = np.stack([plq[:3, T[:, l]].T for l in range(nline)], 1)
    Mr = np.stack([plr[:3, T[:, l]].T for l in range(nline)], 1)
    sr = _maxabs_sign(Dr)
    Drc, Mrc = Dr * sr[..., None], Mr * sr[..., None]

    def solve(sq):
        Dqs, Mqs = Dq * sq[..., None], Mq * sq[..., None]
        Rs = _procrustes_batch(Dqs, Drc)
        ts, ss = _solve_ts_batch(Mqs, Dqs, Mrc, Rs)
        return Rs, ts, ss

    if nline == 2:                              # canon line 1, propose both line-2 signs
        s1 = _maxabs_sign(Dq[:, :1])[:, 0]
        out = [solve(np.stack([s1, s1 * f], 1)) for f in (1.0, -1.0)]
    elif sign == 'hemi':
        out = [solve(_maxabs_sign(Dq))]
    elif sign == 'geom':                        # winding canon on BOTH sides
        sq_g, sr_g = _geom_signs(Mq, Dq), _geom_signs(Mr, Dr)
        Dqs, Mqs = Dq * sq_g[..., None], Mq * sq_g[..., None]
        Drg, Mrg = Dr * sr_g[..., None], Mr * sr_g[..., None]
        Rs = _procrustes_batch(Dqs, Drg)
        ts, ss = _solve_ts_batch(Mqs, Dqs, Mrg, Rs)
        out = [(Rs, ts, ss)]
    elif sign == 'enum':
        out = [solve(np.broadcast_to(c, (len(T), 3)).copy()) for c in COMBOS3]
    else:                                       # search: lowest Procrustes residual
        best = np.full(len(T), np.inf)
        Rs = np.zeros((len(T), 3, 3)); sq = np.ones((len(T), 3))
        for c in COMBOS3:
            Dqs = Dq * c[None, :, None]
            Rc = _procrustes_batch(Dqs, Drc)
            res = ((np.einsum('nij,nlj->nli', Rc, Dqs) - Drc) ** 2).sum((1, 2))
            m = res < best
            best[m] = res[m]; Rs[m] = Rc[m]; sq[m] = c
        ts, ss = _solve_ts_batch(Mq * sq[..., None], Dq * sq[..., None], Mrc, Rs)
        out = [(Rs, ts, ss)]
    Rs = np.concatenate([o[0] for o in out])
    ts = np.concatenate([o[1] for o in out])
    ss = np.concatenate([o[2] for o in out])
    return Rs, ts, ss


cache = pickle.load(open(args.cache, 'rb'))
SE, RE, TE, TM, TG, p5, p10 = [], [], [], [], [], 0, 0
for seq, d in cache.items():
    gamma = (_extent(d['r1'], d['r2']) / _extent(d['q1'], d['q2'])) if args.snorm else 1.0
    solver = Sim3Solver((d['q1'] * gamma, d['q2'] * gamma), (d['r1'], d['r2']))
    prob = d['prob']
    nq = prob.shape[1]; k = min(args.topk, prob.size)
    flat = np.argpartition(prob.ravel(), -k)[-k:]; ir = flat // nq; iq = flat % nq
    plq = solver.p_q[iq].T.astype(float); plr = solver.p_r[ir].T.astype(float)
    K = plq.shape[1]

    def build_T(nline, nsamp, rng):
        if args.exhaustive:
            from itertools import combinations
            return np.array(list(combinations(range(K), nline)), dtype=np.int64)
        T = rng.integers(0, K, (nsamp, nline))
        keep = np.ones(len(T), bool)
        for a in range(nline):
            for b in range(a + 1, nline):
                keep &= T[:, a] != T[:, b]
        return T[keep]

    rng = np.random.default_rng(0)
    if args.nline == 23:                         # mixed 50/50 pool
        groups = [(2, build_T(2, args.nsamp // 2, rng), max(args.alt_iters, 100),
                   0.12 if args.cost_max > 0 else 0.0),
                  (3, build_T(3, args.nsamp - args.nsamp // 2, rng),
                   args.alt_iters, 0.19 if args.cost_max > 0 else 0.0)]
    else:
        groups = [(args.nline, build_T(args.nline, args.nsamp, rng),
                   args.alt_iters, args.cost_max)]
    t0 = time.perf_counter()
    best_sc, best = -1.0, None
    for nl, T_all, iters, cmax in groups:
      for lo in range(0, len(T_all), 50000):
        T = T_all[lo:lo + 50000]
        if args.solver == 'gralt':
            Rs, ts, ss, hyp_cost, hyp_sx = gralt_hypotheses(plq, plr, T, nl,
                                                            args.init, iters)
        else:
            Rs, ts, ss = hypotheses(plq, plr, T, nl, args.sign)
            hyp_cost = hyp_sx = None
        ok = (ss > args.smin) & (ss < args.smax)
        if hyp_cost is not None:
            ok &= np.isfinite(hyp_cost)
            if cmax > 0:                         # self-consistency prefilter
                ok &= hyp_cost < cmax
            if args.sx_min > 0:                  # note Sec.13 S_x gate (theirs)
                ok &= np.isfinite(hyp_sx) & (hyp_sx > args.sx_min)
        if nl == 2 and (args.skew_min > 0 or args.par_min > 0):
            for pl in (plq, plr):
                d1, d2 = pl[3:, T[:, 0]].T, pl[3:, T[:, 1]].T
                m1, m2 = pl[:3, T[:, 0]].T, pl[:3, T[:, 1]].T
                f1, f2 = np.cross(d1, m1), np.cross(d2, m2)
                if args.skew_min > 0:            # ours: distance x sin(angle)
                    thr = args.skew_min
                    if args.skew_rel:            # per-cloud scale-free units
                        fa = np.cross(pl[3:].T, pl[:3].T)
                        thr = args.skew_min * (float(np.median(
                            np.linalg.norm(fa, axis=1))) + 1e-9)
                    ok &= np.abs((np.cross(d1, d2) * (f2 - f1)).sum(1)) > thr
                if args.par_min > 0:             # theirs: parallel indicator
                    ok &= np.linalg.norm(np.cross(d1, d2), axis=1) > args.par_min
        if not ok.any():
            continue
        Rk, tk, sk = Rs[ok], ts[ok], ss[ok]
        if args.score == 'ladder':
            sc = _g24_count_batch(plq[3:], plq[:3], plr[3:], plr[:3],
                                  Rk, tk, sk, COST)
        else:
            sc = score_kernel(plq, plr, Rk, tk, sk, args.score,
                              np.deg2rad(args.tau0), np.deg2rad(args.tau1))
        bi = int(np.argmax(sc))
        if sc[bi] > best_sc:
            best_sc, best = float(sc[bi]), (Rk[bi], tk[bi], float(sk[bi]))
    if best is None:
        R, t, s = np.eye(3), np.zeros(3), 1.0
    else:
        R, t, s = best
        if args.refit_tau > 0 and args.refine != 'none':
            cs = _g24_cos_all(plq, plr, R, np.asarray(t), s)
            idx = np.where(cs > np.cos(np.deg2rad(args.refit_tau)))[0]
            if len(idx) < 6:
                k2 = min(20, len(cs)); idx = np.argpartition(cs, -k2)[-k2:]
            if args.refine == 'gralt':
                R, t, s = gralt_refine_pool(plq, plr, idx, R, t, s)
            elif args.refine == 'ts':
                t, s = refine_ts_pool(plq, plr, idx, R)
            elif args.refine == 'its':
                R, t, s = refine_iter_pool(plq, plr, R, t, s, args.refit_tau)
            else:
                R, t, s = _refine_g24(plq, plr, idx, R.copy(),
                                      np.asarray(t).copy(), s,
                                      np.deg2rad(args.rb), tol=1e-4)
    if best is not None and args.tmid:
        # correct t along the line-UNOBSERVABLE eigendirections of
        # M = mean(I - dd^T) using inlier segment-midpoint residuals
        cs = _g24_cos_all(plq, plr, R, np.asarray(t), s)
        idxm = np.where(cs > np.cos(np.deg2rad(max(args.refit_tau, 4.0))))[0]
        if len(idxm) >= 4:
            mq_ = ((solver.q1 + solver.q2) * 0.5)[iq[idxm]]
            mr_ = ((solver.r1 + solver.r2) * 0.5)[ir[idxm]]
            e = mr_ - (s * (R @ mq_.T).T + np.asarray(t))
            dref = solver.p_r[:, 3:].astype(float)
            Mo = np.eye(3) - np.einsum('ni,nj->ij', dref, dref) / len(dref)
            wv, Vv = np.linalg.eigh(Mo)
            for k3 in range(3):
                if wv[k3] < 0.35:                # weak direction: lines blind
                    u = Vv[:, k3]
                    t = np.asarray(t) + u * float(np.median(e @ u))
    dt = time.perf_counter() - t0
    t = np.asarray(t) / solver.alpha
    s_est = s * gamma
    s_gt = float(d['s_gt']); t_gt = np.asarray(d['t_gt']).reshape(3)
    se = abs(s_est - s_gt) / s_gt * 100
    re = rerr(R, np.asarray(d['R_gt'])); te = float(np.linalg.norm(t - t_gt))
    # t_gr: translation error PROJECTED to what line geometry can observe —
    # metric M = mean(I - dd^T) over the reference cloud, normalized so the
    # most-observable direction reads in plain meters
    dref = solver.p_r[:, 3:].astype(float)
    Mo = np.eye(3) - np.einsum('ni,nj->ij', dref, dref) / len(dref)
    wv = np.linalg.eigvalsh(Mo)
    dtv = t - t_gt
    tgr = float(np.sqrt(dtv @ (Mo / max(wv[-1], 1e-9)) @ dtv))
    TG.append(tgr)
    SE.append(se); RE.append(re); TE.append(te); TM.append(dt)
    p5 += (se < 10 and re < 5); p10 += (se < 10 and re < 10)
    if args.per_pair:
        print(f'  {seq:18s}: s_err={se:6.1f}%  rot={re:6.2f}  t={te:7.2f}m  '
              f'{dt*1000:5.0f}ms', flush=True)
SE, RE, TE, TG = map(np.asarray, (SE, RE, TE, TG))
n = len(SE)
if args.solver == 'gralt':
    tag = f'{args.nline}L-ga.{args.init[:4]}'
else:
    tag = f'{args.nline}L' + (f'-{args.sign}' if args.nline == 3 else '-2sign')
extra = (f' cmax={args.cost_max}' if args.cost_max > 0 else '') + \
        (f' refine={args.refine}' if args.refine != 'g24' else '') + \
        (' EXH' if args.exhaustive else '')
print(f'[{tag:10s}] {os.path.basename(args.cache):34s} taus={TAUS} '
      f'gate={args.refit_tau:.0f} rb={args.rb:.0f} ns={args.nsamp} '
      f'snorm={args.snorm}{extra}')
print(f'  N={n}  @5={p5}/{n}  @10={p10}/{n}  '
      f'rot med={np.median(RE):.2f} mean={RE.mean():.2f}  '
      f'<5={int((RE < 5).sum())}  <10={int((RE < 10).sum())}  '
      f'<15={int((RE < 15).sum())}  '
      f's med={np.median(SE):.1f}%  t med={np.median(TE):.3f}m  '
      f't_gr med={np.median(TG):.3f}m  '
      f'{np.mean(TM)*1000:.0f} ms')
