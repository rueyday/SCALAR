"""A/B hypothesis GENERATORS inside the unified RANSAC, on the fixed noisy
GT-corr sets — same triples, same G(2,4) ladder selection, same refine:

  procrustes : shipped 2-step (hemisphere canon -> direction-SVD Procrustes ->
               joint 4x4 (t,s) moment solve)         [= solve_sim3_unified]
  umeyama    : ONE-SVD joint (R,t,s): the 3 pairwise closest-point midpoints
               of a line triple are Sim(3)-COVARIANT virtual points ->
               batched Umeyama. Sign-free by construction (foot = d x m is
               [m;d]~[-m;-d] invariant); position enters the rotation.
               Triples with near-parallel pairs (|d_i.d_j| > par_max) or
               near-collinear virtual points are dropped (degenerate).

Usage: eval_ransac_hypogen.py <noisy_dir> [--gen procrustes|umeyama|both]
       [--nsamp 3000] [--taus 3,6,9] [--refit_tau 6] [--rb 3] [--par_max 0.99]
       [--prenorm_s0]
"""
import argparse
import glob
import os
import sys
import time

import numpy as np

sys.path.insert(0, 'third_party/ScalePluckerNet')
from lib.sim3_solver import (Sim3Solver, _maxabs_sign, _procrustes_batch,
                             _solve_ts_batch)
from g24_legacy import _g24_count_batch, _g24_cos_all, _refine_g24

ap = argparse.ArgumentParser()
ap.add_argument('noisy_dir')
ap.add_argument('--gen', default='both', choices=['procrustes', 'umeyama', 'both'])
ap.add_argument('--nsamp', type=int, default=3000)
ap.add_argument('--taus', default='3,6,9')
ap.add_argument('--refit_tau', type=float, default=6.0)
ap.add_argument('--rb', type=float, default=3.0)
ap.add_argument('--par_max', type=float, default=0.99)
ap.add_argument('--prenorm_s0', action='store_true')
args = ap.parse_args()
TAUS = tuple(float(x) for x in args.taus.split(','))
COST = np.array([np.cos(np.deg2rad(a)) for a in TAUS])
GENS = ['procrustes', 'umeyama'] if args.gen == 'both' else [args.gen]


def rerr(R, Rg):
    return float(np.degrees(np.arccos(np.clip((np.trace(R @ Rg.T) - 1) / 2, -1, 1))))


def med_radius(a, b):
    c = (np.asarray(a, float) + np.asarray(b, float)) / 2
    return float(np.median(np.linalg.norm(c - np.median(c, 0), axis=1))) + 1e-9


def gen_procrustes(plq, plr, T):
    """Shipped 2-step: sign canon -> direction Procrustes -> 4x4 (t,s)."""
    Dq = np.stack([plq[3:, T[:, l]].T for l in range(3)], 1)
    Dr = np.stack([plr[3:, T[:, l]].T for l in range(3)], 1)
    Mq = np.stack([plq[:3, T[:, l]].T for l in range(3)], 1)
    Mr = np.stack([plr[:3, T[:, l]].T for l in range(3)], 1)
    sq, sr = _maxabs_sign(Dq), _maxabs_sign(Dr)
    Rs = _procrustes_batch(Dq * sq[..., None], Dr * sr[..., None])
    ts, ss = _solve_ts_batch(Mq * sq[..., None], Dq * sq[..., None],
                             Mr * sr[..., None], Rs)
    return Rs, ts, ss


def _virtual_points(pl, T, par_max):
    """(NS,3,3) pairwise closest-point midpoints of each line triple + validity."""
    m, d = pl[:3].T, pl[3:].T                     # (K,3)
    foot = np.cross(d, m)                         # point ON the line, sign-free
    pts, ok = [], np.ones(len(T), bool)
    for (a, b) in ((0, 1), (1, 2), (0, 2)):
        f1, d1 = foot[T[:, a]], d[T[:, a]]
        f2, d2 = foot[T[:, b]], d[T[:, b]]
        bb = (d1 * d2).sum(1)                     # cos angle between the pair
        denom = 1.0 - bb * bb
        ok &= np.abs(bb) < par_max
        w0 = f1 - f2
        d_ = (d1 * w0).sum(1); e = (d2 * w0).sum(1)
        s1 = (bb * e - d_) / np.where(denom < 1e-12, 1.0, denom)
        s2 = (e - bb * d_) / np.where(denom < 1e-12, 1.0, denom)
        pts.append((f1 + s1[:, None] * d1 + f2 + s2[:, None] * d2) * 0.5)
    return np.stack(pts, 1), ok                   # (NS,3,3), (NS,)


def gen_umeyama(plq, plr, T, par_max):
    """ONE-SVD joint (R,t,s): Umeyama on the triple's 3 virtual points."""
    X, okx = _virtual_points(plq, T, par_max)     # query
    Y, oky = _virtual_points(plr, T, par_max)     # reference
    mux, muy = X.mean(1, keepdims=True), Y.mean(1, keepdims=True)
    Xc, Yc = X - mux, Y - muy
    varx = (Xc ** 2).sum((1, 2)) / 3.0
    C = np.einsum('nki,nkj->nij', Yc, Xc) / 3.0   # ref <- query covariance
    U, S, Vt = np.linalg.svd(C)
    dt = np.linalg.det(U @ Vt)
    D = np.zeros((len(U), 3, 3)); D[:, 0, 0] = D[:, 1, 1] = 1; D[:, 2, 2] = dt
    Rs = U @ D @ Vt
    tr = S[:, 0] + S[:, 1] + dt * S[:, 2]         # trace(diag(S) D)
    ss = tr / np.where(varx < 1e-12, 1.0, varx)
    ts = muy[:, 0] - ss[:, None] * np.einsum('nij,nj->ni', Rs, mux[:, 0])
    ok = okx & oky & (varx > 1e-12)
    # collinearity guard: smallest 2 singular values of centered pts ~ 0
    ok &= S[:, 1] > 1e-9
    return Rs, ts, ss, ok


files = sorted(glob.glob(os.path.join(args.noisy_dir, '*.npz')))
if not files:
    sys.exit(f'no npz in {args.noisy_dir}')
acc = {g: dict(SE=[], RE=[], TE=[], TM=[], p5=0, p10=0, nh=[]) for g in GENS}
for f in files:
    d = np.load(f)
    q1, q2 = d['q1'].astype(float), d['q2'].astype(float)
    r1, r2 = d['r1'].astype(float), d['r2'].astype(float)
    s0 = med_radius(r1, r2) / med_radius(q1, q2) if args.prenorm_s0 else 1.0
    solver = Sim3Solver((q1 * s0, q2 * s0), (r1, r2))
    um = np.unique(d['corr'], axis=0)
    plq = solver.p_q[um[:, 0]].T.astype(float)
    plr = solver.p_r[um[:, 1]].T.astype(float)
    K = plq.shape[1]
    rng = np.random.default_rng(0)
    T = rng.integers(0, K, (args.nsamp, 3))
    T = T[(T[:, 0] != T[:, 1]) & (T[:, 0] != T[:, 2]) & (T[:, 1] != T[:, 2])]
    s_gt = float(d['s_gt']); t_gt = np.asarray(d['t_gt']).reshape(3)
    for g in GENS:
        t0 = time.perf_counter()
        if g == 'procrustes':
            Rs, ts, ss = gen_procrustes(plq, plr, T)
            ok = np.ones(len(Rs), bool)
        else:
            Rs, ts, ss, ok = gen_umeyama(plq, plr, T, args.par_max)
        ok &= (ss > 0.05) & (ss < 20)
        if not ok.any():
            R, t, s = np.eye(3), np.zeros(3), 1.0
        else:
            Rk, tk, sk = Rs[ok], ts[ok], ss[ok]
            sc = _g24_count_batch(plq[3:], plq[:3], plr[3:], plr[:3],
                                  Rk, tk, sk, COST)
            bi = int(np.argmax(sc)); R, t, s = Rk[bi], tk[bi], float(sk[bi])
            if args.refit_tau > 0:
                cs = _g24_cos_all(plq, plr, R, np.asarray(t), s)
                idx = np.where(cs > np.cos(np.deg2rad(args.refit_tau)))[0]
                if len(idx) < 6:
                    k2 = min(20, len(cs)); idx = np.argpartition(cs, -k2)[-k2:]
                R, t, s = _refine_g24(plq, plr, idx, R.copy(),
                                      np.asarray(t).copy(), s,
                                      np.deg2rad(args.rb), tol=1e-4)
        dt_ = time.perf_counter() - t0
        t = np.asarray(t) / solver.alpha
        s_est = s * s0
        a = acc[g]
        se = abs(s_est - s_gt) / s_gt * 100
        re = rerr(R, np.asarray(d['R_gt'])); te = float(np.linalg.norm(t - t_gt))
        a['SE'].append(se); a['RE'].append(re); a['TE'].append(te)
        a['TM'].append(dt_); a['nh'].append(int(ok.sum()))
        a['p5'] += (se < 10 and re < 5); a['p10'] += (se < 10 and re < 10)

print(f'{args.noisy_dir}  nsamp={args.nsamp} taus={TAUS} refit={args.refit_tau} '
      f'rb={args.rb} par_max={args.par_max} prenorm_s0={args.prenorm_s0}')
for g in GENS:
    a = acc[g]; SE, RE, TE = map(np.asarray, (a['SE'], a['RE'], a['TE']))
    n = len(SE)
    print(f'  [{g:10s}] N={n}  @5={a["p5"]}/{n}  @10={a["p10"]}/{n}  '
          f'rot med={np.median(RE):.2f} mean={RE.mean():.2f}  '
          f'<5={int((RE < 5).sum())}  <10={int((RE < 10).sum())}  '
          f's med={np.median(SE):.1f}%  t med={np.median(TE):.3f}m  '
          f'{np.mean(a["TM"])*1000:.0f} ms/case  ({np.mean(a["nh"]):.0f} valid hyp)')
