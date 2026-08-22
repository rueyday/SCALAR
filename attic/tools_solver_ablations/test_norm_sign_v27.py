"""Two solver questions, measured on the v27 caches with the CURRENT shipped
pipeline (prop scoring, no refine, no clamp):

  A. is the alpha units-normalization necessary?   --prenorm {on,off}
     (off => alpha:=1, i.e. raw metric units; the skew gate is already
      scale-free so only the projection cost and the G(2,4) angles change
      meaning -> tau and cost_max must be re-tuned for a fair verdict)
  B. rotation sign handling: per-line HEMISPHERE canon (shipped) vs the
     2-SIGN proposal (canon line 1, propose both signs of line 2 -> 2
     hypotheses per sample, G(2,4) decides).   --init {hemi,2sign}

Everything else is byte-identical to lib.solve_sim3.

Usage: test_norm_sign_v27.py <cache.pkl> [--prenorm off] [--init 2sign]
       [--tau 4] [--cost_max 0.12] [--skew_min 0.1] [--nsamp 2000]
"""
import argparse
import pickle
import sys
import time

import numpy as np

sys.path.insert(0, 'third_party/ScalePluckerNet'); sys.path.insert(0, 'tools')
from lib.sim3_solver import (Sim3Solver, segments_to_plucker, _feet,
                             _maxabs_sign, _procrustes_batch, _solve_ts_batch,
                             _alternate, _score_g24)
from g24_legacy import _g24_count_batch

ap = argparse.ArgumentParser()
ap.add_argument('cache')
ap.add_argument('--prenorm', default='on', choices=['on', 'off'])
ap.add_argument('--init', default='hemi',
                choices=['hemi', '2sign', '2sign_res'])
ap.add_argument('--tau', type=float, default=4.0)
ap.add_argument('--score', default='prop', choices=['prop', 'hard'],
                help='prop = sum max(0,1-theta/tau) (shipped); '
                     'hard = plain inlier count #(theta<tau)')
ap.add_argument('--cost_max', type=float, default=0.12)
ap.add_argument('--skew_min', type=float, default=0.1)
ap.add_argument('--nsamp', type=int, default=2000)
ap.add_argument('--topk', type=int, default=200)
ap.add_argument('--alt_iters', type=int, default=3)
ap.add_argument('--seed', type=int, default=0)
args = ap.parse_args()


def rerr(R, Rg):
    return float(np.degrees(np.arccos(np.clip((np.trace(R @ Rg.T) - 1) / 2, -1, 1))))


def solve(solver, prob):
    """lib.solve_sim3 with the two experimental switches."""
    nq = prob.shape[1]
    k = min(args.topk, prob.size)
    flat = np.argpartition(prob.ravel(), -k)[-k:]
    ir, iq = flat // nq, flat % nq
    plq = solver.p_q[iq].T.astype(float)
    plr = solver.p_r[ir].T.astype(float)
    K = plq.shape[1]
    rng = np.random.default_rng(args.seed)
    T = rng.integers(0, K, (args.nsamp, 2))
    T = T[T[:, 0] != T[:, 1]]
    if args.skew_min > 0:                       # scale-free: alpha-immune
        ok = np.ones(len(T), bool)
        for pl in (plq, plr):
            f_all = _feet(pl[3:].T, pl[:3].T)
            thr = args.skew_min * (float(np.median(
                np.linalg.norm(f_all, axis=1))) + 1e-9)
            a, b = pl[3:, T[:, 0]].T, pl[3:, T[:, 1]].T
            ok &= np.abs((np.cross(a, b)
                          * (f_all[T[:, 1]] - f_all[T[:, 0]])).sum(1)) > thr
        T = T[ok]
    if len(T) == 0:
        return np.eye(3), np.zeros(3), 1.0
    dq = np.stack([plq[3:, T[:, l]].T for l in range(2)], 1)
    dr = np.stack([plr[3:, T[:, l]].T for l in range(2)], 1)
    mq = np.stack([plq[:3, T[:, l]].T for l in range(2)], 1)
    mr = np.stack([plr[:3, T[:, l]].T for l in range(2)], 1)
    fq, fr = _feet(dq, mq), _feet(dr, mr)
    sgr = _maxabs_sign(dr)
    drc, mrc = dr * sgr[..., None], mr * sgr[..., None]

    def one(sq):
        # sign canon feeds ONLY the init (Procrustes + moment solve); the
        # alternation gets the raw quantities — it is sign-invariant, and the
        # feet f = d x m are invariant already (flipping them would be a bug)
        dqc, mqc = dq * sq[..., None], mq * sq[..., None]
        Rs = _procrustes_batch(dqc, drc)
        ts, ss = _solve_ts_batch(mqc, dqc, mrc, Rs)
        ss = np.clip(np.abs(ss), 1e-3, 1e3)
        return _alternate(dq, fq, dr, fr, Rs, ts, ss, args.alt_iters)

    if args.init == 'hemi':
        outs = [one(_maxabs_sign(dq))]
    elif args.init == '2sign':                   # propose BOTH, G(2,4) decides
        s1 = _maxabs_sign(dq[:, :1])[:, 0]
        outs = [one(np.stack([s1, s1 * f], 1)) for f in (1.0, -1.0)]
    else:                                        # pick by Procrustes residual
        s1 = _maxabs_sign(dq[:, :1])[:, 0]
        best_r, sq_best = None, None
        for f in (1.0, -1.0):
            sq = np.stack([s1, s1 * f], 1)
            dqs = dq * sq[..., None]
            Rc = _procrustes_batch(dqs, drc)
            r = ((np.einsum('nij,nlj->nli', Rc, dqs) - drc) ** 2).sum((1, 2))
            if best_r is None:
                best_r, sq_best = r, sq
            else:
                m = r < best_r
                best_r = np.where(m, r, best_r)
                sq_best = np.where(m[:, None], sq, sq_best)
        outs = [one(sq_best)]
    Rs = np.concatenate([o[0] for o in outs])
    ts = np.concatenate([o[1] for o in outs])
    ss = np.concatenate([o[2] for o in outs])
    cost = np.concatenate([o[3] for o in outs])
    keep = np.isfinite(cost)
    if args.cost_max > 0:
        keep &= cost < args.cost_max
    Rs, ts, ss = Rs[keep], ts[keep], ss[keep]
    if len(Rs) == 0:
        return np.eye(3), np.zeros(3), 1.0
    if args.score == 'prop':
        sc = _score_g24(plq, plr, Rs, ts, ss, np.deg2rad(args.tau), mode='prop')
    else:
        sc = _g24_count_batch(plq[3:], plq[:3], plr[3:], plr[:3], Rs, ts, ss,
                              np.array([np.cos(np.deg2rad(args.tau))]))
    bi = int(np.argmax(sc))
    return Rs[bi], np.asarray(ts[bi]) / getattr(solver, 'scale', 1.0), float(ss[bi])


cache = pickle.load(open(args.cache, 'rb'))
SE, RE, TE, TM, p5, p10 = [], [], [], [], 0, 0
for seq, d in cache.items():
    solver = Sim3Solver((d['q1'], d['q2']), (d['r1'], d['r2']),
                        prenorm=(args.prenorm == 'on'))
    if False:                    # raw metric units
        solver.alpha = 1.0
        solver.q1, solver.q2 = np.asarray(d['q1'], float), np.asarray(d['q2'], float)
        solver.r1, solver.r2 = np.asarray(d['r1'], float), np.asarray(d['r2'], float)
        solver.p_q = segments_to_plucker(solver.q1, solver.q2)
        solver.p_r = segments_to_plucker(solver.r1, solver.r2)
    t0 = time.perf_counter()
    R, t, s = solve(solver, d['prob'])
    TM.append(time.perf_counter() - t0)
    se = abs(s - d['s_gt']) / d['s_gt'] * 100
    re = rerr(R, np.asarray(d['R_gt']))
    SE.append(se); RE.append(re)
    TE.append(float(np.linalg.norm(t - np.asarray(d['t_gt']).reshape(3))))
    p5 += (se < 10 and re < 5); p10 += (se < 10 and re < 10)
RE, SE, TE = map(np.asarray, (RE, SE, TE))
n = len(RE)
print(f'[{args.score:4s} {args.init:6s} prenorm={args.prenorm:3s} tau={args.tau:<5g} '
      f'cmax={args.cost_max:<5g} sk={args.skew_min:<4g} ns={args.nsamp}] '
      f'@5={p5}/{n} @10={p10}/{n} Med={np.median(RE):.2f} '
      f'<5={int((RE < 5).sum())} <10={int((RE < 10).sum())} '
      f's={np.median(SE):.1f}% t={np.median(TE):.3f}m {np.mean(TM)*1000:.0f}ms')
