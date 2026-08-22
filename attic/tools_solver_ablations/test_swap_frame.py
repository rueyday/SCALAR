"""Does it matter WHICH cloud the solver treats as the reference?

normal : solve query->reference (shipped). alpha anchors the REFERENCE at
         unit scale; the G(2,4) comparison happens in the reference frame.
swap   : solve reference->query, then invert the result. alpha now anchors
         the QUERY at unit scale — i.e. exactly the geometry the matcher's own
         normalization produces — and the comparison happens in the query frame.

If the two agree, the choice of normalization anchor is free and the matcher's
factor can be reused by swapping; if not, the anchor is a real design choice.

Usage: test_swap_frame.py <cache.pkl|noisy_dir> [--swap] [--tau 2.5] ...
"""
import argparse, glob, os, pickle, sys
import numpy as np
sys.path.insert(0, 'third_party/ScalePluckerNet')
from lib.sim3_solver import Sim3Solver, solve_sim3

ap = argparse.ArgumentParser()
ap.add_argument('target'); ap.add_argument('--swap', action='store_true')
ap.add_argument('--tau', type=float, default=2.5)
ap.add_argument('--skew_min', type=float, default=0.05)
ap.add_argument('--nsamp', type=int, default=2000)
ap.add_argument('--seed', type=int, default=0)
a = ap.parse_args()

def rerr(R, Rg):
    return float(np.degrees(np.arccos(np.clip((np.trace(R @ Rg.T) - 1) / 2, -1, 1))))

def cases(t):
    if t.endswith('.pkl'):
        for k, d in pickle.load(open(t, 'rb')).items():
            nq = d['prob'].shape[1]
            yield d['q1'], d['q2'], d['r1'], d['r2'], d['prob'], \
                  float(d['s_gt']), np.asarray(d['R_gt']), np.asarray(d['t_gt']).reshape(3)
    else:
        for f in sorted(glob.glob(os.path.join(t, '*.npz'))):
            d = np.load(f); um = np.unique(d['corr'], axis=0)
            prob = np.zeros((len(d['r1']), len(d['q1'])), np.float32)
            prob[um[:, 1], um[:, 0]] = 1.0
            yield (d['q1'].astype(float), d['q2'].astype(float),
                   d['r1'].astype(float), d['r2'].astype(float), prob,
                   float(d['s_gt']), np.asarray(d['R_gt']),
                   np.asarray(d['t_gt']).reshape(3))

SE, RE, p5 = [], [], 0
for q1, q2, r1, r2, prob, s_gt, R_gt, t_gt in cases(a.target):
    nnz = int((prob > 0).sum())
    # matcher caches are dense -> top-200; matcher-free sets are a sparse
    # {0,1} list -> use ALL of it (capping would drop pairs arbitrarily)
    topk = nnz if nnz < prob.size // 2 else 200
    if a.swap:      # reference plays the query role; invert the answer
        sv = Sim3Solver((r1, r2), (q1, q2))
        Rp, tp, sp = solve_sim3(sv, prob.T, topk=topk, tau_deg=a.tau,
                                skew_min=a.skew_min, nsamp=a.nsamp, seed=a.seed)
        s = 1.0 / sp; R = Rp.T; t = -(R @ tp) * s      # invert Sim(3)
    else:
        sv = Sim3Solver((q1, q2), (r1, r2))
        R, t, s = solve_sim3(sv, prob, topk=topk, tau_deg=a.tau,
                             skew_min=a.skew_min, nsamp=a.nsamp, seed=a.seed)
    se = abs(s - s_gt) / s_gt * 100; re = rerr(R, R_gt)
    SE.append(se); RE.append(re); p5 += (se < 10 and re < 5)
RE, SE = np.asarray(RE), np.asarray(SE)
print(f'  [{"swap " if a.swap else "normal"} tau={a.tau:<5g}] N={len(RE)} @5={p5} '
      f'rot med={np.median(RE):6.2f} <5={int((RE<5).sum())} s={np.median(SE):.1f}%')
