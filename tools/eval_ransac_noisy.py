"""Stress-test the SHIPPED unified Sim(3) RANSAC (solve_sim3_unified) on fixed
noisy real-correspondence sets (build_noisy_corr_dataset.py): the given
correspondence list becomes a {0,1} prob matrix with topk = all entries, so the
RANSAC samples uniformly from exactly the mixed true+outlier set — matcher-free,
CPU-only, deterministic per case.

--prenorm_s0: pre-scale the query endpoints by the coarse extent ratio
s0 = med-radius(ref)/med-radius(query) and report s_est*s0. Needed on KITTI
submaps, whose true scales (8-42x) exceed the solver's hard (0.05, 20) scale
clamp (lib is frozen while v21 trains); harmless elsewhere.

Usage: eval_ransac_noisy.py <noisy_dir> [--nsamp 3000] [--prenorm_s0]
       [--taus 1,2] [--refit_tau 6] [--rb 2] [--per_case]
"""
import argparse
import glob
import os
import sys
import time

import numpy as np

sys.path.insert(0, 'third_party/ScalePluckerNet')
from lib.sim3_solver import Sim3Solver, solve_sim3

ap = argparse.ArgumentParser()
ap.add_argument('noisy_dir')
ap.add_argument('--nsamp', type=int, default=3000)
ap.add_argument('--taus', default='1,2')
ap.add_argument('--refit_tau', type=float, default=6.0)
ap.add_argument('--rb', type=float, default=2.0)
ap.add_argument('--prenorm_s0', action='store_true')
ap.add_argument('--skew_min', type=float, default=0.2)
ap.add_argument('--cost_max', type=float, default=0.12)
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--per_case', action='store_true')
args = ap.parse_args()
TAUS = tuple(float(x) for x in args.taus.split(','))


def rerr(R, Rg):
    return float(np.degrees(np.arccos(np.clip((np.trace(R @ Rg.T) - 1) / 2, -1, 1))))


def med_radius(a, b):
    c = (np.asarray(a, float) + np.asarray(b, float)) / 2
    return float(np.median(np.linalg.norm(c - np.median(c, 0), axis=1))) + 1e-9


files = sorted(glob.glob(os.path.join(args.noisy_dir, '*.npz')))
if not files:
    sys.exit(f'no npz in {args.noisy_dir}')
SE, RE, TE, TM, p5, p10 = [], [], [], [], 0, 0
for f in files:
    d = np.load(f)
    q1, q2 = d['q1'].astype(float), d['q2'].astype(float)
    r1, r2 = d['r1'].astype(float), d['r2'].astype(float)
    s0 = med_radius(r1, r2) / med_radius(q1, q2) if args.prenorm_s0 else 1.0
    solver = Sim3Solver((q1 * s0, q2 * s0), (r1, r2))
    um = np.unique(d['corr'], axis=0)                       # (q_idx, r_idx)
    prob = np.zeros((len(r1), len(q1)), np.float32)
    prob[um[:, 1], um[:, 0]] = 1.0
    t0 = time.perf_counter()
    R, t, s = solve_sim3(solver, prob, topk=len(um), nsamp=args.nsamp,
                         tau_deg=TAUS[0], skew_min=args.skew_min,
                         cost_max=args.cost_max, seed=args.seed)
    dt = time.perf_counter() - t0
    s_est = s * s0
    s_gt = float(d['s_gt']); t_gt = np.asarray(d['t_gt']).reshape(3)
    se = abs(s_est - s_gt) / s_gt * 100
    re = rerr(R, np.asarray(d['R_gt'])); te = float(np.linalg.norm(t - t_gt))
    SE.append(se); RE.append(re); TE.append(te); TM.append(dt)
    p5 += (se < 10 and re < 5); p10 += (se < 10 and re < 10)
    if args.per_case:
        print(f'  {os.path.basename(f):26s}: s_err={se:6.1f}%  rot={re:6.2f}  '
              f't={te:7.2f}m  {dt*1000:5.0f}ms', flush=True)
SE, RE, TE = map(np.asarray, (SE, RE, TE))
n = len(SE)
print(f'{args.noisy_dir}  nsamp={args.nsamp} taus={TAUS} '
      f'refit={args.refit_tau} rb={args.rb} prenorm_s0={args.prenorm_s0}')
print(f'  N={n}  @5(e_s<10 & e_R<5)={p5}/{n}  @10={p10}/{n}')
print(f'  rot: med={np.median(RE):.2f} mean={np.mean(RE):.2f}deg  '
      f'<5deg={int((RE < 5).sum())}/{n}  <10deg={int((RE < 10).sum())}/{n}')
print(f'  s_err med={np.median(SE):.1f}%   t_err med={np.median(TE):.3f}m   '
      f'{np.mean(TM)*1000:.0f} ms/case')
