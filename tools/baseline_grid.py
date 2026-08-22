"""baseline_grid.py — matcher x solver grid over BASELINE methods only
(no ScalePluckerNet matcher, no solve_sim3), on the SAME cached line data +
GT as our evaluations, so the protocol is identical (len_pct 40, query
subsample 400 rng(1), reference-median-foot-radius prenorm).

Matchers : nn          mutual nearest neighbour in sign-canonicalized,
                       moment-whitened Plucker space (A1)
           plucker     PlueckerNet-SE3, Liu et al. released weights (A2, CUDA)
           plucker_pn  the same + per-map moment prenorm (A3)
Solvers  : bartoli     Bartoli-Hartley-Kahl 2003 Sim(3) line RANSAC (B2)
           point       line midpoints -> Umeyama RANSAC point reduction (B4a)
Standalone (needs NO correspondences):
           icp         Sim(3) iterative closest-line over the full maps (B3)

GraffMatch (A4) has no released implementation (arXiv 2212.12745, paper only)
and TEASER++ (B4b) needs a source build of teaserpp_python — both are reported
as unavailable rather than estimated.

All solvers run in the prenormed frame and their translation is rescaled by
1/alpha, exactly like solve_sim3, so t errors are metric and comparable.

Usage: baseline_grid.py <cache.pkl> <label> [--matchers nn,plucker,plucker_pn]
                        [--solvers bartoli,point] [--topk 200] [--no-icp]
"""
import argparse
import os
import pickle
import sys

import numpy as np
import torch

sys.path.insert(0, 'tools')
sys.path.insert(0, 'baselines')
sys.path.insert(0, 'third_party/ScalePluckerNet')
from lib.sim3_solver import Sim3Solver, segments_to_plucker
from solvers import (bartoli_sim3_ransac, line_icp_sim3,
                     line_icp_sim3_6d, point_reduction_sim3)

ap = argparse.ArgumentParser()
ap.add_argument('cache'); ap.add_argument('label')
ap.add_argument('--matchers', default='nn,plucker,plucker_pn')
ap.add_argument('--solvers', default='bartoli,point')
ap.add_argument('--topk', type=int, default=200)
ap.add_argument('--no-icp', action='store_true')
args = ap.parse_args()

cache = pickle.load(open(args.cache, 'rb'))
MATCHERS = args.matchers.split(',')
SOLVERS = args.solvers.split(',')


def rerr(R, Rg):
    return float(np.degrees(np.arccos(np.clip((np.trace(R @ Rg.T) - 1) / 2,
                                              -1, 1))))


# ── PlueckerNet-SE3 (needs CUDA: its graph op hardcodes the cuda device) ────
pluck = None
if any(m.startswith('plucker') for m in MATCHERS):
    if not torch.cuda.is_available():
        print('[no CUDA -> PlueckerNet matchers skipped]')
        MATCHERS = [m for m in MATCHERS if not m.startswith('plucker')]
    else:
        sys.path.insert(0, 'third_party/PlueckerNet')
        from easydict import EasyDict as edict
        from model.model_plucker import PluckerNetKnn as PNet
        cfg = edict(net_lambda=0.1, net_maxiter=30, net_nchannel=128,
                    net_depth=12, GNN_layers=['self', 'cross'] * 6,
                    net_gcnorm=True, net_batchnorm=True, net_knn=10,
                    net_act_pos='post', net_topK=2000)
        pdev = torch.device('cuda', 0)
        pluck = PNet(cfg).to(pdev).eval()
        w = 'third_party/PlueckerNet/output/semantic3D/preTrained/best_val_checkpoint.pth'
        pluck.load_state_dict(torch.load(w, map_location=pdev,
                                         weights_only=False)['state_dict'])
        print(f'[PlueckerNet-SE3 loaded from {w}]')


# ONE canon definition, shared with training and Sim3Solver.matcher_input()
from lib.sim3_solver import canonicalize_sign as canon   # noqa: E402


def matcher_prob(name, p_q, p_r, std2):
    if name == 'nn':
        fq = canon(np.concatenate([p_q[:, :3] / std2, p_q[:, 3:]], 1))
        fr = canon(np.concatenate([p_r[:, :3] / std2, p_r[:, 3:]], 1))
        D = np.linalg.norm(fr[:, None, :] - fq[None, :, :], axis=2)
        nn_q, nn_r = D.argmin(0), D.argmin(1)
        P = np.zeros_like(D)
        q = np.arange(D.shape[1]); mut = nn_r[nn_q] == q
        P[nn_q[mut], q[mut]] = 1.0 / (1.0 + D[nn_q[mut], q[mut]])
        return P
    if name.startswith('plucker'):
        def prep(p):                       # upstream wants [d, m] order
            m, d = p[:, :3].copy(), p[:, 3:]
            if name == 'plucker_pn':
                m = m / (np.median(np.linalg.norm(m, axis=1)) + 1e-9)
            return np.concatenate([d, m], 1).astype(np.float32)
        with torch.no_grad():
            P, _, _ = pluck(torch.from_numpy(prep(p_r)[None]).to(pdev),
                            torch.from_numpy(prep(p_q)[None]).to(pdev))
        return P[0].detach().cpu().numpy().astype(np.float64)
    raise ValueError(name)


def report(tag, rows):
    a = np.array(rows); n = len(a)
    if not n:
        print(f'  {tag:<34} (no results)'); return
    r5, r10 = int((a[:, 1] < 5).sum()), int((a[:, 1] < 10).sum())
    p5 = int(((a[:, 0] < 10) & (a[:, 1] < 5)).sum())
    print(f'  {tag:<34} rot med={np.median(a[:, 1]):7.2f}  <5={r5:2d}/{n} '
          f' <10={r10:2d}/{n}  s med={np.median(a[:, 0]):7.1f}%  '
          f't med={np.median(a[:, 2]):8.3f}  strict@5={p5:2d}/{n}')


print(f'\n===== BASELINE GRID: {args.label}  (N={len(cache)} pairs, '
      f'topk={args.topk}) =====')
results = {}
for mname in MATCHERS:
    rows = {s: [] for s in SOLVERS}
    for lab, d in cache.items():
        solver = Sim3Solver((d['q1'], d['q2']), (d['r1'], d['r2']))
        p_q, p_r = solver.p_q, solver.p_r
        std2 = float(p_q[:, :3].std()) + 1e-6
        P = matcher_prob(mname, p_q, p_r, std2)
        nq = P.shape[1]; k = min(args.topk, int((P > 0).sum()) or 1)
        flat = np.argpartition(P.ravel(), -k)[-k:]
        ir, iq = flat // nq, flat % nq
        plq, plr = p_q[iq].T.astype(float), p_r[ir].T.astype(float)
        mid_q = (solver.q1[iq] + solver.q2[iq]) / 2
        mid_r = (solver.r1[ir] + solver.r2[ir]) / 2
        for sname in SOLVERS:
            if sname == 'bartoli':
                s, R, t, _ = bartoli_sim3_ransac(plq, plr)
            elif sname == 'point':
                s, R, t, _ = point_reduction_sim3(mid_q, mid_r)
            else:
                raise ValueError(sname)
            t = np.asarray(t).reshape(3) / solver.alpha
            rows[sname].append((abs(s - d['s_gt']) / d['s_gt'] * 100,
                                rerr(np.asarray(R), np.asarray(d['R_gt'])),
                                float(np.linalg.norm(t - np.asarray(d['t_gt']).reshape(3)))))
    for sname in SOLVERS:
        report(f'{mname} + {sname}', rows[sname])
        results[(mname, sname)] = rows[sname]

if not args.no_icp:
    rows = []
    for lab, d in cache.items():
        solver = Sim3Solver((d['q1'], d['q2']), (d['r1'], d['r2']))
        s, R, t = line_icp_sim3(solver.p_q.T.astype(float),
                                solver.p_r.T.astype(float),
                                (solver.q1 + solver.q2) / 2,
                                (solver.r1 + solver.r2) / 2)
        t = np.asarray(t).reshape(3) / solver.alpha
        rows.append((abs(s - d['s_gt']) / d['s_gt'] * 100,
                     rerr(np.asarray(R), np.asarray(d['R_gt'])),
                     float(np.linalg.norm(t - np.asarray(d['t_gt']).reshape(3)))))
    report('line-ICP midpoint (no matcher)', rows)
    rows6 = []
    for lab, d in cache.items():
        solver = Sim3Solver((d['q1'], d['q2']), (d['r1'], d['r2']))
        s, R, t = line_icp_sim3_6d(solver.p_q.T.astype(float),
                                   solver.p_r.T.astype(float))
        t = np.asarray(t).reshape(3) / solver.alpha
        rows6.append((abs(s - d['s_gt']) / d['s_gt'] * 100,
                      rerr(np.asarray(R), np.asarray(d['R_gt'])),
                      float(np.linalg.norm(t - np.asarray(d['t_gt']).reshape(3)))))
    report('line-ICP 6D L2 (no matcher)', rows6)
print('  GraffMatch (A4): no released code (arXiv 2212.12745) — not runnable')
print('  TEASER++ (B4b): needs teaserpp_python source build — not installed')
