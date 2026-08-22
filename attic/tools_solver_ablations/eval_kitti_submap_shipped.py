"""Submap localization with the SHIPPED unified solver (solve_sim3_unified),
over the quarters kept by build_kitti_submap_gt_corr.py (submap_gt_corr/*.npz
— the single source of truth for span lines, span GT and inclusion).

Each submap is scrambled into its own local frame (random rotation +
log-uniform scale in [0.5, 3], rng(100+quarter) — same convention as
eval_kitti_submap.py) before matching, so the scale ambiguity is real.

The query is extent-ratio prenormalized before the solver (the lib's
candidate-scale clamp is hardcoded (0.05, 20); composed submap true scales
reach ~80) and the estimate is rescaled back — correspondences and the
matcher prob are invariant to a global query scaling (moment whitening).

Env: TOPK(200) NSAMP(4000) G24_TAUS(1,2) REFIT_TAU(4) G24_RB(1) REFINE_TOL (retuned 2026-08-14).
Usage: eval_kitti_submap_shipped.py <ckpt> [--dir test_data/kitti/submap_gt_corr]
"""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, 'tools'); sys.path.insert(0, 'third_party/ScalePluckerNet')
from eval_registration_gt import load_network, segments_to_plucker
from lib.sim3_solver import Sim3Solver, solve_sim3_unified
import os as _os
if _os.environ.get("SIGN_SEARCH"):
    from solver_signsearch import solve_sim3_unified_ss as solve_sim3_unified

TOPK = int(os.environ.get('TOPK', '200'))
NSAMP = int(os.environ.get('NSAMP', '4000'))
TAUS = tuple(float(x) for x in os.environ.get('G24_TAUS', '1,2').split(','))
REFIT_TAU = float(os.environ.get('REFIT_TAU', '4'))
G24_RB = float(os.environ.get('G24_RB', '1'))
RTOL = float(os.environ.get('REFINE_TOL', '1e-4'))


def rerr(R, Rg):
    return float(np.degrees(np.arccos(np.clip((np.trace(R @ Rg.T) - 1) / 2,
                                              -1, 1))))


def extent(a1, a2):
    p0 = (np.asarray(a1) + np.asarray(a2)) / 2
    c = np.median(p0, 0)
    return float(np.median(np.linalg.norm(p0 - c, axis=1))) + 1e-9


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('ckpt')
    ap.add_argument('--dir', default='test_data/kitti/submap_gt_corr')
    ap.add_argument('--scale', type=float, default=0.0,
                    help='fixed scramble scale (0 = log-uniform [0.5, 3])')
    args = ap.parse_args()

    dev = torch.device('cpu')
    model = load_network(args.ckpt, dev)
    kept = [ln.split()[0] for ln in open(os.path.join(args.dir, 'index.txt'))
            if not ln.startswith('#') and ln.split()[1] == 'keep']
    print(f"UNIFIED submap eval | TOPK={TOPK} NSAMP={NSAMP} TAUS={TAUS} "
          f"REFIT_TAU={REFIT_TAU}  n_submaps={len(kept)}")
    RES = []
    for tag in kept:
        seq, qq = tag.split('/')
        qi = int(qq[1:]) - 1
        g = np.load(os.path.join(args.dir, f'{seq}_Q{qi + 1}.npz'))
        q1, q2 = g['q1'].astype(np.float64), g['q2'].astype(np.float64)
        r1, r2 = g['r1'].astype(np.float64), g['r2'].astype(np.float64)
        s_g, R_g = float(g['s_gt']), np.asarray(g['R_gt'])
        t_g = np.asarray(g['t_gt']).reshape(3)
        traj = g['traj'].astype(np.float64)
        if len(q1) > 400:
            k = np.random.default_rng(1).choice(len(q1), 400, replace=False)
            q1, q2 = q1[k], q2[k]
        # scramble into a local frame (convention of eval_kitti_submap.py)
        srng = np.random.default_rng(100 + qi)
        A = srng.normal(size=(3, 3))
        Q, Rz = np.linalg.qr(A)
        Q *= np.sign(np.diag(Rz))
        if np.linalg.det(Q) < 0:
            Q[:, 0] *= -1
        s_r = (args.scale if args.scale > 0
               else float(np.exp(srng.uniform(np.log(0.5), np.log(3.0)))))
        c = traj.mean(0)
        scr = lambda p: (s_r * (Q @ (p - c).T)).T
        q1s, q2s = scr(q1), scr(q2)
        s_c = s_g / s_r
        R_c = R_g @ Q.T
        t_c = s_g * (R_g @ c) + t_g

        gamma = extent(r1, r2) / extent(q1s, q2s)
        solver = Sim3Solver((q1s * gamma, q2s * gamma), (r1, r2), device=dev)
        p_q = segments_to_plucker(q1s * gamma * solver.alpha,
                                  q2s * gamma * solver.alpha)
        p_r = segments_to_plucker(r1 * solver.alpha, r2 * solver.alpha)
        std2 = float(p_q[:, :3].std()) + 1e-6
        nrm = lambda x: np.concatenate([x[:, :3] / std2, x[:, 3:]],
                                       1).astype(np.float32)
        with torch.no_grad():
            prob, _, _ = model(torch.from_numpy(nrm(p_r)[None]).to(dev),
                               torch.from_numpy(nrm(p_q)[None]).to(dev))
        prob = prob[0].cpu().numpy().astype(np.float32)

        R, t, s = solve_sim3_unified(solver, prob, topk=TOPK, nsamp=NSAMP,
                                     taus=TAUS, refit_tau_deg=REFIT_TAU,
                                     refine_rb_deg=G24_RB, refine_tol=RTOL)
        s = s * gamma
        se = abs(s - s_c) / s_c * 100
        re = rerr(R, R_c)
        te = float(np.linalg.norm(np.asarray(t) - t_c))
        ok = "PASS" if (se < 10 and re < 5) else "fail"
        print(f'  {tag}: scramble s={s_r:.2f} (true {s_c:.2f})  '
              f's_err={se:6.1f}%  rot={re:6.2f}  t={te:7.2f}m  [{ok}]',
              flush=True)
        RES.append((se, re, te))

    RES = np.array(RES); n = len(RES)
    if n:
        r5 = int((RES[:, 1] < 5).sum()); r10 = int((RES[:, 1] < 10).sum())
        p5 = int(((RES[:, 0] < 10) & (RES[:, 1] < 5)).sum())
        p10 = int(((RES[:, 0] < 10) & (RES[:, 1] < 10)).sum())
        print(f"\n  N={n}  rot med={np.median(RES[:,1]):.2f} "
              f"mean={RES[:,1].mean():.2f} deg  <5deg={r5}/{n}  <10deg={r10}/{n}")
        print(f"  s_err med={np.median(RES[:,0]):.1f}% mean={RES[:,0].mean():.1f}%"
              f"  t_err med={np.median(RES[:,2]):.2f}m mean={RES[:,2].mean():.2f}m")
        print(f"  strict(e_s<10 & e_R<5)={p5}/{n}  loose(e_s<10 & e_R<10)={p10}/{n}")


if __name__ == '__main__':
    main()
