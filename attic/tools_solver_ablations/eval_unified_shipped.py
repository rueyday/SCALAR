"""SHIPPED unified Sim(3) solver on real v19 matcher prob (cached). Thin wrapper on
lib.sim3_solver.solve_sim3_unified: ONE 3-line hemisphere RANSAC -> G(2,4) filter (1,2 deg)
-> strict G(2,4) inlier gate (6 deg) -> G(2,4)-manifold refine (kernel 2 deg). Reports
success + per-pair compute time. Works on 7-Scenes or KITTI caches.
Env: TOPK(200) NSAMP(4000) G24_TAUS(1,2) REFIT_TAU(4) G24_RB(1) — retuned 2026-08-14 on the
regenerated benchmark (drift-corrected gt_corr, mono_best).  REFIT_TAU=0 disables refine.
Usage: eval_unified_shipped.py <cache.pkl>
"""
import os, sys, time, pickle, numpy as np, torch
sys.path.insert(0, 'third_party/ScalePluckerNet')
from lib.sim3_solver import Sim3Solver, solve_sim3_unified
TOPK = int(os.environ.get('TOPK', '200')); NSAMP = int(os.environ.get('NSAMP', '4000'))
TAUS = tuple(float(x) for x in os.environ.get('G24_TAUS', '1,2').split(','))
REFIT_TAU = float(os.environ.get('REFIT_TAU', '4')); G24_RB = float(os.environ.get('G24_RB', '1')); RTOL = float(os.environ.get('REFINE_TOL', '1e-4'))
# SNORM=1: extent-ratio scale prenorm of the QUERY before the solver. The lib's
# candidate-scale sanity clamp is hardcoded (0.05, 20) and KITTI mono_best true
# scales reach ~39 (submap-composed ~80) — prenorm brings the residual scale to
# O(1) so the clamp never rejects the truth; the estimate is rescaled back.
# Correspondences (and the cached prob) are unaffected by a global query scaling.
SNORM = bool(int(os.environ.get('SNORM', '0')))
def _extent(a1, a2):
    p0 = (np.asarray(a1) + np.asarray(a2)) / 2
    c = np.median(p0, 0)
    return float(np.median(np.linalg.norm(p0 - c, axis=1))) + 1e-9
def rerr(R, Rg): return float(np.degrees(np.arccos(np.clip((np.trace(R@Rg.T)-1)/2, -1, 1))))
cache = pickle.load(open(sys.argv[1], 'rb'))
rmode = "NO refine" if REFIT_TAU <= 0 else f"refine(gate {REFIT_TAU:.0f}deg, rb {G24_RB:.0f}deg)"
print(f"UNIFIED 3L-hemi + G(2,4) filter {TAUS} + {rmode} | TOPK={TOPK} NSAMP={NSAMP}")
SE, RE, TE, TM, p5, p10 = [], [], [], [], 0, 0
for seq, d in cache.items():
    gamma = (_extent(d['r1'], d['r2']) / _extent(d['q1'], d['q2'])) if SNORM else 1.0
    solver = Sim3Solver((d['q1'] * gamma, d['q2'] * gamma),
                        (d['r1'], d['r2']), device=torch.device('cpu'))
    t0 = time.perf_counter()
    R, t, s = solve_sim3_unified(solver, d['prob'], topk=TOPK, nsamp=NSAMP, taus=TAUS,
                                 refit_tau_deg=REFIT_TAU, refine_rb_deg=G24_RB, refine_tol=RTOL)
    dt = time.perf_counter() - t0
    s = s * gamma
    se = abs(s-d['s_gt'])/d['s_gt']*100; re = rerr(R, d['R_gt']); te = float(np.linalg.norm(t-d['t_gt']))
    SE.append(se); RE.append(re); TE.append(te); TM.append(dt)
    ok5 = se < 10 and re < 5; p5 += ok5; p10 += (se < 10 and re < 10)
    print(f"  {seq:18s}: s_err={se:6.1f}%  rot={re:6.2f}  t={te:6.2f}m  {dt*1000:6.0f}ms  [{'PASS' if ok5 else 'fail'}]")
n = len(SE)
print(f"\n  N={n}  @5={p5}/{n}  @10={p10}/{n}  med e_s={np.median(SE):.1f}%  e_R={np.median(RE):.2f}  e_t={np.median(TE):.3f}m")
print(f"  compute: mean {np.mean(TM)*1000:.0f} ms/pair  (median {np.median(TM)*1000:.0f} ms)")
