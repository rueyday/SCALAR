"""Rotation consensus-metric comparison (SVD hypotheses + shared L2 inlier refit).
Compares the mode-SELECTION metric only, all sharing thresh_deg=16 and the same
Horn refit: SVD+L2 (sign-variant dir), SVD+G(1,3) (sign-inv dir), SVD+G(2,4)
(affine position+dir). Takes the top-1 scored grass mode (no whole-map verify,
no t,s, no polish) → pure rotation. GPU-free.
Usage: eval_rot_metric_cmp.py <glob> [label]   (env GRASS_NSAMP optional)
"""
import glob, os, sys, time, numpy as np, torch
sys.path.insert(0, 'third_party/ScalePluckerNet')
from lib.sim3_solver import Sim3Solver

THRESH_DEG = 16.0                      # HARD-CODED, identical across all metrics
MODES = [('SVD+L2', 'l2'), ('SVD+G(1,3)', 'g13'), ('SVD+G(2,4)', 'g24')]

def rerr(R, Rg):
    return float(np.degrees(np.arccos(np.clip((np.trace(R @ Rg.T) - 1) / 2, -1, 1))))

pat = sys.argv[1]; label = sys.argv[2] if len(sys.argv) > 2 else pat
files = sorted(glob.glob(pat))
errs = {k: [] for _, k in MODES}
tsum = {k: 0.0 for _, k in MODES}
for f in files:
    d = np.load(f)
    q1, q2, r1, r2 = d['q1'], d['q2'], d['r1'], d['r2']
    R_gt, corr = d['R_gt'], d['corr']
    if len(corr) < 4:
        continue
    solver = Sim3Solver((q1, q2), (r1, r2), device=torch.device('cpu'))
    pl_q = solver.p_q[corr[:, 0]].T.astype(float)   # (6, K) matched query
    pl_r = solver.p_r[corr[:, 1]].T.astype(float)   # (6, K) matched ref
    for _, key in MODES:
        os.environ['GRASS_SCORE'] = key
        t0 = time.perf_counter()
        out = solver.grass_ransac_rotation(pl_q, pl_r, thresh_deg=THRESH_DEG,
                                           n_modes=12, seed=0)
        tsum[key] += time.perf_counter() - t0
        R = out[0][0]                                # top-1 scored mode (refit)
        errs[key].append(rerr(R, R_gt))

n = len(errs[MODES[0][1]])
nsign = '4' if os.environ.get('GRASS_4SIGN') else '2'
print(f"\n=== {label}   n={n}   thresh={THRESH_DEG:g}deg   {nsign}-sign combos   top-1 mode, L2 refit ===")
print(f"{'method':<12}  {'med e_R':>8}  {'<5deg':>7}  {'<10deg':>7}  {'ms/pair':>9}")
for name, key in MODES:
    a = np.array(errs[key])
    print(f"{name:<12}  {np.median(a):7.2f}   {int((a<5).sum()):>3}/{n}   "
          f"{int((a<10).sum()):>3}/{n}   {1000*tsum[key]/n:8.1f}")
