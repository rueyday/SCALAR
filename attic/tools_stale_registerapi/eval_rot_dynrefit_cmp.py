"""DYNAMIC refit-gate strictness study. Selection fixed 16deg; refit gate is the
per-pair adaptive gate tau_refit = clip(median + k_r*(1.4826*MAD), floor, 16deg)
on the mode's direction-inliers. Sweeps k_r (GRASS_ADAPT_K) and the floor
(GRASS_ADAPT_FLOOR) -- a *customized* strict gate that only tightens where the
pair's own residuals are tight. Compares to the loose (refit=select 16deg) ref.
Rotation-only, top-1, 2-sign. Usage: <glob> [label] [metric=g24]
"""
import glob, os, sys, numpy as np, torch
sys.path.insert(0, 'third_party/ScalePluckerNet')
from lib.sim3_solver import Sim3Solver
THRESH_DEG = 16.0
metric = sys.argv[3] if len(sys.argv) > 3 else 'g24'
CONFIGS = [   # (label, env)   selection stays fixed 16deg
    ('refit loose =16deg',   {'GRASS_FIXEDREFIT': '1', 'GRASS_REFIT_DEG': '16'}),
    ('refit dyn kr=2.0 fl6', {'GRASS_ADAPT_K': '2.0', 'GRASS_ADAPT_FLOOR': '6'}),
    ('refit dyn kr=1.0 fl6', {'GRASS_ADAPT_K': '1.0', 'GRASS_ADAPT_FLOOR': '6'}),
    ('refit dyn kr=0.5 fl6', {'GRASS_ADAPT_K': '0.5', 'GRASS_ADAPT_FLOOR': '6'}),
    ('refit dyn kr=1.0 fl4', {'GRASS_ADAPT_K': '1.0', 'GRASS_ADAPT_FLOOR': '4'}),
    ('refit dyn kr=0.5 fl4', {'GRASS_ADAPT_K': '0.5', 'GRASS_ADAPT_FLOOR': '4'}),
    ('refit dyn kr=0.0 fl4', {'GRASS_ADAPT_K': '0.0', 'GRASS_ADAPT_FLOOR': '4'}),
]
CLEAR = ['GRASS_NOREFIT', 'GRASS_FIXEDREFIT', 'GRASS_REFIT_DEG',
         'GRASS_DYN_SEL', 'GRASS_ADAPT_K', 'GRASS_ADAPT_FLOOR']
def rerr(R, Rg):
    return float(np.degrees(np.arccos(np.clip((np.trace(R @ Rg.T) - 1) / 2, -1, 1))))
pat = sys.argv[1]; label = sys.argv[2] if len(sys.argv) > 2 else pat
files = [f for f in sorted(glob.glob(pat)) if len(np.load(f)['corr']) >= 4]
cases = []
for f in files:
    d = np.load(f)
    s = Sim3Solver((d['q1'], d['q2']), (d['r1'], d['r2']), device=torch.device('cpu'))
    cases.append((s, d['corr'], d['R_gt']))
n = len(cases); os.environ['GRASS_SCORE'] = metric
print(f"\n=== {label}   metric={metric}   n={n}   select=16deg, DYNAMIC refit, 2-sign, top-1 ===")
print(f"{'config':<24}{'med e_R':>9}{'<5deg':>8}{'<10deg':>8}")
for cname, envs in CONFIGS:
    for k in CLEAR:
        os.environ.pop(k, None)
    os.environ.update(envs)
    e = []
    for s, corr, R_gt in cases:
        out = s.grass_ransac_rotation(s.p_q[corr[:, 0]].T.astype(float),
                                      s.p_r[corr[:, 1]].T.astype(float),
                                      thresh_deg=THRESH_DEG, n_modes=12, seed=0)
        e.append(rerr(out[0][0], R_gt))
    a = np.array(e)
    print(f"{cname:<24}{np.median(a):>9.2f}{int((a<5).sum()):>5}/{n}"
          f"{int((a<10).sum()):>5}/{n}", flush=True)
