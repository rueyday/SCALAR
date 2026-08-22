"""Fixed vs DYNAMIC selection-threshold comparison for G(1,3) and G(2,4).
Fixed = consensus gate hard-set to 16deg. Dynamic (GRASS_DYN_SEL) = per-pair
adaptive gate tau = median + k*(1.4826*MAD) of the provisional-best mode's
inlier residuals, clamped [4deg,16deg]; k = GRASS_DYN_K. Sweeps k to show how
the parameter is chosen. Rotation-only, top-1 mode, L2 refit. 2-sign default.
Usage: eval_rot_dyn_cmp.py <glob> [label]
"""
import glob, os, sys, numpy as np, torch
sys.path.insert(0, 'third_party/ScalePluckerNet')
from lib.sim3_solver import Sim3Solver

THRESH_DEG = 16.0
METRICS = [('G(1,3)', 'g13'), ('G(2,4)', 'g24')]
# config = (label, dyn?, k)
CONFIGS = [('fixed 16deg', False, None), ('dyn k=1.0', True, 1.0),
           ('dyn k=1.5', True, 1.5), ('dyn k=2.0', True, 2.0),
           ('dyn k=2.5', True, 2.5), ('dyn k=3.0', True, 3.0)]

def rerr(R, Rg):
    return float(np.degrees(np.arccos(np.clip((np.trace(R @ Rg.T) - 1) / 2, -1, 1))))

pat = sys.argv[1]; label = sys.argv[2] if len(sys.argv) > 2 else pat
files = [f for f in sorted(glob.glob(pat)) if len(np.load(f)['corr']) >= 4]
# preload solvers + matched plucker once (reused across configs)
cases = []
for f in files:
    d = np.load(f)
    s = Sim3Solver((d['q1'], d['q2']), (d['r1'], d['r2']), device=torch.device('cpu'))
    cases.append((s, d['corr'], d['R_gt']))

def run(metric_key, dyn, k):
    os.environ['GRASS_SCORE'] = metric_key
    if dyn:
        os.environ['GRASS_DYN_SEL'] = '1'; os.environ['GRASS_DYN_K'] = str(k)
    else:
        os.environ.pop('GRASS_DYN_SEL', None)
    e = []
    for s, corr, R_gt in cases:
        out = s.grass_ransac_rotation(s.p_q[corr[:, 0]].T.astype(float),
                                      s.p_r[corr[:, 1]].T.astype(float),
                                      thresh_deg=THRESH_DEG, n_modes=12, seed=0)
        e.append(rerr(out[0][0], R_gt))
    return np.array(e)

n = len(cases)
print(f"\n=== {label}   n={n}   2-sign, top-1 mode, L2 refit ===")
print(f"tau_dyn = median + k*sigma_robust of provisional-best inlier residuals "
      f"(sigma_robust=1.4826*MAD), clamped [4,16]deg\n")
for mname, mkey in METRICS:
    print(f"--- {mname} ---")
    print(f"{'config':<14}{'med e_R':>9}{'<5deg':>8}{'<10deg':>8}")
    for cname, dyn, k in CONFIGS:
        a = run(mkey, dyn, k)
        print(f"{cname:<14}{np.median(a):>9.2f}{int((a<5).sum()):>5}/{n}"
              f"{int((a<10).sum()):>5}/{n}", flush=True)
    print()
