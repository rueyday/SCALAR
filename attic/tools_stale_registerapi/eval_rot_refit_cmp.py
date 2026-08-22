"""Two-threshold study: loose RANSAC SELECT gate (16deg) + STRICTER refit gate.
Selection stays at 16deg (catch all inliers for robust mode-finding); the Horn
refit is re-done on only the tightest direction-inliers (refit gate << 16deg).
Sweeps the refit strictness to test whether ONE refit setting transfers across
7-Scenes (indoor) and KITTI (outdoor). Rotation-only, top-1, 2-sign default.
Usage: eval_rot_refit_cmp.py <glob> [label] [metric=g24]
"""
import glob, os, sys, numpy as np, torch
sys.path.insert(0, 'third_party/ScalePluckerNet')
from lib.sim3_solver import Sim3Solver

THRESH_DEG = 16.0
metric = sys.argv[3] if len(sys.argv) > 3 else 'g24'
# (label, env-overrides)  selection is always fixed 16deg (GRASS_DYN_SEL unset)
CONFIGS = [
    ('no refit',              {'GRASS_NOREFIT': '1'}),
    ('refit=select 16deg',    {'GRASS_FIXEDREFIT': '1', 'GRASS_REFIT_DEG': '16'}),
    ('refit fixed 10deg',     {'GRASS_FIXEDREFIT': '1', 'GRASS_REFIT_DEG': '10'}),
    ('refit fixed 8deg',      {'GRASS_FIXEDREFIT': '1', 'GRASS_REFIT_DEG': '8'}),
    ('refit fixed 6deg',      {'GRASS_FIXEDREFIT': '1', 'GRASS_REFIT_DEG': '6'}),
    ('refit fixed 4deg',      {'GRASS_FIXEDREFIT': '1', 'GRASS_REFIT_DEG': '4'}),
    ('refit dyn k=1 (ship)',  {}),                       # shipped adaptive refit
]
CLEAR = ['GRASS_NOREFIT', 'GRASS_FIXEDREFIT', 'GRASS_REFIT_DEG', 'GRASS_DYN_SEL']

def rerr(R, Rg):
    return float(np.degrees(np.arccos(np.clip((np.trace(R @ Rg.T) - 1) / 2, -1, 1))))

pat = sys.argv[1]; label = sys.argv[2] if len(sys.argv) > 2 else pat
files = [f for f in sorted(glob.glob(pat)) if len(np.load(f)['corr']) >= 4]
cases = []
for f in files:
    d = np.load(f)
    s = Sim3Solver((d['q1'], d['q2']), (d['r1'], d['r2']), device=torch.device('cpu'))
    cases.append((s, d['corr'], d['R_gt']))
n = len(cases)
os.environ['GRASS_SCORE'] = metric

print(f"\n=== {label}   metric={metric}   n={n}   select=16deg fixed, 2-sign, top-1 ===")
print(f"{'refit config':<22}{'med e_R':>9}{'<5deg':>8}{'<10deg':>8}")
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
    print(f"{cname:<22}{np.median(a):>9.2f}{int((a<5).sum()):>5}/{n}"
          f"{int((a<10).sum()):>5}/{n}", flush=True)
