"""Full Sim(3) eval with a SIMPLE GLOBAL LS (t,s) over all direction-inliers
(GRASS_TS_GLOBAL=1) instead of the 3-line propose-and-verify. Reports, per set:
median e_R, <5deg count, median t error (m), median s error (%). Rotation = shipped
grass (2-sign, refit k_r=2). polish off by default (POLISH=1 to add). GPU-free.
Usage: eval_sim3_global.py <glob> <label>
"""
import glob, os, sys, numpy as np, torch
sys.path.insert(0, 'third_party/ScalePluckerNet')
from lib.sim3_solver import Sim3Solver
os.environ['GRASS_TS_GLOBAL'] = '1'                     # global LS (t,s) on inliers
polish = bool(os.environ.get('POLISH'))
def rerr(R, Rg):
    return float(np.degrees(np.arccos(np.clip((np.trace(R @ Rg.T) - 1) / 2, -1, 1))))
pat = sys.argv[1]; label = sys.argv[2] if len(sys.argv) > 2 else pat
eR, eT, eS = [], [], []
for f in sorted(glob.glob(pat)):
    d = np.load(f)
    q1, q2, r1, r2 = d['q1'], d['q2'], d['r1'], d['r2']
    R_gt, s_gt, t_gt, corr = d['R_gt'], float(d['s_gt']), d['t_gt'].reshape(3), d['corr']
    if len(corr) < 4:
        continue
    prob = np.zeros((len(r1), len(q1)), np.float32); prob[corr[:, 1], corr[:, 0]] = 1.0
    solver = Sim3Solver((q1, q2), (r1, r2), device=torch.device('cpu'))
    s, R, t, _ = solver.register(prob=torch.from_numpy(prob), polish=polish)
    if s is None:
        eR.append(999.); eT.append(999.); eS.append(999.); continue
    eR.append(rerr(R, R_gt))
    eT.append(float(np.linalg.norm(np.asarray(t).reshape(3) - t_gt)))
    eS.append(abs(s - s_gt) / s_gt * 100)
eR, eT, eS = map(np.array, (eR, eT, eS)); n = len(eR)
print(f"\n=== {label}   n={n}   SIMPLE GLOBAL LS (t,s), polish={polish} ===")
print(f"  median e_R = {np.median(eR):.2f} deg")
print(f"  <5deg      = {int((eR<5).sum())}/{n}")
print(f"  median e_t = {np.median(eT):.3f} m")
print(f"  median e_s = {np.median(eS):.1f} %")
