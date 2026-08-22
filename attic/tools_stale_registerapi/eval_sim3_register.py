"""Full register() Sim(3) on the noisy_corr sets — the shipped minimal-set
propose-and-verify. GRASS_TS_NLINE controls the minimal set size (2 or 3).
Reports median e_R / <5deg / median e_t(m) / median e_s(%). GPU-free.
Usage: eval_sim3_register.py <glob> <label>
"""
import glob, os, sys, numpy as np, torch
sys.path.insert(0, 'third_party/ScalePluckerNet')
from lib.sim3_solver import Sim3Solver
def rerr(R, Rg): return float(np.degrees(np.arccos(np.clip((np.trace(R@Rg.T)-1)/2,-1,1))))
pat, label = sys.argv[1], sys.argv[2]
nl = os.environ.get('GRASS_TS_NLINE', '3')
eR, eT, eS = [], [], []
for f in sorted(glob.glob(pat)):
    d = np.load(f); corr = d['corr']
    R_gt, s_gt, t_gt = d['R_gt'], float(d['s_gt']), d['t_gt'].reshape(3)
    prob = np.zeros((len(d['r1']), len(d['q1'])), np.float32); prob[corr[:,1], corr[:,0]] = 1.0
    solver = Sim3Solver((d['q1'], d['q2']), (d['r1'], d['r2']), device=torch.device('cpu'))
    s, R, t, _ = solver.register(prob=torch.from_numpy(prob))
    if s is None: eR.append(999.); eT.append(999.); eS.append(999.); continue
    eR.append(rerr(R, R_gt)); eT.append(float(np.linalg.norm(np.asarray(t).reshape(3)-t_gt)))
    eS.append(abs(s - s_gt)/s_gt*100)
eR, eT, eS = map(np.array, (eR, eT, eS)); n = len(eR)
print(f"{label:<12} NLINE={nl}  n={n}  med e_R={np.median(eR):.2f}  "
      f"<5={int((eR<5).sum())}/{n}  med e_t={np.median(eT):.3f}m  med e_s={np.median(eS):.1f}%")
