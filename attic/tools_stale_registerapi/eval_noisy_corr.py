"""Eval register() on the fixed noisy_corr_20 dataset. SOLVER_BS env = bound_scale.
LIMIT env caps #cases (quick subset). GPU-free (CPU solver)."""
import glob, os, sys, numpy as np, torch
sys.path.insert(0,'third_party/ScalePluckerNet')
from lib.sim3_solver import Sim3Solver
def rerr(R,Rg): return float(np.degrees(np.arccos(np.clip((np.trace(R@Rg.T)-1)/2,-1,1))))
bs=bool(int(os.environ.get('SOLVER_BS','0'))); lim=int(os.environ.get('LIMIT','0'))
fs=sorted(glob.glob('test_data/7scenes/noisy_corr_20/*.npz'))
if lim>0: fs=fs[:lim]
rows=[]
for f in fs:
    d=np.load(f); q1,q2,r1,r2=d['q1'],d['q2'],d['r1'],d['r2']
    R_gt,s_gt,mix=d['R_gt'],float(d['s_gt']),d['corr']
    prob=np.zeros((len(r1),len(q1)),np.float32); prob[mix[:,1],mix[:,0]]=1.0
    solver=Sim3Solver((q1,q2),(r1,r2),device=torch.device('cpu'))
    s,R,t,_=solver.register(prob=torch.from_numpy(prob),bound_scale=bs)
    if s is None: se,re=999.,999.
    else: se=abs(s-s_gt)/s_gt*100; re=rerr(R,R_gt)
    rows.append((se,re))
a=np.array(rows); n=len(a)
print(f"noisy_corr_20 (20% inlier)  bound_scale={bs}  n={n}")
print(f"  med e_s={np.median(a[:,0]):.1f}%  med e_R={np.median(a[:,1]):.2f}deg  "
      f"@5={int(((a[:,0]<10)&(a[:,1]<5)).sum())}/{n}  @10={int(((a[:,0]<10)&(a[:,1]<10)).sum())}/{n}")
