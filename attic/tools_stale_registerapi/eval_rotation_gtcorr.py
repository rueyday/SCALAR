"""Rotation-only eval on GT correspondences (oracle), NO final polish.
register(polish=False) — keeps the grass mode refit, drops the joint R,s,t
post-refinement. Reports rotation median / <5 / <10 (NOT scale-gated).
Arg: dataset glob. SOLVER_BS env = bound_scale. GPU-free (CPU)."""
import glob, os, sys, numpy as np, torch
sys.path.insert(0,'third_party/ScalePluckerNet')
from lib.sim3_solver import Sim3Solver
def rerr(R,Rg): return float(np.degrees(np.arccos(np.clip((np.trace(R@Rg.T)-1)/2,-1,1))))
bs=bool(int(os.environ.get('SOLVER_BS','0')))
pat=sys.argv[1]; name=sys.argv[2] if len(sys.argv)>2 else pat
errs=[]
for f in sorted(glob.glob(pat)):
    d=np.load(f); q1,q2,r1,r2=d['q1'],d['q2'],d['r1'],d['r2']
    R_gt,corr=d['R_gt'],d['corr']
    if len(corr)<4: continue
    prob=np.zeros((len(r1),len(q1)),np.float32); prob[corr[:,1],corr[:,0]]=1.0
    solver=Sim3Solver((q1,q2),(r1,r2),device=torch.device('cpu'))
    s,R,t,_=solver.register(prob=torch.from_numpy(prob),bound_scale=bs,polish=False)
    errs.append(rerr(R,R_gt) if R is not None else 999.)
a=np.array(errs); n=len(a)
print(f"{name}  bound_scale={bs}  n={n}  ROTATION-ONLY (no polish)")
print(f"  med e_R={np.median(a):.2f}deg   <5={int((a<5).sum())}/{n}   <10={int((a<10).sum())}/{n}")
