"""Sign handling A/B: hemi / res / res2 (gap gate) / resa (ANGLE gate) / 2sign,
incl. the scrambled large-rotation regime where the hemisphere canon degrades."""
import glob, pickle, sys, time
import numpy as np
sys.path.insert(0, 'third_party/ScalePluckerNet')
from lib.sim3_solver import Sim3Solver, solve_sim3
def rerr(R,Rg): return float(np.degrees(np.arccos(np.clip((np.trace(R@Rg.T)-1)/2,-1,1))))
def randR(rng):
    Q,_=np.linalg.qr(rng.standard_normal((3,3))); return Q*np.sign(np.linalg.det(Q))
def cache_cases(pkl, scramble=False, seed=7):
    rng=np.random.default_rng(seed)
    for _,d in pickle.load(open(pkl,'rb')).items():
        q1,q2,R_gt=d['q1'],d['q2'],np.asarray(d['R_gt'])
        if scramble:
            S=randR(rng); q1=(S@np.asarray(q1).T).T; q2=(S@np.asarray(q2).T).T; R_gt=R_gt@S.T
        yield q1,q2,d['r1'],d['r2'],d['prob'],200,float(d['s_gt']),R_gt,np.asarray(d['t_gt']).reshape(3)
def corr_cases(pat):
    for f in sorted(glob.glob(pat)):
        d=np.load(f); um=np.unique(d['corr'],axis=0)
        prob=np.zeros((len(d['r1']),len(d['q1'])),np.float32); prob[um[:,1],um[:,0]]=1.0
        yield (d['q1'].astype(float),d['q2'].astype(float),d['r1'].astype(float),d['r2'].astype(float),
               prob,len(um),float(d['s_gt']),np.asarray(d['R_gt']),np.asarray(d['t_gt']).reshape(3))
def run(fn,init,tau,ns,seeds,gap=0.15,ang=75.0):
    P5,MED,R5,TM=[],[],[],[]
    for seed in seeds:
        re_,p5=[],0
        for q1,q2,r1,r2,prob,topk,s_gt,R_gt,t_gt in fn():
            sv=Sim3Solver((q1,q2),(r1,r2)); t0=time.perf_counter()
            R,t,s=solve_sim3(sv,prob,topk=topk,tau_deg=tau,skew_min=0.05,nsamp=ns,
                             init=init,res_gap=gap,res_ang=ang,seed=seed)
            TM.append(time.perf_counter()-t0)
            e=abs(s-s_gt)/s_gt*100; r=rerr(R,R_gt); re_.append(r); p5+=(e<10 and r<5)
        re_=np.asarray(re_); P5.append(p5); MED.append(np.median(re_)); R5.append((re_<5).sum())
    return len(re_),np.mean(P5),np.std(P5),np.mean(MED),np.mean(R5),np.mean(TM)*1000
BENCH=[('7S matcher-fed',    lambda: cache_cases('scratchpad_7s_v27.pkl'),2.5,2000,range(8)),
       ('7S SCRAMBLED',      lambda: cache_cases('scratchpad_7s_v27.pkl',True),2.5,2000,range(5)),
       ('7S matcher-free',   lambda: corr_cases('test_data/7scenes/noisy_corr_15/*.npz'),8,2000,range(3)),
       ('mono matcher-free', lambda: corr_cases('test_data/kitti/mono_noisy_corr_15/*.npz'),6,4000,range(3))]
for label,fn,tau,ns,seeds in BENCH:
    print(f'== {label}')
    for init,par in [('hemi',0),('res',0),('resa',85),('resa',80),('resa',75),
                     ('resa',70),('resa',60),('res2',0.8),('2sign',0)]:
        n,p5,sd,med,r5,ms = run(fn,init,tau,ns,seeds,gap=par,ang=par)
        tag=(f'resa(a={par})' if init=='resa' else
             f'res2(g={par})' if init=='res2' else init)
        print(f'   {tag:12s} n={n:3d} @5={p5:6.2f}±{sd:.2f}  rot med={med:6.2f}  <5={r5:5.1f}  {ms:5.0f}ms')
