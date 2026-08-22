"""Full 3-way comparison of the sign-handling modes, matcher-fed + matcher-free."""
import glob, pickle, sys, time
import numpy as np
sys.path.insert(0, 'third_party/ScalePluckerNet')
from lib.sim3_solver import Sim3Solver, solve_sim3
def rerr(R, Rg): return float(np.degrees(np.arccos(np.clip((np.trace(R@Rg.T)-1)/2,-1,1))))
def cache_cases(pkl):
    for _, d in pickle.load(open(pkl,'rb')).items():
        yield d['q1'],d['q2'],d['r1'],d['r2'],d['prob'],200,float(d['s_gt']),np.asarray(d['R_gt']),np.asarray(d['t_gt']).reshape(3)
def corr_cases(pat):
    for f in sorted(glob.glob(pat)):
        d=np.load(f); um=np.unique(d['corr'],axis=0)
        prob=np.zeros((len(d['r1']),len(d['q1'])),np.float32); prob[um[:,1],um[:,0]]=1.0
        yield (d['q1'].astype(float),d['q2'].astype(float),d['r1'].astype(float),d['r2'].astype(float),
               prob,len(um),float(d['s_gt']),np.asarray(d['R_gt']),np.asarray(d['t_gt']).reshape(3))
def run(fn, init, tau, nsamp, seeds):
    P5,MED,R5,R10,SE,TE,TM=[],[],[],[],[],[],[]
    for seed in seeds:
        se_,re_,te_,p5=[],[],[],0
        for q1,q2,r1,r2,prob,topk,s_gt,R_gt,t_gt in fn():
            sv=Sim3Solver((q1,q2),(r1,r2))
            t0=time.perf_counter()
            R,t,s=solve_sim3(sv,prob,topk=topk,tau_deg=tau,skew_min=0.05,nsamp=nsamp,init=init,seed=seed)
            TM.append(time.perf_counter()-t0)
            e=abs(s-s_gt)/s_gt*100; r=rerr(R,R_gt)
            se_.append(e); re_.append(r); te_.append(float(np.linalg.norm(t-t_gt))); p5+=(e<10 and r<5)
        re_=np.asarray(re_); n=len(re_)
        P5.append(p5); MED.append(np.median(re_)); R5.append((re_<5).sum()); R10.append((re_<10).sum())
        SE.append(np.median(se_)); TE.append(np.median(te_))
    return n,np.mean(P5),np.std(P5),np.mean(MED),np.mean(R5),np.mean(R10),np.mean(SE),np.mean(TE),np.mean(TM)*1000
BENCH=[('7S  matcher-fed', lambda: cache_cases('scratchpad_7s_v27.pkl'),2.5,2000,range(8)),
       ('mono matcher-fed',lambda: cache_cases('scratchpad_kitti_monobest_v27.pkl'),3,4000,range(8)),
       ('submap matcher-fed',lambda: cache_cases('scratchpad_kitti_submap_v27.pkl'),3,4000,range(5)),
       ('7S  matcher-free', lambda: corr_cases('test_data/7scenes/noisy_corr_15/*.npz'),8,2000,range(3)),
       ('mono matcher-free',lambda: corr_cases('test_data/kitti/mono_noisy_corr_15/*.npz'),6,4000,range(3)),
       ('submap matcher-free',lambda: corr_cases('test_data/kitti/submap_noisy_corr_15/*.npz'),6,4000,range(3))]
for label,fn,tau,ns,seeds in BENCH:
    print(f'== {label}  (tau={tau}, {len(list(seeds))} seeds)')
    for init in ('hemi','res','2sign'):
        n,p5,sd,med,r5,r10,se,te,ms = run(fn,init,tau,ns,seeds)
        print(f'   {init:6s} n={n:3d}  @5={p5:5.2f}±{sd:.2f}  rot med={med:6.2f}  <5={r5:5.1f}  <10={r10:5.1f}'
              f'  s={se:5.1f}%  t={te:8.3f}  {ms:5.0f}ms')
