"""
Globally-optimal ROBUST rotation (BnB over SO(3)) on v17's *matcher* correspondences,
to test whether a better (offline) solver can rescue the failing pairs — i.e. whether
the matcher is giving good-enough answers. Uses a truncated direction-consensus cost
(sign-invariant, no centering needed, robust to the matcher's outliers): for the
top-K predicted pairs, minimise sum_i min( angle(R d_q_i, d_r_i)^2, tau^2 ). BnB
certifies the global optimum; then (t,s) LS on the direction-inliers.
Positive controls: chess05, stairs04 (v17 SOLVES these online). Failing: stairs02, stairs03.
"""
import os, sys, glob, heapq
import numpy as np, torch
sys.path.insert(0,'tools'); sys.path.insert(0,'third_party/ScalePluckerNet')
from analyze_real_noise import read_db, load_segments
from eval_registration_gt import load_network, segments_to_plucker
from lib.sim3_solver import Sim3Solver
dev=torch.device('cuda')

def _expm(w):
    a=np.linalg.norm(w)
    if a<1e-12: return np.eye(3)
    k=w/a; K=np.array([[0,-k[2],k[1]],[k[2],0,-k[0]],[-k[1],k[0],0]])
    return np.eye(3)+np.sin(a)*K+(1-np.cos(a))*(K@K)

def bnb_robust_dir(dq, dr, tau=np.radians(8.0), max_nodes=40000, tol=0.02):
    """dq,dr: (N,3) matched query/ref unit directions (sign-arbitrary)."""
    def resid(R):                         # (N,) sign-invariant angular residual
        c=np.abs(np.einsum('ij,ij->i',(R@dq.T).T, dr)).clip(0,1); return np.arccos(c)
    def cost(R): return float(np.minimum(resid(R)**2, tau**2).sum())
    best=np.inf; bestR=np.eye(3); pq=[]; cnt=0
    def push(wc,h):
        nonlocal cnt,best,bestR
        R=_expm(wc); a=resid(R); fc=float(np.minimum(a**2,tau**2).sum())
        if fc<best: best,bestR=fc,R
        sig=np.sqrt(3)*h                   # cube angular radius; per-corr residual moves <= sig
        lb=float(np.minimum(np.maximum(0.0,a-sig)**2, tau**2).sum())
        heapq.heappush(pq,(lb,cnt,wc,h)); cnt+=1
    push(np.zeros(3),np.pi); nodes=0
    while pq and nodes<max_nodes:
        lb,_,wc,h=heapq.heappop(pq); nodes+=1
        if lb>=best-1e-9: break
        if h<tol: continue
        hh=h/2
        for dx in(-hh,hh):
            for dy in(-hh,hh):
                for dz in(-hh,hh):
                    wcn=wc+np.array([dx,dy,dz])
                    if np.linalg.norm(wcn)>np.pi+hh: continue
                    push(wcn,hh)
    return bestR,nodes

def ts_ls(R, Lq, Lr, inl):
    Lq,Lr=Lq[inl],Lr[inl]
    sgn=np.sign((Lq[:,3:]@R.T*Lr[:,3:]).sum(1)); sgn[sgn==0]=1; Lq=Lq*sgn[:,None]
    Rd=R@Lq[:,3:].T; Rm=R@Lq[:,:3].T; K=len(Lq); A=np.zeros((K,3,4))
    x,y,z=Rd[0],Rd[1],Rd[2]
    A[:,0,1],A[:,0,2]=z,-y; A[:,1,0],A[:,1,2]=-z,x; A[:,2,0],A[:,2,1]=y,-x; A[:,:,3]=Rm.T
    sol,*_=np.linalg.lstsq(A.reshape(-1,4),Lr[:,:3].reshape(-1),rcond=None); return float(sol[3]),sol[:3]

def rot_err(R,Rgt): return float(np.degrees(np.arccos(np.clip((np.trace(R@Rgt.T)-1)/2,-1,1))))

model=load_network(sys.argv[1],dev)      # v17, expects SIGN_INV=1 in env
K=200
print(f"BnB robust rotation on v17 top-{K} matcher correspondences (SIGN_INV eval):")
print(f"{'pair':14s} {'#inlier(true) in topK':>21} {'BnB e_R':>9} {'e_s':>7} {'verdict':>9}")
for label in ['chess/seq05','stairs/seq04','stairs/seq02','stairs/seq03']:
    sc,sq=label.split('/'); sd=f'test_data/7scenes/{sc}'
    r1,r2=load_segments(read_db(sorted(glob.glob(f'{sd}/*_rgbd.db'))[0]),len_percentile=40)
    q1,q2=load_segments(read_db(f'{sd}/{sq}_mono.db'),len_percentile=40)
    sub=np.arange(len(q1))
    if len(q1)>400: sub=np.random.default_rng(1).choice(len(q1),400,replace=False); q1,q2=q1[sub],q2[sub]
    z=np.load(f'test_data/7scenes/gt_corr/{sc}_{sq}.npz'); pos={int(v):i for i,v in enumerate(sub)}
    gtp={(pos[int(a)],int(b)) for a,b in z['corr'] if int(a) in pos}
    Rgt=z['R_gt'].astype(float); sgt=float(z['s_gt'])
    s=Sim3Solver((q1,q2),(r1,r2),device='cuda')
    pq=segments_to_plucker(q1*s.alpha,q2*s.alpha); pr=segments_to_plucker(r1*s.alpha,r2*s.alpha)
    sd_=float(pq[:,:3].std())+1e-6; nrm=lambda x:np.concatenate([x[:,:3]/sd_,x[:,3:]],1).astype(np.float32)
    with torch.no_grad(): prob,_,_=model(torch.from_numpy(nrm(pr)[None]).to(dev),torch.from_numpy(nrm(pq)[None]).to(dev))
    pt=prob[0]; _,f=torch.topk(pt.flatten(),min(K,pt.numel())); W=pt.size(-1)
    ir=(f//W).cpu().numpy(); iq=(f%W).cpu().numpy()
    ntrue=sum((int(a),int(b)) in gtp for a,b in zip(iq,ir))
    # matched plucker (raw metric units) for the top-K
    Lq_all=segments_to_plucker(q1,q2).astype(float); Lr_all=segments_to_plucker(r1,r2).astype(float)
    Lq=Lq_all[iq]; Lr=Lr_all[ir]
    dq=Lq[:,3:]/np.linalg.norm(Lq[:,3:],axis=1,keepdims=True); dr=Lr[:,3:]/np.linalg.norm(Lr[:,3:],axis=1,keepdims=True)
    R,nodes=bnb_robust_dir(dq,dr)
    a=np.arccos(np.abs(np.einsum('ij,ij->i',(R@dq.T).T,dr)).clip(0,1)); inl=a<np.radians(8.0)
    es=float('nan');
    if inl.sum()>=2:
        sest,_=ts_ls(R,Lq,Lr,inl); es=abs(sest-sgt)/sgt*100
    er=rot_err(R,Rgt); ok='PASS' if er<5 and es<10 else ('flip' if er>90 else 'miss')
    print(f"{label:14s} {ntrue:>21} {er:>8.1f} {es:>6.1f}% {ok:>9}")
