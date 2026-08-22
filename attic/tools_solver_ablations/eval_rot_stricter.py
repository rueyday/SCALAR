"""Test: start rotation consensus at a STRICTER threshold, and drop the expensive
G(2,4) moment term (pure G(1,3) direction) -- does it match shipped + save compute?
Configs: (score in {sum, g13}) x (select thresh deg). All + robust-L2 refit (dyn gate).
Reports med e_R / <5 / <10 + mean rotation-consensus time. 20% set, both datasets."""
import glob, os, sys, time, numpy as np, torch
sys.path.insert(0, 'third_party/ScalePluckerNet')
from lib.sim3_solver import Sim3Solver, _rot_from_2_np, _yz_np, _s2_np, _rot_angle_deg
rng = np.random.default_rng(0)
def rerr(R, Rg): return float(np.degrees(np.arccos(np.clip((np.trace(R@Rg.T)-1)/2, -1, 1))))
def rot_consensus(plq, plr, s0, thresh_deg, use_g24, n_samp=1500, n_modes=12):
    dq = np.ascontiguousarray(plq[3:].T); dr = np.ascontiguousarray(plr[3:].T); K = len(dq)
    p0q = np.cross(plq[:3].T, dq); p0r = np.cross(plr[:3].T, dr)
    p0q -= p0q.mean(0); p0r -= p0r.mean(0); cosT = np.cos(np.deg2rad(thresh_deg))
    Qr = _yz_np(p0r, dr)
    I = rng.choice(K, n_samp); J = rng.choice(K, n_samp)
    Rs = [R for a, b in zip(I, J) if a != b for R in _rot_from_2_np(dq[a], dq[b], dr[a], dr[b])]
    Rs = np.stack(Rs); score = np.empty(len(Rs))
    for lo in range(0, len(Rs), 400):
        Rc = Rs[lo:lo+400]; dq_t = np.einsum('hij,nj->hni', Rc, dq)
        dir_c = (np.abs((dq_t*dr[None]).sum(2)) > cosT).sum(1)
        if use_g24:
            p0q_t = s0*np.einsum('hij,nj->hni', Rc, p0q)
            g24_c = (_s2_np(np.einsum('hnak,nal->hnkl', _yz_np(p0q_t, dq_t), Qr)) > cosT).sum(1)
            score[lo:lo+400] = dir_c + g24_c
        else:
            score[lo:lo+400] = dir_c
    order = np.argsort(-score); out = []
    for idx in order:
        R = Rs[idx]
        if all(_rot_angle_deg(R, m) > 12.0 for m in out):
            out.append(R)
            if len(out) >= n_modes: break
    # robust-L2 refit (dynamic gate med+2sig floor 6, Cauchy rb=0.15) -- shipped
    refit = []
    for R in out:
        ang = np.arccos(np.clip(np.abs(((dq@R.T)*dr).sum(1)), 0, 1))
        init = ang[ang < np.deg2rad(thresh_deg)]
        if len(init) >= 5:
            med = np.median(init); rstd = np.median(np.abs(init-med))*1.4826
            g = np.clip(med+2.0*rstd, np.deg2rad(6.0), np.deg2rad(thresh_deg))
        else: g = np.deg2rad(thresh_deg)
        m = ang < g; Rr = R
        if m.sum() >= 3:
            for _ in range(15):
                dot = ((dq[m]@Rr.T)*dr[m]).sum(1); th = np.arccos(np.clip(np.abs(dot),0,1))
                ww = np.sign(dot)/(1.0+(th/0.15)**2)
                U,_,Vt = np.linalg.svd((dr[m]*ww[:,None]).T@dq[m])
                Rn = U@np.diag([1.,1.,float(np.linalg.det(U@Vt))])@Vt
                if np.linalg.norm(Rn-Rr) < 1e-8: break
                Rr = Rn
        refit.append(Rr)
    # pick top-1 by the same score (recompute for the refit set, use direction consensus)
    return refit[0]
CONFIGS = [('sum@16 (shipped)', True, 16.0), ('g13@16', False, 16.0),
           ('g13@10', False, 10.0), ('g13@8', False, 8.0), ('g13@6', False, 6.0),
           ('sum@8', True, 8.0)]
pat, label = sys.argv[1], sys.argv[2]
res = {c[0]: [] for c in CONFIGS}; tm = {c[0]: 0.0 for c in CONFIGS}
for f in sorted(glob.glob(pat)):
    d = np.load(f); corr = d['corr']; R_gt = d['R_gt']
    s = Sim3Solver((d['q1'], d['q2']), (d['r1'], d['r2']), device=torch.device('cpu'))
    plq = s.p_q[corr[:, 0]].T.astype(float); plr = s.p_r[corr[:, 1]].T.astype(float)
    for name, g24, th in CONFIGS:
        t0 = time.perf_counter(); R = rot_consensus(plq, plr, s.s0, th, g24)
        tm[name] += time.perf_counter()-t0; res[name].append(rerr(R, R_gt))
n = len(res[CONFIGS[0][0]])
print(f"\n=== {label}  n={n}  (rotation consensus mode x threshold, + shipped refit) ===")
print(f"{'config':<18}{'med e_R':>9}{'<5':>6}{'<10':>6}{'ms/pair':>9}")
for name, _, _ in CONFIGS:
    a = np.array(res[name])
    print(f"{name:<18}{np.median(a):>9.2f}{int((a<5).sum()):>5}{int((a<10).sum()):>5}{1000*tm[name]/n:>8.0f}")
