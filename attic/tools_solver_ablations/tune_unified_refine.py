"""Tune the G(2,4)-manifold refine for the shipped unified solver, STRICT inlier gate.
Selection (the RANSAC) is precomputed once per pair; then sweep REFIT_TAU (strict G(2,4)
inlier angle) x G24_RB (Cauchy refine kernel). Reports joint@5 / e_R<5 / medians.
Usage: tune_unified_refine.py <cache.pkl> [label]
"""
import os, sys, pickle, numpy as np, torch
sys.path.insert(0, 'third_party/ScalePluckerNet')
from lib.sim3_solver import Sim3Solver, _yz_np, _s2_np
TOPK = 200; NSAMP = int(os.environ.get('NSAMP', '4000')); G24L = (1., 2.)
COST = np.array([np.cos(np.deg2rad(a)) for a in G24L])
def rerr(R, Rg): return float(np.degrees(np.arccos(np.clip((np.trace(R@Rg.T)-1)/2, -1, 1))))
def maxabs_signs(D):
    j = np.abs(D).argmax(-1); return np.sign(np.take_along_axis(D, j[..., None], -1))[..., 0]
def procrustes_batch(Dq, Dr):
    U, _, Vt = np.linalg.svd(np.einsum('nli,nlj->nij', Dr, Dq))
    dt = np.linalg.det(U@Vt); Dg = np.zeros((len(U), 3, 3)); Dg[:, 0, 0] = Dg[:, 1, 1] = 1; Dg[:, 2, 2] = dt
    return U@Dg@Vt
def solve_ts_batch(Mq, Dq, Mr, Rs):
    NS, L, _ = Mq.shape; Rd = np.einsum('nij,nlj->nli', Rs, Dq); Rm = np.einsum('nij,nlj->nli', Rs, Mq)
    A = np.zeros((NS, 3*L, 4)); b = np.zeros((NS, 3*L))
    for l in range(L):
        r = 3*l; rd = Rd[:, l]
        A[:, r+0, 1] = rd[:, 2]; A[:, r+0, 2] = -rd[:, 1]; A[:, r+1, 0] = -rd[:, 2]; A[:, r+1, 2] = rd[:, 0]
        A[:, r+2, 0] = rd[:, 1]; A[:, r+2, 1] = -rd[:, 0]; A[:, r:r+3, 3] = Rm[:, l]; b[:, r:r+3] = Mr[:, l]
    AtA = np.einsum('nij,nik->njk', A, A)+1e-9*np.eye(4)
    x = np.linalg.solve(AtA, np.einsum('nij,ni->nj', A, b)); return x[:, :3], x[:, 3]
def g24_all(plq, plr, R, t, s):
    mq, dq, mr, dr = plq[:3], plq[3:], plr[:3], plr[3:]
    d_t = R@dq; m_t = s*(R@mq)+np.cross(t[None, :], d_t.T).T
    Yq = _yz_np(np.cross(m_t.T, d_t.T), d_t.T); Yr = _yz_np(np.cross(mr.T, dr.T), dr.T)
    return _s2_np(np.einsum('nak,nal->nkl', Yq, Yr))
def g24_batch(dq, mq, dr, mr, Rs, ts, ss):
    Yr = _yz_np(np.cross(mr.T, dr.T), dr.T); out = np.empty(len(Rs))
    for lo in range(0, len(Rs), 150):
        Rc, tc, sc = Rs[lo:lo+150], ts[lo:lo+150], ss[lo:lo+150]
        d_t = np.einsum('hij,jn->hin', Rc, dq)
        m_t = sc[:, None, None]*np.einsum('hij,jn->hin', Rc, mq)+np.cross(tc[:, :, None], d_t, axis=1)
        Yq = _yz_np(np.transpose(np.cross(m_t, d_t, axis=1), (0, 2, 1)), np.transpose(d_t, (0, 2, 1)))
        cs = _s2_np(np.einsum('hkai,kaj->hkij', Yq, Yr))
        out[lo:lo+150] = (cs[:, :, None] > COST[None, None, :]).sum(1).sum(1)
    return out
def select(plq, plr):
    K = plq.shape[1]; rng = np.random.default_rng(0)
    T = rng.integers(0, K, (NSAMP, 3)); T = T[np.array([len(set(r)) == 3 for r in T])]
    Dq = np.stack([plq[3:, T[:, l]].T for l in range(3)], 1); Dr = np.stack([plr[3:, T[:, l]].T for l in range(3)], 1)
    Mq = np.stack([plq[:3, T[:, l]].T for l in range(3)], 1); Mr = np.stack([plr[:3, T[:, l]].T for l in range(3)], 1)
    sq, sr = maxabs_signs(Dq), maxabs_signs(Dr)
    Rs = procrustes_batch(Dq*sq[..., None], Dr*sr[..., None])
    ts, ss = solve_ts_batch(Mq*sq[..., None], Dq*sq[..., None], Mr*sr[..., None], Rs)
    ok = (ss > 0.05) & (ss < 20); Rs, ts, ss = Rs[ok], ts[ok], ss[ok]
    sc = g24_batch(plq[3:], plq[:3], plr[3:], plr[:3], Rs, ts, ss); bi = int(np.argmax(sc)); return Rs[bi], ts[bi], float(ss[bi])
def _expm(w):
    th = np.linalg.norm(w)
    if th < 1e-12: return np.eye(3)
    k = w/th; K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]]); return np.eye(3)+np.sin(th)*K+(1-np.cos(th))*K@K
def refine_g24(plq, plr, idx, R, t, s, rb, n_iter=60):
    mq, dq, mr, dr = plq[:3, idx], plq[3:, idx], plr[:3, idx], plr[3:, idx]; Yr = _yz_np(np.cross(mr.T, dr.T), dr.T)
    def g(R, t, s):
        d_t = R@dq; m_t = s*(R@mq)+np.cross(t[None, :], d_t.T).T
        Yq = _yz_np(np.cross(m_t.T, d_t.T), d_t.T); M = np.einsum('nak,nal->nkl', Yq, Yr)
        th = np.arccos(np.clip(_s2_np(M), -1, 1)); w = 1/(1+(th/rb)**2); return ((M**2).sum((1, 2))*w).sum()
    eps = 1e-4; step = .05; cur = g(R, t, s); used = 0
    for it in range(n_iter):
        used = it+1; gr = np.zeros(7)
        for k in range(3):
            w = np.zeros(3); w[k] = eps; gr[k] = (g(_expm(w)@R, t, s)-g(_expm(-w)@R, t, s))/(2*eps)
        for k in range(3):
            e = np.zeros(3); e[k] = eps; gr[3+k] = (g(R, t+e, s)-g(R, t-e, s))/(2*eps)
        gr[6] = (g(R, t, s*np.exp(eps))-g(R, t, s*np.exp(-eps)))/(2*eps)
        if np.linalg.norm(gr) < 1e-9: break
        for _bt in range(20):
            Rn = _expm(step*gr[:3])@R; tn = t+step*gr[3:6]; sn = s*np.exp(step*gr[6]); v = g(Rn, tn, sn)
            if v > cur: R, t, s, cur = Rn, tn, sn, v; step *= 1.3; break
            step *= .5
        else: break
    return R, np.asarray(t), s, used
cache = pickle.load(open(sys.argv[1], 'rb')); label = sys.argv[2] if len(sys.argv) > 2 else sys.argv[1]
PRE = []
for seq, d in cache.items():
    solver = Sim3Solver((d['q1'], d['q2']), (d['r1'], d['r2']), device=torch.device('cpu'))
    prob = d['prob']; nq = prob.shape[1]; k = min(TOPK, prob.size)
    flat = np.argpartition(prob.ravel(), -k)[-k:]; ir = flat//nq; iq = flat % nq
    plq = solver.p_q[iq].T.astype(float); plr = solver.p_r[ir].T.astype(float)
    R0, t0, s0 = select(plq, plr); cs = g24_all(plq, plr, R0, t0, s0)
    PRE.append((plq, plr, R0, np.asarray(t0), s0, cs, solver.alpha, d['R_gt'], d['s_gt'], d['t_gt']))
n = len(PRE); print(f"{label}: {n} pairs, strict G(2,4) inlier gate, RB=2deg\n")
def evaluate(tau_deg, n_iter, rb_deg=2):
    thr = np.cos(np.deg2rad(tau_deg)); rb = np.deg2rad(rb_deg); eR, eS, eT, US, NI = [], [], [], [], []
    for plq, plr, R0, t0, s0, cs, alpha, R_gt, s_gt, t_gt in PRE:
        idx = np.where(cs > thr)[0]
        if len(idx) < 6: idx = np.argpartition(cs, -min(20, len(cs)))[-min(20, len(cs)):]
        R, t, s, used = refine_g24(plq, plr, idx, R0.copy(), t0.copy(), s0, rb, n_iter)
        t = t/alpha; eR.append(rerr(R, R_gt)); eS.append(abs(s-s_gt)/s_gt*100)
        eT.append(float(np.linalg.norm(t-t_gt.reshape(3)))); US.append(used); NI.append(len(idx))
    eR, eS, eT = map(np.array, (eR, eS, eT))
    return int((eR < 5).sum()), int(((eR < 5) & (eS < 10)).sum()), np.median(eR), np.median(eS), np.median(eT), np.mean(US), np.max(US), int(np.median(NI))
print(f"{'REFIT_TAU':>9}{'n_iter':>7}{'#inl':>6}{'e_R<5':>8}{'joint@5':>9}{'med e_R':>9}{'med e_s':>9}{'med e_t':>10}{'iters(avg/max)':>16}")
for tau in [2, 3, 4, 5, 6]:
    for ni in [60, 150, 300, 600]:
        r5, j5, mR, mS, mT, ua, um, nin = evaluate(tau, ni)
        print(f"{tau:>8}°{ni:>7}{nin:>6}{r5:>5}/{n}{j5:>6}/{n}{mR:>8.2f}{mS:>8.1f}%{mT:>9.3f}m{ua:>10.0f}/{um:<5.0f}")
