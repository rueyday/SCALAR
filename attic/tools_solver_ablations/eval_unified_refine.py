"""Unified 3-line hemisphere solver + refinement over the selected pose's inlier set.
Inliers = correspondences whose G(2,4) principal angle < REFIT_TAU under the selected
(R,t,s). Compare: no-refine | L2 refine (weighted moment residual) | G(2,4)-manifold refine.
Env: TOPK(200) NSAMP(4000) G24_TAUS(1,2) REFIT_TAU(6) L2_RB(0.1) G24_RB(3).
Usage: eval_unified_refine.py <cache.pkl> [label]
"""
import os, sys, pickle, numpy as np, torch
sys.path.insert(0, 'third_party/ScalePluckerNet')
from lib.sim3_solver import Sim3Solver, _skew, _yz_np, _s2_np
TOPK = int(os.environ.get('TOPK', '200')); NSAMP = int(os.environ.get('NSAMP', '4000'))
G24L = tuple(float(x) for x in os.environ.get('G24_TAUS', '1,2').split(','))
COST = np.array([np.cos(np.deg2rad(a)) for a in G24L])
REFIT = np.cos(np.deg2rad(float(os.environ.get('REFIT_TAU', '6'))))
L2_RB = float(os.environ.get('L2_RB', '0.1')); G24_RB = np.deg2rad(float(os.environ.get('G24_RB', '3')))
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
def g24_all(plq, plr, R, t, s):                            # cos principal-angle per correspondence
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
def select(plq, plr):                                      # ONE 3-line hemisphere RANSAC
    K = plq.shape[1]; rng = np.random.default_rng(0)
    T = rng.integers(0, K, (NSAMP, 3)); T = T[np.array([len(set(r)) == 3 for r in T])]
    Dq = np.stack([plq[3:, T[:, l]].T for l in range(3)], 1); Dr = np.stack([plr[3:, T[:, l]].T for l in range(3)], 1)
    Mq = np.stack([plq[:3, T[:, l]].T for l in range(3)], 1); Mr = np.stack([plr[:3, T[:, l]].T for l in range(3)], 1)
    sq, sr = maxabs_signs(Dq), maxabs_signs(Dr)
    Rs = procrustes_batch(Dq*sq[..., None], Dr*sr[..., None])
    ts, ss = solve_ts_batch(Mq*sq[..., None], Dq*sq[..., None], Mr*sr[..., None], Rs)
    ok = (ss > 0.05) & (ss < 20); Rs, ts, ss = Rs[ok], ts[ok], ss[ok]
    sc = g24_batch(plq[3:], plq[:3], plr[3:], plr[:3], Rs, ts, ss); bi = int(np.argmax(sc))
    return Rs[bi], ts[bi], float(ss[bi])
def wstep(L1, L2, R, w):                                   # weighted linear (P=sR, t) least squares
    m1, d1, m2 = L1[:3], L1[3:], L2[:3]; N = L1.shape[1]; Rd1 = R@d1
    A = np.zeros((3*N, 12)); b = np.zeros(3*N)
    for i in range(N):
        r = 3*i
        for k in range(3): A[r+k, 3*k:3*k+3] = m1[:, i]
        A[r:r+3, 9:12] = -_skew(Rd1[:, i]); b[r:r+3] = m2[:, i]
    W = np.repeat(np.sqrt(np.maximum(w, 0)), 3)
    x = np.linalg.lstsq(A*W[:, None], b*W, rcond=None)[0]
    P = x[:9].reshape(3, 3); sc = abs(np.linalg.det(P))**(1/3)
    U, _, Vt = np.linalg.svd(P/max(sc, 1e-9)); Rn = U@np.diag([1, 1, np.linalg.det(U@Vt)])@Vt
    return Rn, x[9:], float(sc)
def refine_l2(plq, plr, idx, R, t, s, n_iter=10):
    L1, L2 = plq[:, idx], plr[:, idx]
    for _ in range(n_iter):
        d_t = R@L1[3:]; pred = s*(R@L1[:3])+np.cross(t[None, :], d_t.T).T
        res = np.linalg.norm(L2[:3]-pred, axis=0); w = 1.0/(1.0+(res/L2_RB)**2)
        R, t, s = wstep(L1, L2, R, w)
    return R, np.asarray(t), s
def _expm(w):
    th = np.linalg.norm(w)
    if th < 1e-12: return np.eye(3)
    k = w/th; K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]]); return np.eye(3)+np.sin(th)*K+(1-np.cos(th))*K@K
def refine_g24(plq, plr, idx, R, t, s, n_iter=60):
    mq, dq, mr, dr = plq[:3, idx], plq[3:, idx], plr[:3, idx], plr[3:, idx]; Yr = _yz_np(np.cross(mr.T, dr.T), dr.T)
    def g(R, t, s):
        d_t = R@dq; m_t = s*(R@mq)+np.cross(t[None, :], d_t.T).T
        Yq = _yz_np(np.cross(m_t.T, d_t.T), d_t.T); M = np.einsum('nak,nal->nkl', Yq, Yr)
        th = np.arccos(np.clip(_s2_np(M), -1, 1)); w = 1/(1+(th/G24_RB)**2); return ((M**2).sum((1, 2))*w).sum()
    eps = 1e-4; step = .05; cur = g(R, t, s)
    for _ in range(n_iter):
        gr = np.zeros(7)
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
    return R, np.asarray(t), s
cache = pickle.load(open(sys.argv[1], 'rb')); label = sys.argv[2] if len(sys.argv) > 2 else sys.argv[1]
print(f"{label}  G24_TAUS={G24L}  REFIT_TAU={np.degrees(np.arccos(REFIT)):.0f}deg  L2_RB={L2_RB} G24_RB={np.degrees(G24_RB):.0f}deg")
acc = {'no-refine': [[], [], []], 'L2 refine': [[], [], []], 'G(2,4) refine': [[], [], []]}
for seq, d in cache.items():
    solver = Sim3Solver((d['q1'], d['q2']), (d['r1'], d['r2']), device=torch.device('cpu'))
    prob = d['prob']; nq = prob.shape[1]; k = min(TOPK, prob.size)
    flat = np.argpartition(prob.ravel(), -k)[-k:]; ir = flat//nq; iq = flat % nq
    plq = solver.p_q[iq].T.astype(float); plr = solver.p_r[ir].T.astype(float)
    R0, t0, s0 = select(plq, plr)
    cs = g24_all(plq, plr, R0, t0, s0); idx = np.where(cs > REFIT)[0]         # refit inliers
    if len(idx) < 6: idx = np.argpartition(cs, -min(20, len(cs)))[-min(20, len(cs)):]
    variants = {'no-refine': (R0, t0, s0), 'L2 refine': refine_l2(plq, plr, idx, R0.copy(), np.asarray(t0).copy(), s0),
                'G(2,4) refine': refine_g24(plq, plr, idx, R0.copy(), np.asarray(t0).copy(), s0)}
    for nm, (R, t, s) in variants.items():
        t = np.asarray(t)/solver.alpha
        acc[nm][0].append(rerr(R, d['R_gt'])); acc[nm][1].append(abs(s-d['s_gt'])/d['s_gt']*100)
        acc[nm][2].append(float(np.linalg.norm(t-d['t_gt'])))
n = len(cache)
print(f"\n{'variant':<15}{'e_R<5':>8}{'joint@5':>9}{'@10':>7}{'med e_R':>9}{'med e_s':>9}{'med e_t':>10}")
for nm, (eR, eS, eT) in acc.items():
    eR, eS, eT = map(np.array, (eR, eS, eT))
    j5 = int(((eR < 5) & (eS < 10)).sum()); j10 = int(((eR < 10) & (eS < 10)).sum())
    print(f"{nm:<15}{int((eR<5).sum()):>5}/{n}{j5:>6}/{n}{j10:>5}/{n}{np.median(eR):>8.2f}{np.median(eS):>8.1f}%{np.median(eT):>9.3f}m")
