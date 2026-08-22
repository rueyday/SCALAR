"""Tune the G(2,4) selection ladder for the SHIPPED unified 3-line hemisphere solver
(one RANSAC, G(2,4) filter, NO refine). The ladder only affects SELECTION, so
precompute every triple hypothesis + its per-correspondence G(2,4) cos ONCE per pair,
then re-score each ladder cheaply. Reports raw rotation (med e_R, #<5) + e_s/e_t/joint@5.
Usage: tune_g24_unified.py <cache.pkl> [label]
"""
import os, sys, pickle, numpy as np, torch
sys.path.insert(0, 'third_party/ScalePluckerNet')
from lib.sim3_solver import Sim3Solver, _yz_np, _s2_np
TOPK = int(os.environ.get('TOPK', '200')); NSAMP = int(os.environ.get('NSAMP', '4000'))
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
def g24_cos(dq, mq, dr, mr, Rs, ts, ss):             # (H,K) cos of max principal angle
    Yr = _yz_np(np.cross(mr.T, dr.T), dr.T); H, K = len(Rs), dq.shape[1]; out = np.empty((H, K), np.float32)
    for lo in range(0, H, 150):
        Rc, tc, sc = Rs[lo:lo+150], ts[lo:lo+150], ss[lo:lo+150]
        d_t = np.einsum('hij,jn->hin', Rc, dq)
        m_t = sc[:, None, None]*np.einsum('hij,jn->hin', Rc, mq)+np.cross(tc[:, :, None], d_t, axis=1)
        Yq = _yz_np(np.transpose(np.cross(m_t, d_t, axis=1), (0, 2, 1)), np.transpose(d_t, (0, 2, 1)))
        out[lo:lo+150] = _s2_np(np.einsum('hkai,kaj->hkij', Yq, Yr)).astype(np.float32)
    return out

cache = pickle.load(open(sys.argv[1], 'rb')); label = sys.argv[2] if len(sys.argv) > 2 else sys.argv[1]
PRE = []                                              # per pair: (cs, eR, eS, eT)
for seq, d in cache.items():
    solver = Sim3Solver((d['q1'], d['q2']), (d['r1'], d['r2']), device=torch.device('cpu'))
    prob = d['prob']; nq = prob.shape[1]; k = min(TOPK, prob.size)
    flat = np.argpartition(prob.ravel(), -k)[-k:]; ir = flat//nq; iq = flat % nq
    plq = solver.p_q[iq].T.astype(float); plr = solver.p_r[ir].T.astype(float)
    K = plq.shape[1]; rng = np.random.default_rng(0)
    T = rng.integers(0, K, (NSAMP, 3)); T = T[np.array([len(set(r)) == 3 for r in T])]
    Dq = np.stack([plq[3:, T[:, l]].T for l in range(3)], 1); Dr = np.stack([plr[3:, T[:, l]].T for l in range(3)], 1)
    Mq = np.stack([plq[:3, T[:, l]].T for l in range(3)], 1); Mr = np.stack([plr[:3, T[:, l]].T for l in range(3)], 1)
    sq, sr = maxabs_signs(Dq), maxabs_signs(Dr)
    Rs = procrustes_batch(Dq*sq[..., None], Dr*sr[..., None])
    ts, ss = solve_ts_batch(Mq*sq[..., None], Dq*sq[..., None], Mr*sr[..., None], Rs)
    ok = (ss > 0.05) & (ss < 20); Rs, ts, ss = Rs[ok], ts[ok], ss[ok]
    cs = g24_cos(plq[3:], plq[:3], plr[3:], plr[:3], Rs, ts, ss)
    eR = np.array([rerr(R, d['R_gt']) for R in Rs])
    eS = np.abs(ss-d['s_gt'])/d['s_gt']*100
    eT = np.linalg.norm(ts/solver.alpha - d['t_gt'][None, :], axis=1)
    PRE.append((cs, eR, eS, eT))
print(f"{label}: {len(PRE)} pairs, NSAMP={NSAMP} TOPK={TOPK}\n")

def evaluate(TAUS):
    COST = np.cos(np.deg2rad(np.array(TAUS))); eR, eS, eT = [], [], []
    for cs, aR, aS, aT in PRE:
        score = np.zeros(len(cs))
        for c in COST: score += (cs > c).sum(1)
        bi = int(np.argmax(score)); eR.append(aR[bi]); eS.append(aS[bi]); eT.append(aT[bi])
    eR, eS, eT = map(np.array, (eR, eS, eT))
    return np.median(eR), int((eR < 5).sum()), int(((eR < 5) & (eS < 10)).sum()), np.median(eS), np.median(eT)

CONFIGS = [
    ('single 1', [1]), ('single 2', [2]), ('single 3', [3]), ('single 4', [4]),
    ('single 5', [5]), ('single 6', [6]), ('single 8', [8]), ('single 10', [10]),
    ('1,2,3', [1, 2, 3]), ('2,4,6', [2, 4, 6]), ('3,6,9', [3, 6, 9]),
    ('1,3,5', [1, 3, 5]), ('2,3,4', [2, 3, 4]), ('1,2,3,4,5', [1, 2, 3, 4, 5]),
    ('0.5,1,1.5', [0.5, 1, 1.5]), ('1,2', [1, 2]), ('4,8,12', [4, 8, 12]),
]
n = len(PRE)
print(f"{'G24 ladder':<14}{'med e_R':>9}{'#e_R<5':>9}{'joint@5':>9}{'med e_s':>9}{'med e_t':>10}")
for name, taus in CONFIGS:
    mR, r5, j5, mS, mT = evaluate(taus)
    print(f"{name:<14}{mR:>8.2f}{r5:>6}/{n}{j5:>6}/{n}{mS:>8.1f}%{mT:>9.3f}m")
