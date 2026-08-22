"""Speed up the unified solver by pre-filtering hypotheses with a CHEAP hemisphere
direction-consensus (signed dot, no abs -- valid because dirs are hemisphere-canon'd)
BEFORE the expensive G(2,4) scoring. Solve (t,s) + G(2,4) only for the top-M shortlist.
Compare quality (rotation/joint@5) + speed vs full G(2,4) on all hypotheses.
Usage: test_g24_prefilter.py <cache.pkl> [label]
"""
import os, sys, time, pickle, numpy as np, torch
sys.path.insert(0, 'third_party/ScalePluckerNet')
from lib.sim3_solver import Sim3Solver, _yz_np, _s2_np
NSAMP = int(os.environ.get('NSAMP', '4000')); TOPK = 200
COST = np.cos(np.deg2rad([1., 2.]))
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
def g24_score(dq, mq, dr, mr, Rs, ts, ss):
    Yr = _yz_np(np.cross(mr.T, dr.T), dr.T); out = np.empty(len(Rs))
    for lo in range(0, len(Rs), 150):
        Rc, tc, sc = Rs[lo:lo+150], ts[lo:lo+150], ss[lo:lo+150]
        d_t = np.einsum('hij,jn->hin', Rc, dq)
        m_t = sc[:, None, None]*np.einsum('hij,jn->hin', Rc, mq)+np.cross(tc[:, :, None], d_t, axis=1)
        Yq = _yz_np(np.transpose(np.cross(m_t, d_t, axis=1), (0, 2, 1)), np.transpose(d_t, (0, 2, 1)))
        cs = _s2_np(np.einsum('hkai,kaj->hkij', Yq, Yr))
        out[lo:lo+150] = (cs[:, :, None] > COST[None, None, :]).sum(1).sum(1)
    return out
def dir_consensus(Rs, dq, dr):                   # CHEAP: hemisphere signed dot, sum of positives
    sc = np.empty(len(Rs))
    for lo in range(0, len(Rs), 400):
        Rc = Rs[lo:lo+400]; d_t = np.einsum('hij,jn->hin', Rc, dq)        # (h,3,K)
        dot = (d_t*dr[None]).sum(1)                                        # (h,K) signed (dirs hemisphere-canon'd)
        sc[lo:lo+400] = np.clip(dot, 0, None).sum(1)                       # reward alignment
    return sc

def prep(plq, plr):
    K = plq.shape[1]; rng = np.random.default_rng(0)
    T = rng.integers(0, K, (NSAMP, 3)); T = T[np.array([len(set(r)) == 3 for r in T])]
    Dq = np.stack([plq[3:, T[:, l]].T for l in range(3)], 1); Dr = np.stack([plr[3:, T[:, l]].T for l in range(3)], 1)
    Mq = np.stack([plq[:3, T[:, l]].T for l in range(3)], 1); Mr = np.stack([plr[:3, T[:, l]].T for l in range(3)], 1)
    sq, sr = maxabs_signs(Dq), maxabs_signs(Dr)
    Rs = procrustes_batch(Dq*sq[..., None], Dr*sr[..., None])
    return Rs, Mq*sq[..., None], Dq*sq[..., None], Mr*sr[..., None]
def full(plq, plr):
    Rs, Mq, Dq, Mr = prep(plq, plr)
    ts, ss = solve_ts_batch(Mq, Dq, Mr, Rs); ok = (ss > 0.05) & (ss < 20); Rs, ts, ss = Rs[ok], ts[ok], ss[ok]
    sc = g24_score(plq[3:], plq[:3], plr[3:], plr[:3], Rs, ts, ss); bi = int(np.argmax(sc)); return Rs[bi], ts[bi], float(ss[bi])
def prefilter(plq, plr, M):
    Rs, Mq, Dq, Mr = prep(plq, plr)
    dc = dir_consensus(Rs, plq[3:], plr[3:])                              # cheap, rotation-only
    top = np.argpartition(dc, -min(M, len(Rs)))[-min(M, len(Rs)):]        # shortlist by direction
    Rs, Mq, Dq, Mr = Rs[top], Mq[top], Dq[top], Mr[top]
    ts, ss = solve_ts_batch(Mq, Dq, Mr, Rs); ok = (ss > 0.05) & (ss < 20); Rs, ts, ss = Rs[ok], ts[ok], ss[ok]
    if len(Rs) == 0: return np.eye(3), np.zeros(3), 1.0
    sc = g24_score(plq[3:], plq[:3], plr[3:], plr[:3], Rs, ts, ss); bi = int(np.argmax(sc)); return Rs[bi], ts[bi], float(ss[bi])

cache = pickle.load(open(sys.argv[1], 'rb')); label = sys.argv[2] if len(sys.argv) > 2 else sys.argv[1]
METHODS = [('full G24', lambda q, r: full(q, r))] + [(f'prefilter-{M}', (lambda M: lambda q, r: prefilter(q, r, M))(M)) for M in (100, 200, 400)]
acc = {nm: ([], [], 0, 0.0) for nm, _ in METHODS}
for seq, d in cache.items():
    solver = Sim3Solver((d['q1'], d['q2']), (d['r1'], d['r2']), device=torch.device('cpu'))
    prob = d['prob']; nq = prob.shape[1]; k = min(TOPK, prob.size)
    flat = np.argpartition(prob.ravel(), -k)[-k:]; ir = flat//nq; iq = flat % nq
    plq = solver.p_q[iq].T.astype(float); plr = solver.p_r[ir].T.astype(float)
    for nm, fn in METHODS:
        t0 = time.perf_counter(); R, t, s = fn(plq, plr); dt = time.perf_counter()-t0
        eR, eS, p5, tt = acc[nm]; eR.append(rerr(R, d['R_gt'])); eS.append(abs(s-d['s_gt'])/d['s_gt']*100)
        acc[nm] = (eR, eS, p5+(rerr(R, d['R_gt']) < 5 and abs(s-d['s_gt'])/d['s_gt']*100 < 10), tt+dt)
n = len(cache)
print(f"\n{label}: n={n} NSAMP={NSAMP}\n{'method':<14}{'e_R<5':>8}{'med e_R':>9}{'joint@5':>9}{'med e_s':>9}{'time/pair':>11}")
for nm, _ in METHODS:
    eR, eS, p5, tt = acc[nm]; eR = np.array(eR)
    print(f"{nm:<14}{int((eR<5).sum()):>5}/{n}{np.median(eR):>8.2f}{p5:>6}/{n}{np.median(eS):>8.1f}%{tt/n:>10.3f}s")
