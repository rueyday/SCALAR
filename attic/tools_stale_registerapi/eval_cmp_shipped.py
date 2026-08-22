"""Raw (NO final refine) head-to-head on real v19 cached matcher prob:
  DECOUPLED : grass rotation RANSAC (+internal robust refit) -> G(1,3) gate ->
              2-line (t,s) RANSAC -> G(2,4) select                (two RANSACs)
  UNIFIED   : ONE 3-line hemisphere RANSAC -> full Sim(3) -> G(2,4) select  (one RANSAC)
Both stop BEFORE the joint refine, so this isolates raw hypothesis quality.
Usage: eval_cmp_shipped.py <cache.pkl>
"""
import os, sys, pickle, numpy as np, torch
sys.path.insert(0, 'third_party/ScalePluckerNet')
from lib.sim3_solver import Sim3Solver, solve_translation_scale, _yz_np, _s2_np
TOPK = int(os.environ.get('TOPK', '200')); NSAMP = int(os.environ.get('NSAMP', '4000'))
G13 = np.cos(np.deg2rad(float(os.environ.get('G13_GATE', '12'))))
G24L = tuple(float(x) for x in os.environ.get('G24_TAUS', '2,4,6').split(','))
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
def g24_one(plq, plr, idx, R, t, s):
    mq, dq, mr, dr = plq[:3, idx], plq[3:, idx], plr[:3, idx], plr[3:, idx]
    d_t = R@dq; m_t = s*(R@mq)+np.cross(t[None, :], d_t.T).T
    Yq = _yz_np(np.cross(m_t.T, d_t.T), d_t.T); Yr = _yz_np(np.cross(mr.T, dr.T), dr.T)
    return _s2_np(np.einsum('nak,nal->nkl', Yq, Yr))
def decoupled(solver, plq, plr):                           # two RANSACs, no refine
    R = solver.grass_ransac_rotation(plq, plr, w=None, thresh_deg=16., n_modes=12)[0][0]
    idx = np.where(np.abs(((R@plq[3:])*plr[3:]).sum(0)) > G13)[0]
    rng = np.random.default_rng(0); best = (-1, np.zeros(3), 1.0)
    if len(idx) >= 2:
        for _ in range(800):
            a, b = rng.choice(idx, 2, replace=False)
            t2, s2 = solve_translation_scale(plq[:, [a, b]], plr[:, [a, b]], R)
            if not (0.05 < s2 < 20): continue
            cv = g24_one(plq, plr, idx, R, np.asarray(t2), s2); sc = sum(int((cv > c).sum()) for c in COST)
            if sc > best[0]: best = (sc, np.asarray(t2), s2)
    return R, best[1], best[2]
def unified(solver, plq, plr):                             # ONE 3-line hemisphere RANSAC, no refine
    K = plq.shape[1]; rng = np.random.default_rng(0)
    T = rng.integers(0, K, (NSAMP, 3)); T = T[np.array([len(set(r)) == 3 for r in T])]
    if len(T) == 0: return np.eye(3), np.zeros(3), 1.0
    Dq = np.stack([plq[3:, T[:, l]].T for l in range(3)], 1); Dr = np.stack([plr[3:, T[:, l]].T for l in range(3)], 1)
    Mq = np.stack([plq[:3, T[:, l]].T for l in range(3)], 1); Mr = np.stack([plr[:3, T[:, l]].T for l in range(3)], 1)
    sq, sr = maxabs_signs(Dq), maxabs_signs(Dr)
    Rs = procrustes_batch(Dq*sq[..., None], Dr*sr[..., None])
    ts, ss = solve_ts_batch(Mq*sq[..., None], Dq*sq[..., None], Mr*sr[..., None], Rs)
    ok = (ss > 0.05) & (ss < 20)
    if not ok.any(): return np.eye(3), np.zeros(3), 1.0
    Rs, ts, ss = Rs[ok], ts[ok], ss[ok]
    sc = g24_batch(plq[3:], plq[:3], plr[3:], plr[:3], Rs, ts, ss); bi = int(np.argmax(sc))
    return Rs[bi], ts[bi], float(ss[bi])
cache = pickle.load(open(sys.argv[1], 'rb'))
print(f"RAW (no refine) | TOPK={TOPK} NSAMP={NSAMP} G13={np.degrees(np.arccos(G13)):.0f} TAUS={G24L}")
acc = {'decoupled(2-ransac)': ([], [], [], 0, 0), 'unified-3L-hemi(1-ransac)': ([], [], [], 0, 0)}
import time
for seq, d in cache.items():
    solver = Sim3Solver((d['q1'], d['q2']), (d['r1'], d['r2']), device=torch.device('cpu'))
    prob = d['prob']; nq = prob.shape[1]; k = min(TOPK, prob.size)
    flat = np.argpartition(prob.ravel(), -k)[-k:]; ir = flat//nq; iq = flat % nq
    plq = solver.p_q[iq].T.astype(float); plr = solver.p_r[ir].T.astype(float)
    for name, fn in [('decoupled(2-ransac)', decoupled), ('unified-3L-hemi(1-ransac)', unified)]:
        t0 = time.perf_counter(); R, t, s = fn(solver, plq, plr); dt = time.perf_counter()-t0
        t = np.asarray(t)/solver.alpha
        se = abs(s-d['s_gt'])/d['s_gt']*100; re = rerr(R, d['R_gt']); te = float(np.linalg.norm(t-d['t_gt']))
        eR, eS, eT, p5, tt = acc[name]
        eR.append(re); eS.append(se); eT.append(te)
        acc[name] = (eR, eS, eT, p5+(se < 10 and re < 5), tt+dt)
n = len(next(iter(acc.values()))[0])
print(f"\n=== n={n} ===\n{'solver':<26}{'@5':>6}{'med e_R':>9}{'med e_s':>9}{'med e_t':>10}{'time/pair':>11}")
for name, (eR, eS, eT, p5, tt) in acc.items():
    eR, eS, eT = map(np.array, (eR, eS, eT))
    print(f"{name:<26}{p5:>4}/{n}{np.median(eR):>8.2f}{np.median(eS):>8.1f}%{np.median(eT):>9.3f}m{tt/n:>10.3f}s")
