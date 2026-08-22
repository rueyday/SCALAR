"""Head-to-head on the 20%-inlier sets (test_data/{7scenes,kitti}/noisy_corr_20/*.npz):

  CURRENT (two-stage): grass_ransac_rotation (2-line RANSAC #1, dir+G(2,4) consensus,
    robust refit) -> G(1,3) gate -> 2-line (t,s) RANSAC #2 -> G(2,4) filter -> refine.
  UNIFIED (one-stage): sample 2 lines -> 2 rotations (2-sign SVD) -> joint (t,s) on the
    SAME 2 lines -> FULL Sim(3), scored once by G(2,4) over all corr -> keep best -> refine.

Both share the identical G(2,4) joint refine, so the comparison isolates the
hypothesis-generation/selection restructure. Reports med e_R / <5 / e_t / e_s + time/pair.
Usage: cmp_unified_solver.py <glob> <label> [NSAMP]
"""
import glob, sys, time, numpy as np, torch
sys.path.insert(0, 'third_party/ScalePluckerNet')
from lib.sim3_solver import (Sim3Solver, solve_translation_scale, _rot_from_2_batch,
                             _skew, _yz_np, _s2_np)
import os
pat, label = sys.argv[1], sys.argv[2]
NSAMP = int(sys.argv[3]) if len(sys.argv) > 3 else 800
NOREFINE = os.environ.get('NOREFINE', '0') == '1'
G13d, TAUS, RBd = 12.0, (2., 4., 6.), 3.0
G13 = np.cos(np.deg2rad(G13d)); RB = np.deg2rad(RBd); COST = np.array([np.cos(np.deg2rad(a)) for a in TAUS])
def rerr(R, Rg): return float(np.degrees(np.arccos(np.clip((np.trace(R@Rg.T)-1)/2, -1, 1))))

def g24_batch(dq, mq, dr, mr, Rs, ts, ss):
    """Rs (H,3,3), ts (H,3), ss (H,). dq/mq/dr/mr (3,K). -> score (H,) = sum_taus inlier count."""
    H = len(Rs); K = dq.shape[1]
    Yr = _yz_np(np.cross(mr.T, dr.T), dr.T)                       # (K,4,2)
    out = np.empty(H)
    for lo in range(0, H, 150):
        Rc, tc, sc = Rs[lo:lo+150], ts[lo:lo+150], ss[lo:lo+150]; h = len(Rc)
        d_t = np.einsum('hij,jn->hin', Rc, dq)                    # (h,3,K)
        m_t = sc[:, None, None]*np.einsum('hij,jn->hin', Rc, mq) + np.cross(tc[:, :, None], d_t, axis=1)
        Yq = _yz_np(np.transpose(np.cross(m_t, d_t, axis=1), (0, 2, 1)), np.transpose(d_t, (0, 2, 1)))  # (h,K,4,2)
        M = np.einsum('hkai,kaj->hkij', Yq, Yr)                   # (h,K,2,2)
        cs = _s2_np(M)                                            # (h,K)
        out[lo:lo+150] = ((cs[:, :, None] > COST[None, None, :]).sum(1)).sum(1)
    return out

def solve_ts_batch(plq, plr, idxA, idxB, Rs):
    """Rs (H,3,3) with lines (idxA[h],idxB[h]) -> t (H,3), s (H,) via 2-line normal eqns."""
    H = len(Rs)
    mA, dA, m2A = plq[:3, idxA].T, plq[3:, idxA].T, plr[:3, idxA].T   # (H,3)
    mB, dB, m2B = plq[:3, idxB].T, plq[3:, idxB].T, plr[:3, idxB].T
    A = np.zeros((H, 6, 4)); b = np.zeros((H, 6))
    for j, (m1, d1, m2) in enumerate([(mA, dA, m2A), (mB, dB, m2B)]):
        Rd = np.einsum('hij,hj->hi', Rs, d1); Rm = np.einsum('hij,hj->hi', Rs, m1)
        r = 3*j
        A[:, r:r+3, 0] = 0; A[:, r+0, 1] = Rd[:, 2]; A[:, r+0, 2] = -Rd[:, 1]
        A[:, r+1, 0] = -Rd[:, 2]; A[:, r+1, 2] = Rd[:, 0]
        A[:, r+2, 0] = Rd[:, 1]; A[:, r+2, 1] = -Rd[:, 0]
        A[:, r:r+3, 3] = Rm; b[:, r:r+3] = m2
    AtA = np.einsum('hij,hik->hjk', A, A) + 1e-9*np.eye(4)
    Atb = np.einsum('hij,hi->hj', A, b)
    x = np.linalg.solve(AtA, Atb)
    return x[:, :3], x[:, 3]

def refine(plq, plr, idx, R, t, s, n_iter=60):
    if NOREFINE: return R, t, s
    mq, dq, mr, dr = plq[:3, idx], plq[3:, idx], plr[:3, idx], plr[3:, idx]
    Yr = _yz_np(np.cross(mr.T, dr.T), dr.T)
    def _e(w):
        th = np.linalg.norm(w)
        if th < 1e-12: return np.eye(3)
        k = w/th; K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        return np.eye(3)+np.sin(th)*K+(1-np.cos(th))*K@K
    def g(R, t, s):
        d_t = R@dq; m_t = s*(R@mq)+np.cross(t[None, :], d_t.T).T
        Yq = _yz_np(np.cross(m_t.T, d_t.T), d_t.T); M = np.einsum('nak,nal->nkl', Yq, Yr)
        th = np.arccos(np.clip(_s2_np(M), -1, 1)); w = 1/(1+(th/RB)**2); return ((M**2).sum((1, 2))*w).sum()
    eps = 1e-4; step = .05; cur = g(R, t, s)
    for _ in range(n_iter):
        gr = np.zeros(7)
        for k in range(3):
            w = np.zeros(3); w[k] = eps; gr[k] = (g(_e(w)@R, t, s)-g(_e(-w)@R, t, s))/(2*eps)
        for k in range(3):
            e = np.zeros(3); e[k] = eps; gr[3+k] = (g(R, t+e, s)-g(R, t-e, s))/(2*eps)
        gr[6] = (g(R, t, s*np.exp(eps))-g(R, t, s*np.exp(-eps)))/(2*eps)
        if np.linalg.norm(gr) < 1e-9: break
        for _bt in range(20):
            Rn = _e(step*gr[:3])@R; tn = t+step*gr[3:6]; sn = s*np.exp(step*gr[6]); v = g(Rn, tn, sn)
            if v > cur: R, t, s, cur = Rn, tn, sn, v; step *= 1.3; break
            step *= .5
        else: break
    return R, t, s

def current(solver, plq, plr):
    w = None
    R = solver.grass_ransac_rotation(plq, plr, w=w, thresh_deg=16., n_modes=12)[0][0]
    idx = np.where(np.abs(((R@plq[3:])*plr[3:]).sum(0)) > G13)[0]
    rng = np.random.default_rng(0); best = (-1, None, None)
    if len(idx) >= 2:
        for _ in range(NSAMP):
            a, b = rng.choice(idx, 2, replace=False)
            t2, s2 = solve_translation_scale(plq[:, [a, b]], plr[:, [a, b]], R)
            if not (0.05 < s2 < 20): continue
            cv = _g24_one(plq, plr, idx, R, np.asarray(t2), s2)
            sc = sum(int((cv > c).sum()) for c in COST)
            if sc > best[0]: best = (sc, np.asarray(t2), s2)
    t0, s0 = (best[1], best[2]) if best[1] is not None else (np.zeros(3), 1.0)
    return refine(plq, plr, idx if len(idx) >= 2 else np.arange(plq.shape[1]), R.copy(), t0.copy(), s0)

def _g24_one(plq, plr, idx, R, t, s):
    mq, dq, mr, dr = plq[:3, idx], plq[3:, idx], plr[:3, idx], plr[3:, idx]
    d_t = R@dq; m_t = s*(R@mq)+np.cross(t[None, :], d_t.T).T
    Yq = _yz_np(np.cross(m_t.T, d_t.T), d_t.T); Yr = _yz_np(np.cross(mr.T, dr.T), dr.T)
    return _s2_np(np.einsum('nak,nal->nkl', Yq, Yr))

def refit_rot(plq, plr, idx, R, rb_deg=8.6, n_iter=15):        # robust chordal Procrustes on dir inliers
    dq, dr = plq[3:, idx].T, plr[3:, idx].T; rbr = np.deg2rad(rb_deg)
    for _ in range(n_iter):
        dot = (dq@R.T*dr).sum(1); sg = np.sign(dot)
        th = np.arccos(np.clip(np.abs(dot), 0, 1)); w = sg/(1.0+(th/rbr)**2)
        U, _, Vt = np.linalg.svd((dr*w[:, None]).T@dq)
        Rn = U@np.diag([1, 1, np.linalg.det(U@Vt)])@Vt
        if np.linalg.norm(Rn-R) < 1e-9: R = Rn; break
        R = Rn
    return R

def _unified_core(solver, plq, plr, do_refit):
    K = plq.shape[1]; rng = np.random.default_rng(0)
    A = rng.integers(0, K, NSAMP); B = rng.integers(0, K, NSAMP); m = A != B
    A, B = A[m], B[m]
    dqA, dqB = plq[3:, A].T, plq[3:, B].T; drA, drB = plr[3:, A].T, plr[3:, B].T
    Rs2 = _rot_from_2_batch(dqA, dqB, drA, drB)
    M = Rs2.shape[1]; Rs = Rs2.reshape(2*M, 3, 3)
    idxA = np.tile(A, 2); idxB = np.tile(B, 2)
    ts, ss = solve_ts_batch(plq, plr, idxA, idxB, Rs)
    ok = (ss > 0.05) & (ss < 20)
    if not ok.any():
        return np.eye(3), np.zeros(3), 1.0
    Rs, ts, ss = Rs[ok], ts[ok], ss[ok]
    sc = g24_batch(plq[3:], plq[:3], plr[3:], plr[:3], Rs, ts, ss)
    bi = int(np.argmax(sc)); R, t, s = Rs[bi], ts[bi], float(ss[bi])
    idx = np.where(np.abs(((R@plq[3:])*plr[3:]).sum(0)) > G13)[0]
    if len(idx) < 2: idx = np.arange(plq.shape[1])
    if do_refit and len(idx) >= 2:
        R = refit_rot(plq, plr, idx, R)                        # lift off the minimal-set cliff
        idx = np.where(np.abs(((R@plq[3:])*plr[3:]).sum(0)) > G13)[0]
        if len(idx) < 2: idx = np.arange(plq.shape[1])
    return refine(plq, plr, idx, R.copy(), np.asarray(t).copy(), s)

def unified(solver, plq, plr): return _unified_core(solver, plq, plr, False)
def unified_refit(solver, plq, plr): return _unified_core(solver, plq, plr, True)

def _unified_orig(solver, plq, plr):
    K = plq.shape[1]; rng = np.random.default_rng(0)
    A = rng.integers(0, K, NSAMP); B = rng.integers(0, K, NSAMP); m = A != B
    A, B = A[m], B[m]
    dqA, dqB = plq[3:, A].T, plq[3:, B].T; drA, drB = plr[3:, A].T, plr[3:, B].T
    Rs2 = _rot_from_2_batch(dqA, dqB, drA, drB)                   # (2,M,3,3)
    M = Rs2.shape[1]; Rs = Rs2.reshape(2*M, 3, 3)
    idxA = np.tile(A, 2); idxB = np.tile(B, 2)
    ts, ss = solve_ts_batch(plq, plr, idxA, idxB, Rs)
    ok = (ss > 0.05) & (ss < 20)
    if not ok.any():
        return np.eye(3), np.zeros(3), 1.0
    Rs, ts, ss, idxA, idxB = Rs[ok], ts[ok], ss[ok], idxA[ok], idxB[ok]
    sc = g24_batch(plq[3:], plq[:3], plr[3:], plr[:3], Rs, ts, ss)
    bi = int(np.argmax(sc)); R, t, s = Rs[bi], ts[bi], float(ss[bi])
    idx = np.where(np.abs(((R@plq[3:])*plr[3:]).sum(0)) > G13)[0]
    if len(idx) < 2: idx = np.arange(plq.shape[1])
    return refine(plq, plr, idx, R.copy(), t.copy(), s)

SOLVERS = [('current', current), ('unified', unified), ('unified+refit', unified_refit)]
acc = {nm: ([], [], [], 0.0) for nm, _ in SOLVERS}
files = sorted(glob.glob(pat)); n = 0
for f in files:
    d = np.load(f); corr = d['corr']
    R_gt, s_gt, t_gt = d['R_gt'], float(d['s_gt']), d['t_gt'].reshape(3)
    solver = Sim3Solver((d['q1'], d['q2']), (d['r1'], d['r2']), device=torch.device('cpu'))
    plq = solver.p_q[corr[:, 0]].T.astype(float); plr = solver.p_r[corr[:, 1]].T.astype(float)
    for name, fn in SOLVERS:
        t0 = time.perf_counter(); R, t, s = fn(solver, plq, plr); dt = time.perf_counter()-t0
        eR, eT, eS, tt = acc[name]
        eR.append(rerr(R, R_gt)); eT.append(np.linalg.norm(np.asarray(t)/solver.alpha - t_gt))
        eS.append(abs(s-s_gt)/s_gt*100); acc[name] = (eR, eT, eS, tt+dt)
    n += 1
print(f"\n=== {label}  n={n}  NSAMP={NSAMP} ===")
print(f"{'solver':<14}{'med e_R':>9}{'<5':>5}{'med e_t':>10}{'med e_s':>9}{'time/pair':>11}")
for name, _ in SOLVERS:
    eR, eT, eS, tt = acc[name]; eR, eT, eS = map(np.array, (eR, eT, eS))
    print(f"{name:<14}{np.median(eR):>8.2f}{int((eR<5).sum()):>4}{np.median(eT):>9.3f}m{np.median(eS):>8.1f}%{tt/n:>10.3f}s")
