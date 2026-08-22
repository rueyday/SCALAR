"""Speed of batched rotation solvers for the unified 3-line solver (all give the SAME
least-squares Procrustes R, so this is pure speed). Also profiles the one-pass solve to
show rotation's share of total. Uses real hypotheses from a cached pair.
Usage: bench_rotation_solver.py <cache.pkl>
"""
import sys, time, pickle, numpy as np, torch
sys.path.insert(0, 'third_party/ScalePluckerNet')
from lib.sim3_solver import Sim3Solver, _yz_np, _s2_np
NSAMP = 4000; TOPK = 200
def maxabs_signs(D):
    j = np.abs(D).argmax(-1); return np.sign(np.take_along_axis(D, j[..., None], -1))[..., 0]

def r_svd(M):                                    # baseline: batched SVD Procrustes
    U, _, Vt = np.linalg.svd(M)
    d = np.linalg.det(U@Vt); Dg = np.zeros_like(M); Dg[:, 0, 0] = Dg[:, 1, 1] = 1; Dg[:, 2, 2] = d
    return U@Dg@Vt
def r_eigh(M):                                   # polar via symmetric eigh of M^T M
    S = np.einsum('nij,nik->njk', M, M)          # M^T M (SPD)
    w, V = np.linalg.eigh(S)                      # ascending eigenvalues, V orthonormal cols
    w = np.clip(w, 1e-12, None); isw = 1.0/np.sqrt(w)
    isq = V @ (np.transpose(V, (0, 2, 1))*isw[:, :, None])   # (M^T M)^{-1/2} = V diag(1/sqrt w) V^T
    R = M @ isq                                   # polar factor U V^T (det +/-1)
    neg = np.linalg.det(R) < 0                     # reflection -> flip smallest-sigma axis (idx 0, ascending)
    if neg.any():
        Vf = V[neg].copy(); Vf[:, :, 0] *= -1
        isq2 = Vf @ (np.transpose(V[neg], (0, 2, 1))*isw[neg][:, :, None])
        R[neg] = M[neg] @ isq2
    return R
def r_svd32(M): return r_svd(M.astype(np.float32)).astype(np.float64)
def r_eigh32(M): return r_eigh(M.astype(np.float32)).astype(np.float64)
def r_eigh_hyb(M):                               # eigh-polar + SVD fallback for near-degenerate M
    S = np.einsum('nij,nik->njk', M, M); w, V = np.linalg.eigh(S)
    ill = w[:, 0] <= 1e-6*w[:, 2]                 # smallest sigma ~ 0 -> polar unstable
    wc = np.clip(w, 1e-12, None); isw = 1.0/np.sqrt(wc)
    isq = V @ (np.transpose(V, (0, 2, 1))*isw[:, :, None]); R = M @ isq
    neg = np.linalg.det(R) < 0
    if neg.any():
        Vf = V[neg].copy(); Vf[:, :, 0] *= -1
        R[neg] = M[neg] @ (Vf @ (np.transpose(V[neg], (0, 2, 1))*isw[neg][:, :, None]))
    if ill.any(): R[ill] = r_svd(M[ill])          # exact for the ~1% rank-deficient triples
    return R
def r_quat(M):                                   # Horn quaternion via 4x4 symmetric eigh
    Sxx, Sxy, Sxz = M[:, 0, 0], M[:, 0, 1], M[:, 0, 2]
    Syx, Syy, Syz = M[:, 1, 0], M[:, 1, 1], M[:, 1, 2]
    Szx, Szy, Szz = M[:, 2, 0], M[:, 2, 1], M[:, 2, 2]
    N = np.empty((len(M), 4, 4))
    N[:, 0, 0] = Sxx+Syy+Szz; N[:, 0, 1] = Syz-Szy; N[:, 0, 2] = Szx-Sxz; N[:, 0, 3] = Sxy-Syx
    N[:, 1, 1] = Sxx-Syy-Szz; N[:, 1, 2] = Sxy+Syx; N[:, 1, 3] = Szx+Sxz
    N[:, 2, 2] = -Sxx+Syy-Szz; N[:, 2, 3] = Syz+Szy; N[:, 3, 3] = -Sxx-Syy+Szz
    N[:, 1, 0] = N[:, 0, 1]; N[:, 2, 0] = N[:, 0, 2]; N[:, 2, 1] = N[:, 1, 2]
    N[:, 3, 0] = N[:, 0, 3]; N[:, 3, 1] = N[:, 1, 3]; N[:, 3, 2] = N[:, 2, 3]
    w, V = np.linalg.eigh(N); q = V[:, :, -1]     # top eigenvector = quaternion (w,x,y,z)
    a, b, c, dd = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    R = np.empty((len(M), 3, 3))
    R[:, 0, 0] = 1-2*(c*c+dd*dd); R[:, 0, 1] = 2*(b*c-a*dd); R[:, 0, 2] = 2*(b*dd+a*c)
    R[:, 1, 0] = 2*(b*c+a*dd); R[:, 1, 1] = 1-2*(b*b+dd*dd); R[:, 1, 2] = 2*(c*dd-a*b)
    R[:, 2, 0] = 2*(b*dd-a*c); R[:, 2, 1] = 2*(c*dd+a*b); R[:, 2, 2] = 1-2*(b*b+c*c)
    return R
def r_ns(M, iters=8):                             # Newton-Schulz polar iteration (matmuls only)
    nrm = np.sqrt((M*M).sum((1, 2)))[:, None, None]
    a = M/np.maximum(nrm, 1e-12)
    for _ in range(iters):
        a = 1.5*a - 0.5*(a @ np.transpose(a, (0, 2, 1)) @ a)
    d = np.linalg.det(a); Dg = np.zeros_like(M); Dg[:, 0, 0] = Dg[:, 1, 1] = 1; Dg[:, 2, 2] = np.sign(d)
    U, _, Vt = np.linalg.svd(a); return U@Dg@Vt if False else a*np.sign(d)[:, None, None]

# build real M = sum_l dr_l dq_l^T from a cached pair's triples
cache = pickle.load(open(sys.argv[1], 'rb')); d0 = next(iter(cache.values()))
solver = Sim3Solver((d0['q1'], d0['q2']), (d0['r1'], d0['r2']), device=torch.device('cpu'))
prob = d0['prob']; nq = prob.shape[1]; k = min(TOPK, prob.size)
flat = np.argpartition(prob.ravel(), -k)[-k:]; ir = flat//nq; iq = flat % nq
plq = solver.p_q[iq].T.astype(float); plr = solver.p_r[ir].T.astype(float); K = plq.shape[1]
rng = np.random.default_rng(0); T = rng.integers(0, K, (NSAMP, 3)); T = T[np.array([len(set(r)) == 3 for r in T])]
Dq = np.stack([plq[3:, T[:, l]].T for l in range(3)], 1); Dr = np.stack([plr[3:, T[:, l]].T for l in range(3)], 1)
sq, sr = maxabs_signs(Dq), maxabs_signs(Dr); Dq *= sq[..., None]; Dr *= sr[..., None]
M = np.einsum('nli,nlj->nij', Dr, Dq)            # (H,3,3) Procrustes cross-covariance
print(f"batch H={len(M)} 3x3 matrices\n")

def rot_diff(Ra, Rb):
    c = (np.trace(Ra@np.transpose(Rb, (0, 2, 1)), axis1=1, axis2=2)-1)/2
    return np.degrees(np.arccos(np.clip(c, -1, 1)))
Rref = r_svd(M)
print(f"{'method':<16}{'time (ms)':>11}{'speedup':>9}{'med Δ':>10}{'p99 Δ':>10}{'max Δ (deg)':>13}")
base = None
for name, fn in [('svd64 (current)', r_svd), ('svd32', r_svd32), ('eigh-polar64', r_eigh),
                 ('eigh-hybrid', r_eigh_hyb), ('quaternion', r_quat), ('newton-schulz', r_ns)]:
    for _ in range(3): fn(M)                       # warmup
    t0 = time.perf_counter(); [fn(M) for _ in range(20)]; dt = (time.perf_counter()-t0)/20*1000
    base = base or dt; dd = rot_diff(fn(M), Rref)
    print(f"{name:<16}{dt:>10.2f}{base/dt:>8.2f}x{np.nanmedian(dd):>9.1e}{np.nanpercentile(dd, 99):>10.1e}{float(np.nanmax(dd)):>12.1e}")

# profile the one-pass solve components
def solve_ts_batch(Mq, Dq, Mr, Rs):
    NS, L, _ = Mq.shape; Rd = np.einsum('nij,nlj->nli', Rs, Dq); Rm = np.einsum('nij,nlj->nli', Rs, Mq)
    A = np.zeros((NS, 3*L, 4)); b = np.zeros((NS, 3*L))
    for l in range(L):
        r = 3*l; rd = Rd[:, l]
        A[:, r+0, 1] = rd[:, 2]; A[:, r+0, 2] = -rd[:, 1]; A[:, r+1, 0] = -rd[:, 2]; A[:, r+1, 2] = rd[:, 0]
        A[:, r+2, 0] = rd[:, 1]; A[:, r+2, 1] = -rd[:, 0]; A[:, r:r+3, 3] = Rm[:, l]; b[:, r:r+3] = Mr[:, l]
    AtA = np.einsum('nij,nik->njk', A, A)+1e-9*np.eye(4)
    return np.linalg.solve(AtA, np.einsum('nij,ni->nj', A, b))
Mq = np.stack([plq[:3, T[:, l]].T for l in range(3)], 1)*sq[..., None]
Mr = np.stack([plr[:3, T[:, l]].T for l in range(3)], 1)*sr[..., None]
Rs = Rref
def g24(dq, mq, dr, mr, Rs, ts, ss):
    Yr = _yz_np(np.cross(mr.T, dr.T), dr.T); out = np.empty(len(Rs))
    for lo in range(0, len(Rs), 150):
        Rc, tc, sc = Rs[lo:lo+150], ts[lo:lo+150], ss[lo:lo+150]
        d_t = np.einsum('hij,jn->hin', Rc, dq)
        m_t = sc[:, None, None]*np.einsum('hij,jn->hin', Rc, mq)+np.cross(tc[:, :, None], d_t, axis=1)
        Yq = _yz_np(np.transpose(np.cross(m_t, d_t, axis=1), (0, 2, 1)), np.transpose(d_t, (0, 2, 1)))
        out[lo:lo+150] = _s2_np(np.einsum('hkai,kaj->hkij', Yq, Yr)).sum(1)
    return out
def tm(fn, n=20):
    fn(); t0 = time.perf_counter()
    for _ in range(n): fn()
    return (time.perf_counter()-t0)/n*1000
t_rot = tm(lambda: r_svd(M)); x = solve_ts_batch(Mq, Dq, Mr, Rs); ts, ss = x[:, :3], x[:, 3]
t_ts = tm(lambda: solve_ts_batch(Mq, Dq, Mr, Rs)); t_g = tm(lambda: g24(plq[3:], plq[:3], plr[3:], plr[:3], Rs, ts, ss))
tot = t_rot+t_ts+t_g
print(f"\none-pass component profile (per pair):  rotation {t_rot:.1f}ms ({100*t_rot/tot:.0f}%)  "
      f"(t,s) {t_ts:.1f}ms ({100*t_ts/tot:.0f}%)  G(2,4) {t_g:.1f}ms ({100*t_g/tot:.0f}%)")
