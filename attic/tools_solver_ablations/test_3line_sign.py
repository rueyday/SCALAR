"""3-line unified Sim(3): does a GEOMETRIC sign canon (orient each line toward where
it meets the other two) match full sign-ENUMERATION, without the enum cost?
Raw selected-hypothesis quality (NO final refine) on the 20%-inlier sets.

Variants (each: sample NSAMP triples -> rotation(s) -> 3-line (t,s) -> G(2,4) select best):
  2line-enum : 2 lines, 2-sign SVD (the current unified baseline)
  3line-hemi : 3 lines, max-abs-hemisphere sign canon (naive, no enum)
  3line-geom : 3 lines, geometric winding sign canon (USER IDEA, no enum, hemi fallback)
  3line-enum4: 3 lines, all 4 sign patterns emitted to G(2,4) (robust ceiling, slow)
Usage: test_3line_sign.py <glob> <label> [NSAMP]
"""
import glob, os, sys, time, numpy as np, torch
sys.path.insert(0, 'third_party/ScalePluckerNet')
from lib.sim3_solver import Sim3Solver, _rot_from_2_batch, _yz_np, _s2_np
pat, label = sys.argv[1], sys.argv[2]
NSAMP = int(sys.argv[3]) if len(sys.argv) > 3 else 500
INLIER_FRAC = float(os.environ.get('INLIER_FRAC', '0'))     # 0 = native; else resample outliers to hit it
_rs = np.random.default_rng(7)
TAUS = (2., 4., 6.); COST = np.array([np.cos(np.deg2rad(a)) for a in TAUS])
def rerr(R, Rg): return float(np.degrees(np.arccos(np.clip((np.trace(R@Rg.T)-1)/2, -1, 1))))

def hemi_sign(d):                                   # (...,3) -> sign making max-|comp| positive
    j = np.abs(d).argmax(-1)
    return np.sign(np.take_along_axis(d, j[..., None], -1))[..., 0]

def closest_pt(p0i, di, p0j, dj):                   # point on line i closest to line j (NS,3)
    n = np.cross(di, dj); n2 = (n*n).sum(-1, keepdims=True)
    num = (np.cross(p0j-p0i, dj)*n).sum(-1, keepdims=True)
    with np.errstate(invalid='ignore', divide='ignore'):
        t = num/n2
    return p0i + di*t                               # nan row where parallel (n2~0)

def geom_signs(M, D):                               # M,D: (NS,L,3) -> signs (NS,L); winds line i
    L = D.shape[1]; p0 = np.cross(D, M)             # closest-to-origin point per line (sign-invariant)
    sg = np.empty((len(D), L))
    for i in range(L):
        j, k = (i+1) % L, (i-1) % L                 # neighbours in the cyclic tuple
        vij = closest_pt(p0[:, i], D[:, i], p0[:, j], D[:, j])
        vik = closest_pt(p0[:, i], D[:, i], p0[:, k], D[:, k])
        w = vij - vik                               # ~ +/- d_i (winding along line i)
        proj = (D[:, i]*w).sum(-1); s = np.sign(proj)
        bad = ~np.isfinite(proj) | (np.abs(proj) < 1e-6)   # concurrent/parallel -> fallback
        sg[:, i] = np.where(bad, hemi_sign(D[:, i]), s)
    return sg

def procrustes_batch(Dq, Dr):                       # (NS,L,3) matched dirs -> R (NS,3,3)
    H = np.einsum('nli,nlj->nij', Dr, Dq)
    U, _, Vt = np.linalg.svd(H)
    det = np.linalg.det(U @ Vt)
    D = np.zeros((len(H), 3, 3)); D[:, 0, 0] = D[:, 1, 1] = 1.0; D[:, 2, 2] = det
    return U @ D @ Vt

def solve_ts_batch(Mq, Dq, Mr, Rs):                 # L-line (t,s): Mq,Dq,Mr (NS,L,3), Rs (NS,3,3)
    NS, L, _ = Mq.shape
    Rd = np.einsum('nij,nlj->nli', Rs, Dq); Rm = np.einsum('nij,nlj->nli', Rs, Mq)
    A = np.zeros((NS, 3*L, 4)); b = np.zeros((NS, 3*L))
    for l in range(L):
        r = 3*l; rd = Rd[:, l]
        A[:, r+0, 1] = rd[:, 2]; A[:, r+0, 2] = -rd[:, 1]
        A[:, r+1, 0] = -rd[:, 2]; A[:, r+1, 2] = rd[:, 0]
        A[:, r+2, 0] = rd[:, 1]; A[:, r+2, 1] = -rd[:, 0]
        A[:, r:r+3, 3] = Rm[:, l]; b[:, r:r+3] = Mr[:, l]
    AtA = np.einsum('nij,nik->njk', A, A) + 1e-9*np.eye(4); Atb = np.einsum('nij,ni->nj', A, b)
    x = np.linalg.solve(AtA, Atb)
    return x[:, :3], x[:, 3]

def g24_batch(dq, mq, dr, mr, Rs, ts, ss):          # score (H,)=sum_taus inlier count over all K
    Yr = _yz_np(np.cross(mr.T, dr.T), dr.T); out = np.empty(len(Rs))
    for lo in range(0, len(Rs), 150):
        Rc, tc, sc = Rs[lo:lo+150], ts[lo:lo+150], ss[lo:lo+150]
        d_t = np.einsum('hij,jn->hin', Rc, dq)
        m_t = sc[:, None, None]*np.einsum('hij,jn->hin', Rc, mq) + np.cross(tc[:, :, None], d_t, axis=1)
        Yq = _yz_np(np.transpose(np.cross(m_t, d_t, axis=1), (0, 2, 1)), np.transpose(d_t, (0, 2, 1)))
        cs = _s2_np(np.einsum('hkai,kaj->hkij', Yq, Yr))
        out[lo:lo+150] = (cs[:, :, None] > COST[None, None, :]).sum(1).sum(1)
    return out

def select(plq, plr, Rs, ts, ss):                   # keep best by G(2,4), return raw (R,t,s)
    ok = (ss > 0.05) & (ss < 20)
    if not ok.any(): return np.eye(3), np.zeros(3), 1.0
    Rs, ts, ss = Rs[ok], ts[ok], ss[ok]
    sc = g24_batch(plq[3:], plq[:3], plr[3:], plr[:3], Rs, ts, ss)
    bi = int(np.argmax(sc)); return Rs[bi], ts[bi], float(ss[bi])

def sample_tuples(K, rng, n, L):
    T = rng.integers(0, K, (n, L))
    good = np.array([len(set(row)) == L for row in T])          # all L distinct
    return T[good]

def run_2line(plq, plr):
    K = plq.shape[1]; rng = np.random.default_rng(0)
    A = rng.integers(0, K, NSAMP); B = rng.integers(0, K, NSAMP); m = A != B; A, B = A[m], B[m]
    Rs2 = _rot_from_2_batch(plq[3:, A].T, plq[3:, B].T, plr[3:, A].T, plr[3:, B].T)
    Mrow = Rs2.shape[1]; Rs = Rs2.reshape(2*Mrow, 3, 3)
    ia, ib = np.tile(A, 2), np.tile(B, 2)
    Mq = np.stack([plq[:3, ia].T, plq[:3, ib].T], 1); Dq = np.stack([plq[3:, ia].T, plq[3:, ib].T], 1)
    Mr = np.stack([plr[:3, ia].T, plr[:3, ib].T], 1)
    ts, ss = solve_ts_batch(Mq, Dq, Mr, Rs); return select(plq, plr, Rs, ts, ss)

def _enum_patterns(L):                              # 2^(L-1) ref sign patterns (line0 fixed)
    import itertools
    return [(1,) + p for p in itertools.product((1, -1), repeat=L-1)]

def run_Nline(plq, plr, L, mode):
    K = plq.shape[1]; rng = np.random.default_rng(0)
    T = sample_tuples(K, rng, NSAMP, L)
    if len(T) == 0: return np.eye(3), np.zeros(3), 1.0
    Dq = np.stack([plq[3:, T[:, l]].T for l in range(L)], 1)   # (NS,L,3)
    Dr = np.stack([plr[3:, T[:, l]].T for l in range(L)], 1)
    Mq = np.stack([plq[:3, T[:, l]].T for l in range(L)], 1)
    Mr = np.stack([plr[:3, T[:, l]].T for l in range(L)], 1)
    if mode == 'enum':
        sq = hemi_sign(Dq); Dqc = Dq*sq[..., None]; Mqc = Mq*sq[..., None]
        Rl, Ml, Dl, Mrl = [], [], [], []
        for p in _enum_patterns(L):
            pa = np.array(p)[None, :, None]
            Rl.append(procrustes_batch(Dqc, Dr*pa)); Ml.append(Mqc); Dl.append(Dqc); Mrl.append(Mr*pa)
        Rs = np.concatenate(Rl)
        ts, ss = solve_ts_batch(np.concatenate(Ml), np.concatenate(Dl), np.concatenate(Mrl), Rs)
        return select(plq, plr, Rs, ts, ss)
    sq, sr = (geom_signs(Mq, Dq), geom_signs(Mr, Dr)) if mode == 'geom' else (hemi_sign(Dq), hemi_sign(Dr))
    Dqc = Dq*sq[..., None]; Drc = Dr*sr[..., None]; Mqc = Mq*sq[..., None]; Mrc = Mr*sr[..., None]
    Rs = procrustes_batch(Dqc, Drc)
    ts, ss = solve_ts_batch(Mqc, Dqc, Mrc, Rs); return select(plq, plr, Rs, ts, ss)

SOLVERS = [('2line-enum', lambda q, r: run_2line(q, r)),
           ('3line-hemi', lambda q, r: run_Nline(q, r, 3, 'hemi')),
           ('3line-geom', lambda q, r: run_Nline(q, r, 3, 'geom')),
           ('3line-enum', lambda q, r: run_Nline(q, r, 3, 'enum')),
           ('4line-hemi', lambda q, r: run_Nline(q, r, 4, 'hemi')),
           ('4line-geom', lambda q, r: run_Nline(q, r, 4, 'geom')),
           ('4line-enum', lambda q, r: run_Nline(q, r, 4, 'enum'))]
acc = {nm: ([], [], [], 0.0) for nm, _ in SOLVERS}
files = sorted(glob.glob(pat)); n = 0; fr = []
for f in files:
    d = np.load(f); corr = d['corr']
    if INLIER_FRAC > 0:                                      # keep all inliers, subsample outliers
        inl = d['inlier'].astype(bool); ii = np.where(inl)[0]; oo = np.where(~inl)[0]
        n_out = min(len(oo), int(round(len(ii)*(1-INLIER_FRAC)/INLIER_FRAC)))
        sel = np.concatenate([ii, _rs.choice(oo, n_out, replace=False)]); _rs.shuffle(sel)
        corr = corr[sel]; fr.append(len(ii)/len(sel))
    R_gt, s_gt, t_gt = d['R_gt'], float(d['s_gt']), d['t_gt'].reshape(3)
    solver = Sim3Solver((d['q1'], d['q2']), (d['r1'], d['r2']), device=torch.device('cpu'))
    plq = solver.p_q[corr[:, 0]].T.astype(float); plr = solver.p_r[corr[:, 1]].T.astype(float)
    for name, fn in SOLVERS:
        t0 = time.perf_counter(); R, t, s = fn(plq, plr); dt = time.perf_counter()-t0
        eR, eT, eS, tt = acc[name]
        eR.append(rerr(R, R_gt)); eT.append(np.linalg.norm(np.asarray(t)/solver.alpha - t_gt))
        eS.append(abs(s-s_gt)/s_gt*100); acc[name] = (eR, eT, eS, tt+dt)
    n += 1
frac = f"{np.mean(fr)*100:.0f}% inliers" if fr else "native ~20% inliers"
print(f"\n=== {label}  n={n}  NSAMP={NSAMP}  {frac}  (raw hypothesis, NO refine) ===")
print(f"{'solver':<13}{'med e_R':>9}{'<5':>5}{'med e_t':>10}{'med e_s':>9}{'time/pair':>11}")
for name, _ in SOLVERS:
    eR, eT, eS, tt = acc[name]; eR, eT, eS = map(np.array, (eR, eT, eS))
    print(f"{name:<13}{np.median(eR):>8.2f}{int((eR<5).sum()):>4}{np.median(eT):>9.3f}m{np.median(eS):>8.1f}%{tt/n:>10.3f}s")
