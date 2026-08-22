"""Final JOINT (R,t,s) refinement study. Init = cached rotation + 2-line/G(2,4)
(t,s). Refine jointly by L2 (weighted linear P=sR,t) OR the G(2,4) manifold
(numerical GN on the affine-Grassmann distance), over three inlier pools:
  ransac : tight G(2,4)-consensus of the winning pose (fewest)
  g13    : direction gate 16deg (medium)
  g24    : all top-k correspondences = original G(2,4) scoring pool (biggest)
Reports median e_R / <5 / e_t(m) / e_s(%) per (objective x pool) + the no-refine init.
Usage: eval_joint_refine.py <cache> <glob> <label>
"""
import glob, os, sys, pickle, numpy as np, torch
sys.path.insert(0, 'third_party/ScalePluckerNet')
from lib.sim3_solver import Sim3Solver, solve_translation_scale, _skew, _yz_np, _s2_np
CACHE = pickle.load(open(sys.argv[1], 'rb')); pat, label = sys.argv[2], sys.argv[3]
gate = np.cos(np.deg2rad(16.0)); rng = np.random.default_rng(0); NSAMP = 300
G24L = (3.0, 6.0, 9.0)
def rerr(R, Rg): return float(np.degrees(np.arccos(np.clip((np.trace(R@Rg.T)-1)/2, -1, 1))))
def g24_score(plq, plr, idx, R, t, s):
    mq, dq, mr, dr = plq[:3, idx], plq[3:, idx], plr[:3, idx], plr[3:, idx]
    d_t = R@dq; m_t = s*(R@mq) + np.cross(t[None, :], d_t.T).T
    Yq = _yz_np(np.cross(m_t.T, d_t.T), d_t.T); Yr = _yz_np(np.cross(mr.T, dr.T), dr.T)
    return _s2_np(np.einsum('nak,nal->nkl', Yq, Yr))            # cos(theta2) per line
def init_ts(plq, plr, R, idxdir):                              # 2-line + G(2,4) filter
    best = (-1, None, None)
    for _ in range(NSAMP):
        a, b = rng.choice(idxdir, 2, replace=False)
        t2, s2 = solve_translation_scale(plq[:, [a, b]], plr[:, [a, b]], R)
        if not (0.05 < s2 < 20): continue
        cv = g24_score(plq, plr, idxdir, R, np.asarray(t2), s2)
        sc = sum(int((cv > np.cos(np.deg2rad(a2))).sum()) for a2 in G24L)
        if sc > best[0]: best = (sc, np.asarray(t2), s2)
    return (best[1], best[2]) if best[1] is not None else (np.zeros(3), 1.0)
def wrefine_sim3(L1, L2, R, t, s, w):                          # weighted linear P=sR,t step
    m1, d1, m2 = L1[:3], L1[3:], L2[:3]; N = L1.shape[1]; Rd1 = R@d1
    A = np.zeros((3*N, 12)); b = np.zeros(3*N)
    for i in range(N):
        r = 3*i
        for k in range(3): A[r+k, 3*k:3*k+3] = m1[:, i]        # vec(P) row-major
        A[r:r+3, 9:12] = -_skew(Rd1[:, i]); b[r:r+3] = m2[:, i]
    W = np.repeat(np.sqrt(np.maximum(w, 0)), 3)
    x = np.linalg.lstsq(A*W[:, None], b*W, rcond=None)[0]
    P = x[:9].reshape(3, 3); tt = x[9:]
    sc = abs(np.linalg.det(P))**(1/3)
    U, _, Vt = np.linalg.svd(P/max(sc, 1e-9)); Rn = U@np.diag([1, 1, np.linalg.det(U@Vt)])@Vt
    return Rn, tt, float(sc)
def refine_l2(plq, plr, idx, R, t, s, rb=0.1, n_iter=10):
    L1, L2 = plq[:, idx], plr[:, idx]
    for _ in range(n_iter):
        d_t = R@L1[3:]; pred = s*(R@L1[:3]) + np.cross(t[None, :], d_t.T).T
        res = np.linalg.norm(L2[:3]-pred, axis=0); w = 1.0/(1.0+(res/rb)**2)
        R, t, s = wrefine_sim3(L1, L2, R, t, s, w)
    return R, t, s
def _expm(w):
    th = np.linalg.norm(w)
    if th < 1e-12: return np.eye(3)
    k = w/th; K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3)+np.sin(th)*K+(1-np.cos(th))*K@K
def refine_g24(plq, plr, idx, R, t, s, rb_deg=6.0, n_iter=60, rot_only=False):  # SHIPPED rb=6
    rb_deg = float(os.environ.get('G24_REFINE_RB', str(rb_deg)))
    n_iter = int(os.environ.get('G24_REFINE_ITERS', str(n_iter)))
    mq, dq, mr, dr = plq[:3, idx], plq[3:, idx], plr[:3, idx], plr[3:, idx]
    Yr = _yz_np(np.cross(mr.T, dr.T), dr.T); rbr = np.deg2rad(rb_deg)
    def g(R, t, s):
        d_t = R@dq; m_t = s*(R@mq)+np.cross(t[None, :], d_t.T).T
        Yq = _yz_np(np.cross(m_t.T, d_t.T), d_t.T); M = np.einsum('nak,nal->nkl', Yq, Yr)
        th = np.arccos(np.clip(_s2_np(M), -1, 1)); w = 1.0/(1.0+(th/rbr)**2)
        return ((M**2).sum((1, 2))*w).sum()
    eps = 1e-4; step = 0.05; cur = g(R, t, s)
    for _ in range(n_iter):
        grad = np.zeros(7)
        for k in range(3):
            w = np.zeros(3); w[k] = eps
            grad[k] = (g(_expm(w)@R, t, s)-g(_expm(-w)@R, t, s))/(2*eps)
        if not rot_only:                                       # rotation-only freezes t,s
            for k in range(3):
                e = np.zeros(3); e[k] = eps
                grad[3+k] = (g(R, t+e, s)-g(R, t-e, s))/(2*eps)
            grad[6] = (g(R, t, s*np.exp(eps))-g(R, t, s*np.exp(-eps)))/(2*eps)
        gn = np.linalg.norm(grad)
        if gn < 1e-9: break
        for _bt in range(20):
            Rn = _expm(step*grad[:3])@R; tn = t+step*grad[3:6]; sn = s*np.exp(step*grad[6])
            v = g(Rn, tn, sn)
            if v > cur: R, t, s, cur = Rn, tn, sn, v; step *= 1.3; break
            step *= 0.5
        else: break
    return R, t, s
def refine_l2_rot(plq, plr, idx, R, rb_deg=8.6, n_iter=15):    # rotation-only: robust
    dq, dr = plq[3:, idx].T, plr[3:, idx].T; rbr = np.deg2rad(rb_deg)   # chordal Procrustes
    for _ in range(n_iter):
        dot = (dq@R.T*dr).sum(1); sg = np.sign(dot)
        th = np.arccos(np.clip(np.abs(dot), 0, 1)); w = sg/(1.0+(th/rbr)**2)
        U, _, Vt = np.linalg.svd((dr*w[:, None]).T@dq)
        Rn = U@np.diag([1, 1, np.linalg.det(U@Vt)])@Vt
        if np.linalg.norm(Rn-R) < 1e-9: R = Rn; break
        R = Rn
    return R
CONFIGS = ['init', 'G24joint/g13', 'G24joint/g24']
acc = {c: ([], [], []) for c in CONFIGS}
for f in sorted(glob.glob(pat)):
    if f not in CACHE: continue
    d = np.load(f); corr = d['corr']; R0 = CACHE[f]
    R_gt, s_gt, t_gt = d['R_gt'], float(d['s_gt']), d['t_gt'].reshape(3)
    s = Sim3Solver((d['q1'], d['q2']), (d['r1'], d['r2']), device=torch.device('cpu'))
    plq = s.p_q[corr[:, 0]].T.astype(float); plr = s.p_r[corr[:, 1]].T.astype(float)
    idxdir = np.where(np.abs(((R0@plq[3:])*plr[3:]).sum(0)) > gate)[0]
    if len(idxdir) < 3: continue
    t0, s0 = init_ts(plq, plr, R0, idxdir)
    cv = g24_score(plq, plr, np.arange(plq.shape[1]), R0, t0, s0)
    pools = {'g13': idxdir,
             'g24': np.arange(plq.shape[1])}                   # g13 = direction-inlier pool
    def rec(name, R, t, sc):
        acc[name][0].append(rerr(R, R_gt)); acc[name][1].append(np.linalg.norm(np.asarray(t)/s.alpha - t_gt))
        acc[name][2].append(abs(sc - s_gt)/s_gt*100)
    rec('init', R0, t0, s0)
    for pn, idx in pools.items():
        if len(idx) < 4:
            rec(f'G24joint/{pn}', R0, t0, s0); continue
        rec(f'G24joint/{pn}', *refine_g24(plq, plr, idx, R0.copy(), t0.copy(), s0))  # joint R,t,s
n = len(acc['init'][0])
print(f"\n=== {label}  n={n}   JOINT (R,t,s) refinement ===")
print(f"{'config':<12}{'med e_R':>9}{'<5':>6}{'med e_t':>10}{'med e_s':>9}")
for c in CONFIGS:
    eR, eT, eS = map(np.array, acc[c])
    print(f"{c:<12}{np.median(eR):>8.2f}{int((eR<5).sum()):>5}{np.median(eT):>9.3f}m{np.median(eS):>8.1f}%")
