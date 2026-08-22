"""2-line MINIMAL-SET (t,s), verified on the CURRENT INLIERS (not whole map).
Sample 2-line sets from the inliers -> closed-form (t,s) via plain OLS (no weighting
needed for a minimal set) -> score each by moment-residual consensus over the inlier
correspondences (scale-normalized tol tau*s, so s->0 hypotheses can't win) -> keep
best. INLIER=dir|pcm, NSAMP samples. Compares to the global weighted-LS baseline on
the same inliers. Usage: eval_ts_minimal.py <cache> <glob> <label>
"""
import glob, os, sys, pickle, numpy as np, torch
sys.path.insert(0, 'third_party/ScalePluckerNet')
from lib.sim3_solver import Sim3Solver, solve_translation_scale, _skew, _yz_np, _s2_np
CACHE = pickle.load(open(sys.argv[1], 'rb'))
pat, label = sys.argv[2], sys.argv[3]
gate = np.cos(np.deg2rad(16.0)); INL = os.environ.get('INLIER', 'dir')  # SHIPPED: G(1,3) direction gate
NLINE = int(os.environ.get('NLINE', '2'))
NSAMP = int(os.environ.get('NSAMP', '400')); rng = np.random.default_rng(0)
TAUS = (0.04, 0.08, 0.16)
def rerr(R, Rg): return float(np.degrees(np.arccos(np.clip((np.trace(R@Rg.T)-1)/2, -1, 1))))
def wls2(plq, plr, R, idx):                      # global inverse-variance weighted LS
    m1, d1, m2 = plq[:3, idx], plq[3:, idx], plr[:3, idx]; N = len(idx)
    Rm1, Rd1 = R@m1, R@d1; A = np.zeros((3*N, 4)); b = np.zeros(3*N)
    for i in range(N):
        A[3*i:3*i+3, :3] = -_skew(Rd1[:, i]); A[3*i:3*i+3, 3] = Rm1[:, i]; b[3*i:3*i+3] = m2[:, i]
    W = np.repeat(1.0/(np.linalg.norm(m2, axis=0)+1e-6), 3)   # -> effective 1/|m|^2
    x = np.linalg.lstsq(A*W[:, None], b*W, rcond=None)[0]
    return x[:3], x[3]
VERIFY = os.environ.get('VERIFY', 'g24')  # SHIPPED: G(2,4) filter
def score_moment(plq, plr, R, idx, t, s):
    mq, dq, mr = plq[:3, idx], plq[3:, idx], plr[:3, idx]
    pred = s*(R@mq) + np.cross(t[None, :], (R@dq).T).T
    resid = np.linalg.norm(mr - pred, axis=0)
    return sum(int((resid < tau).sum()) for tau in TAUS)   # FIXED tol (fixed corr, no s->0)
def score_g24(plq, plr, R, idx, t, s):
    # transform query line by (R,t,s), compare to reference on G(2,4) (pos+dir),
    # over the SAME inlier correspondences idx
    mq, dq, mr, dr = plq[:3, idx], plq[3:, idx], plr[:3, idx], plr[3:, idx]
    d_t = R@dq; m_t = s*(R@mq) + np.cross(t[None, :], d_t.T).T
    p0_t = np.cross(m_t.T, d_t.T); p0_r = np.cross(mr.T, dr.T)    # solver convention m x d
    Yq = _yz_np(p0_t, d_t.T); Yr = _yz_np(p0_r, dr.T)
    cosv = _s2_np(np.einsum('nak,nal->nkl', Yq, Yr))             # cos of max principal angle
    taus = tuple(float(x) for x in os.environ.get('G24_TAUS', '3,6,9').split(','))  # SHIPPED ladder
    return sum(int((cosv > np.cos(np.deg2rad(a))).sum()) for a in taus)
score = score_g24 if VERIFY == 'g24' else score_moment
eR, eT, eS, eTb, eSb = [], [], [], [], []
for f in sorted(glob.glob(pat)):
    if f not in CACHE: continue
    d = np.load(f); corr = d['corr']; R = CACHE[f]
    R_gt = d['R_gt']; s_gt = float(d['s_gt']); t_gt = d['t_gt'].reshape(3)
    s = Sim3Solver((d['q1'], d['q2']), (d['r1'], d['r2']), device=torch.device('cpu'))
    plq = s.p_q[corr[:, 0]].T.astype(float); plr = s.p_r[corr[:, 1]].T.astype(float)
    if INL == 'pcm':
        s.s_lo, s.s_hi = s._s_lo0, s._s_hi0
        I = s.pcm_filter(plq, plr, keep_frac=0.5, min_keep=20)
    else:
        I = np.abs(((R@plq[3:])*plr[3:]).sum(0)) > gate
    idx = np.where(I)[0]; eR.append(rerr(R, R_gt))
    if len(idx) < 3:
        for L in (eT, eS, eTb, eSb): L.append(999.)
        continue
    best = (-1, None, None)
    for _ in range(NSAMP):
        sel = rng.choice(idx, NLINE, replace=False)
        t2, s2 = solve_translation_scale(plq[:, sel], plr[:, sel], R)
        if not (0.05 < s2 < 20): continue
        sc = score(plq, plr, R, idx, np.asarray(t2), s2)
        if sc > best[0]: best = (sc, np.asarray(t2), s2)
    t, sc = (best[1], best[2]) if best[1] is not None else wls2(plq, plr, R, idx)
    eT.append(np.linalg.norm(t/s.alpha - t_gt)); eS.append(abs(sc - s_gt)/s_gt*100)
    tb, scb = wls2(plq, plr, R, idx)
    eTb.append(np.linalg.norm(tb/s.alpha - t_gt)); eSb.append(abs(scb - s_gt)/s_gt*100)
eR, eT, eS, eTb, eSb = map(np.array, (eR, eT, eS, eTb, eSb)); n = len(eR)
print(f"=== {label}  inliers={INL}  nsamp={NSAMP}  verify={VERIFY} ===")
print(f"  minimal-set(2)+inlier-verify: med e_R={np.median(eR):.2f}  <5={int((eR<5).sum())}/{n}"
      f"  med e_t={np.median(eT):.3f}m  med e_s={np.median(eS):.1f}%")
print(f"  global weighted-LS baseline :                        med e_t={np.median(eTb):.3f}m  med e_s={np.median(eSb):.1f}%")
