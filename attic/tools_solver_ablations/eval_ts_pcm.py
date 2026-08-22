"""Best-scale solver: s = PCM distance-ratio median (well-conditioned, no LS),
then TRANSLATION-ONLY least-squares given (R,s) — fixing s removes the
scale<->translation gauge so t is well-determined. t solved plain vs 1/|m|^2
weighted, on PCM-filtered inliers. Reports med e_R/<5/e_t/e_s. Usage:<cache><glob><label>
"""
import glob, os, sys, pickle, numpy as np, torch
sys.path.insert(0, 'third_party/ScalePluckerNet')
from lib.sim3_solver import Sim3Solver, _skew
CACHE = pickle.load(open(sys.argv[1], 'rb'))
pat, label = sys.argv[2], sys.argv[3]
def rerr(R, Rg): return float(np.degrees(np.arccos(np.clip((np.trace(R@Rg.T)-1)/2, -1, 1))))
def solve_t(plq, plr, R, s, idx, weighted):
    mq, dq, mr = plq[:3, idx], plq[3:, idx], plr[:3, idx]; N = len(idx)
    Rmq, Rdq = R@mq, R@dq; rhs = mr - s*Rmq
    A = np.zeros((3*N, 3)); b = np.zeros(3*N)
    for i in range(N):
        A[3*i:3*i+3, :] = -_skew(Rdq[:, i]); b[3*i:3*i+3] = rhs[:, i]
    if weighted:
        W = np.repeat(1.0/(np.linalg.norm(mr, axis=0)+1e-6), 3)
        return np.linalg.lstsq(A*W[:, None], b*W, rcond=None)[0]
    return np.linalg.lstsq(A, b, rcond=None)[0]
eR, eS = [], []
eT = {'t-only OLS': [], 't-only WLS': []}
for f in sorted(glob.glob(pat)):
    if f not in CACHE: continue
    d = np.load(f); corr = d['corr']; R = CACHE[f]
    R_gt = d['R_gt']; s_gt = float(d['s_gt']); t_gt = d['t_gt'].reshape(3)
    s = Sim3Solver((d['q1'], d['q2']), (d['r1'], d['r2']), device=torch.device('cpu'))
    plq = s.p_q[corr[:, 0]].T.astype(float); plr = s.p_r[corr[:, 1]].T.astype(float)
    s.s_lo, s.s_hi = s._s_lo0, s._s_hi0
    keep = s.pcm_filter(plq, plr, keep_frac=0.5, min_keep=20)
    idx = np.where(keep)[0]
    eR.append(rerr(R, R_gt)); s_pcm = s._pcm_s_med
    eS.append(abs(s_pcm - s_gt)/s_gt*100)
    if len(idx) < 3:
        for k in eT: eT[k].append(999.)
        continue
    for k, w in [('t-only OLS', False), ('t-only WLS', True)]:
        t = solve_t(plq, plr, R, s_pcm, idx, w)/s.alpha
        eT[k].append(np.linalg.norm(t - t_gt))
eR = np.array(eR); eS = np.array(eS); n = len(eR)
print(f"=== {label}  n={n}   s = PCM distance-ratio, t = t-only LS given s ===")
print(f"  med e_R={np.median(eR):.2f}  <5={int((eR<5).sum())}/{n}   med e_s(PCM-dist)={np.median(eS):.1f}%")
for k in eT:
    print(f"  {k:<12} med e_t={np.median(np.array(eT[k])):.3f}m")
