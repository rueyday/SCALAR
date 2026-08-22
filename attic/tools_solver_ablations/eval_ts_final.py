"""Assembled Sim(3) (t,s) study on cached rotation. For each dataset reports:
  {OLS,WLS} translation x {direction-inliers, PCM-filtered}, moment-LS scale,
  and the PCM distance-ratio scale. Prints the assembled best (WLS on PCM set +
  distance-ratio s). Usage: eval_ts_final.py <cache.pkl> <glob> <label>
"""
import glob, os, sys, pickle, numpy as np, torch
sys.path.insert(0, 'third_party/ScalePluckerNet')
from lib.sim3_solver import Sim3Solver, _skew
CACHE = pickle.load(open(sys.argv[1], 'rb'))
pat, label = sys.argv[2], sys.argv[3]
gate = np.cos(np.deg2rad(16.0))
def build(L1, L2, R):
    m1, d1, m2 = L1[:3], L1[3:], L2[:3]; N = L1.shape[1]
    Rm1, Rd1 = R @ m1, R @ d1
    A = np.zeros((3*N, 4)); b = np.zeros(3*N)
    for i in range(N):
        A[3*i:3*i+3, :3] = -_skew(Rd1[:, i]); A[3*i:3*i+3, 3] = Rm1[:, i]; b[3*i:3*i+3] = m2[:, i]
    return A, b, np.linalg.norm(m2, axis=0)
def solve(A, b, wl, wls):
    if wls:
        W = np.repeat(1.0/(wl+1e-6), 3); x = np.linalg.lstsq(A*W[:, None], b*W, rcond=None)[0]
    else:
        x = np.linalg.lstsq(A, b, rcond=None)[0]
    return x[:3], x[3]
CFG = [('dir  +OLS', False, False), ('dir  +WLS', False, True),
       ('pcm  +OLS', True, False), ('pcm  +WLS', True, True)]
acc = {c[0]: ([], []) for c in CFG}; es_dist = []
for f in sorted(glob.glob(pat)):
    if f not in CACHE: continue
    d = np.load(f); corr = d['corr']; R = CACHE[f]
    s_gt = float(d['s_gt']); t_gt = d['t_gt'].reshape(3)
    s = Sim3Solver((d['q1'], d['q2']), (d['r1'], d['r2']), device=torch.device('cpu'))
    plq = s.p_q[corr[:, 0]].T.astype(float); plr = s.p_r[corr[:, 1]].T.astype(float)
    Idir = np.abs(((R@plq[3:])*plr[3:]).sum(0)) > gate
    s.s_lo, s.s_hi = s._s_lo0, s._s_hi0
    keep = s.pcm_filter(plq, plr, keep_frac=0.5, min_keep=20)
    es_dist.append(abs(s._pcm_s_med - s_gt)/s_gt*100)
    for name, use_pcm, wls in CFG:
        I = keep if use_pcm else Idir
        if I.sum() < 3: acc[name][0].append(999.); acc[name][1].append(999.); continue
        A, b, wl = build(plq[:, I], plr[:, I], R)
        t, sc = solve(A, b, wl, wls); t = np.asarray(t)/s.alpha
        acc[name][0].append(np.linalg.norm(t - t_gt)); acc[name][1].append(abs(sc - s_gt)/s_gt*100)
n = len(es_dist)
print(f"\n=== {label}  n={n} ===   (moment-LS scale in table; distance-ratio scale separate)")
print(f"  {'config':<12}{'med e_t':>9}{'med e_s(mom)':>14}")
for name, _, _ in CFG:
    et, es = map(np.array, acc[name])
    print(f"  {name:<12}{np.median(et):>8.3f}m{np.median(es):>13.1f}%")
print(f"  distance-ratio scale:  med e_s = {np.median(es_dist):.1f}%")
best_t = np.median(np.array(acc['pcm  +WLS'][0]))
print(f"  >> ASSEMBLED (WLS on PCM set + distance-ratio s): e_t={best_t:.3f}m  e_s={np.median(es_dist):.1f}%")
