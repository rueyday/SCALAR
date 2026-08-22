"""Compare LS methods for (t,s) on a fixed inlier set (cached rotation).
Methods: ols (baseline global LS), tls (total LS, errors-in-variables),
wls (inverse-moment weighted LS), wtls (weighted TLS). Set TS_ORACLE=1 for
true inliers, else direction-inliers. Reports median e_R/<5/e_t(m)/e_s(%).
Usage: eval_ts_ls.py <cache.pkl> <glob> <label>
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
    return A, b, np.linalg.norm(m2, axis=0)          # per-line ref moment magnitude
def ols(A, b, w=None):
    x = np.linalg.lstsq(A, b, rcond=None)[0]; return x[:3], x[3]
def wls(A, b, wl):
    W = np.repeat(1.0/(wl+1e-6), 3)                  # inverse ref-moment magnitude
    x = np.linalg.lstsq(A*W[:, None], b*W, rcond=None)[0]; return x[:3], x[3]
def tls(A, b, wl=None):
    M = np.hstack([A, b[:, None]])
    if wl is not None:
        W = np.repeat(1.0/(wl+1e-6), 3); M = M*W[:, None]
    _, _, Vt = np.linalg.svd(M, full_matrices=False); v = Vt[-1]
    if abs(v[4]) < 1e-12: return np.zeros(3), 0.0
    x = -v[:4]/v[4]; return x[:3], x[3]
METH = {'ols': lambda A,b,wl: ols(A,b), 'tls': lambda A,b,wl: tls(A,b),
        'wls': lambda A,b,wl: wls(A,b,wl), 'wtls': lambda A,b,wl: tls(A,b,wl)}
def rerr(R, Rg): return float(np.degrees(np.arccos(np.clip((np.trace(R@Rg.T)-1)/2,-1,1))))
res = {k: ([], []) for k in METH}
for f in sorted(glob.glob(pat)):
    if f not in CACHE: continue
    d = np.load(f); corr = d['corr']; R = CACHE[f]
    s_gt = float(d['s_gt']); t_gt = d['t_gt'].reshape(3)
    s = Sim3Solver((d['q1'], d['q2']), (d['r1'], d['r2']), device=torch.device('cpu'))
    plq = s.p_q[corr[:, 0]].T.astype(float); plr = s.p_r[corr[:, 1]].T.astype(float)
    if os.environ.get('TS_ORACLE') and 'inlier' in d: I = d['inlier'].astype(bool)
    else: I = np.abs(((R@plq[3:])*plr[3:]).sum(0)) > gate
    if I.sum() < 3: continue
    A, b, wl = build(plq[:, I], plr[:, I], R)
    for k, fn in METH.items():
        t, sc = fn(A, b, wl); t = np.asarray(t)/s.alpha
        res[k][0].append(np.linalg.norm(t - t_gt)); res[k][1].append(abs(sc - s_gt)/s_gt*100)
print(f"=== {label}  inliers={'oracle' if os.environ.get('TS_ORACLE') else 'dir-16deg'} ===")
for k in METH:
    et, es = map(np.array, res[k]); n = len(et)
    print(f"  {k:<5} n={n}  med e_t={np.median(et):7.3f}m  med e_s={np.median(es):6.1f}%")
