"""ALL (t,s) LS-family methods on cached rotation, per inlier set.
ols, wls1(1/|m|), wls2(1/|m|^2), huber(IRLS), l1(IRLS-LAD),
wirls(1/|m|+Huber), tls, wtls. INLIER=dir|pcm. Reports med e_t / med e_s.
Usage: <cache> <glob> <label>
"""
import glob, os, sys, pickle, numpy as np, torch
sys.path.insert(0, 'third_party/ScalePluckerNet')
from lib.sim3_solver import Sim3Solver, _skew
CACHE = pickle.load(open(sys.argv[1], 'rb'))
pat, label = sys.argv[2], sys.argv[3]
gate = np.cos(np.deg2rad(16.0)); INL = os.environ.get('INLIER', 'pcm')
def build(L1, L2, R):
    m1, d1, m2 = L1[:3], L1[3:], L2[:3]; N = L1.shape[1]
    Rm1, Rd1 = R @ m1, R @ d1
    A = np.zeros((3*N, 4)); b = np.zeros(3*N)
    for i in range(N):
        A[3*i:3*i+3, :3] = -_skew(Rd1[:, i]); A[3*i:3*i+3, 3] = Rm1[:, i]; b[3*i:3*i+3] = m2[:, i]
    return A, b, np.linalg.norm(m2, axis=0)
def wsolve(A, b, w):
    W = np.repeat(np.sqrt(np.maximum(w, 0)), 3)
    return np.linalg.lstsq(A*W[:, None], b*W, rcond=None)[0]
def irls(A, b, wl, base_pow, kind, n_iter=8):
    N = len(wl); base = 1.0/(wl+1e-6)**base_pow
    w = base.copy(); x = wsolve(A, b, w)
    for _ in range(n_iter):
        rn = np.linalg.norm((A@x - b).reshape(N, 3), axis=1)
        if kind == 'huber':
            c = 1.345*(np.median(rn)+1e-9); wr = np.where(rn <= c, 1.0, c/(rn+1e-12))
        else:  # l1
            wr = 1.0/(rn + 1e-6)
        w = base*wr; x = wsolve(A, b, w)
    return x
def tls(A, b, wl, wtls):
    M = np.hstack([A, b[:, None]])
    if wtls:
        W = np.repeat(1.0/(wl+1e-6), 3); M = M*W[:, None]
    _, _, Vt = np.linalg.svd(M, full_matrices=False); v = Vt[-1]
    return (-v[:4]/v[4]) if abs(v[4]) > 1e-12 else np.zeros(4)
def run(A, b, wl, name):
    if name == 'ols':   return wsolve(A, b, np.ones(len(wl)))
    if name == 'wls1':  return wsolve(A, b, 1.0/(wl+1e-6))
    if name == 'wls2':  return wsolve(A, b, 1.0/(wl+1e-6)**2)
    if name == 'huber': return irls(A, b, wl, 0, 'huber')
    if name == 'l1':    return irls(A, b, wl, 0, 'l1')
    if name == 'wirls': return irls(A, b, wl, 1, 'huber')
    if name == 'tls':   return tls(A, b, wl, False)
    if name == 'wtls':  return tls(A, b, wl, True)
METH = ['ols', 'wls1', 'wls2', 'huber', 'l1', 'wirls', 'tls', 'wtls']
acc = {k: ([], []) for k in METH}
for f in sorted(glob.glob(pat)):
    if f not in CACHE: continue
    d = np.load(f); corr = d['corr']; R = CACHE[f]
    s_gt = float(d['s_gt']); t_gt = d['t_gt'].reshape(3)
    s = Sim3Solver((d['q1'], d['q2']), (d['r1'], d['r2']), device=torch.device('cpu'))
    plq = s.p_q[corr[:, 0]].T.astype(float); plr = s.p_r[corr[:, 1]].T.astype(float)
    if INL == 'pcm':
        s.s_lo, s.s_hi = s._s_lo0, s._s_hi0
        I = s.pcm_filter(plq, plr, keep_frac=0.5, min_keep=20)
    else:
        I = np.abs(((R@plq[3:])*plr[3:]).sum(0)) > gate
    if I.sum() < 3: continue
    A, b, wl = build(plq[:, I], plr[:, I], R)
    for k in METH:
        x = run(A, b, wl, k); t = np.asarray(x[:3])/s.alpha
        acc[k][0].append(np.linalg.norm(t - t_gt)); acc[k][1].append(abs(x[3] - s_gt)/s_gt*100)
print(f"=== {label}  inliers={INL} ===")
for k in METH:
    et, es = map(np.array, acc[k]); n = len(et)
    print(f"  {k:<6} med e_t={np.median(et):8.3f}m  med e_s={np.median(es):7.1f}%")
