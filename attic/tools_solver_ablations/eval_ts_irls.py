"""Fixed-WLS vs ITERATIVE (IRLS) for (t,s) translation, on cached rotation.
  ols   : plain global LS
  wls   : fixed inverse-moment weight (1/|m|), one shot
  irls  : iterative Huber reweight (residual-based), no arm weight
  wirls : arm weight (1/|m|) base * iterative Huber reweight  (combined)
INLIER=dir|pcm. Reports med e_t / med e_s. Usage: <cache> <glob> <label>
"""
import glob, os, sys, pickle, numpy as np, torch
sys.path.insert(0, 'third_party/ScalePluckerNet')
from lib.sim3_solver import Sim3Solver, _skew
CACHE = pickle.load(open(sys.argv[1], 'rb'))
pat, label = sys.argv[2], sys.argv[3]
gate = np.cos(np.deg2rad(16.0)); INL = os.environ.get('INLIER', 'dir')
def build(L1, L2, R):
    m1, d1, m2 = L1[:3], L1[3:], L2[:3]; N = L1.shape[1]
    Rm1, Rd1 = R @ m1, R @ d1
    A = np.zeros((3*N, 4)); b = np.zeros(3*N)
    for i in range(N):
        A[3*i:3*i+3, :3] = -_skew(Rd1[:, i]); A[3*i:3*i+3, 3] = Rm1[:, i]; b[3*i:3*i+3] = m2[:, i]
    return A, b, np.linalg.norm(m2, axis=0)
def wirls(A, b, wl, base, n_iter):
    N = len(wl); w = (1.0/(wl+1e-6)) if base else np.ones(N)
    x = None
    for it in range(n_iter + 1):
        W = np.repeat(np.sqrt(w), 3)
        x = np.linalg.lstsq(A*W[:, None], b*W, rcond=None)[0]
        if it == n_iter: break
        rn = np.linalg.norm((A@x - b).reshape(N, 3), axis=1)
        c = 1.345*(np.median(rn)+1e-9)
        wr = np.where(rn <= c, 1.0, c/(rn+1e-12))
        w = ((1.0/(wl+1e-6)) if base else np.ones(N)) * wr
    return x[:3], x[3]
METH = {'ols': (False, 0), 'wls': (True, 0), 'irls': (False, 8), 'wirls': (True, 8)}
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
    for k, (base, ni) in METH.items():
        t, sc = wirls(A, b, wl, base, ni); t = np.asarray(t)/s.alpha
        acc[k][0].append(np.linalg.norm(t - t_gt)); acc[k][1].append(abs(sc - s_gt)/s_gt*100)
print(f"=== {label}  inliers={INL} ===")
for k in METH:
    et, es = map(np.array, acc[k]); n = len(et)
    print(f"  {k:<6} med e_t={np.median(et):7.3f}m  med e_s={np.median(es):6.1f}%")
