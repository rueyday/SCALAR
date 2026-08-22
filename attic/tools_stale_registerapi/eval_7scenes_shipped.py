"""SHIPPED solver on real 7-Scenes v19 matcher prob (cached): grass rotation ->
G(1,3) gate -> 2-line minimal LS -> G(2,4) filter -> G(2,4) joint refine.
NO PCM, NO prior. Aggregates @5 (e_s<10% & e_R<5), @10, medians.
Usage: eval_7scenes_shipped.py <cache.pkl>"""
import os, sys, pickle, numpy as np, torch
sys.path.insert(0, 'third_party/ScalePluckerNet')
from lib.sim3_solver import Sim3Solver, solve_translation_scale, _yz_np, _s2_np
G13 = np.cos(np.deg2rad(float(os.environ.get('G13_GATE', '12'))))
G24L = tuple(float(x) for x in os.environ.get('G24_TAUS', '2,4,6').split(','))
RB = np.deg2rad(float(os.environ.get('REFINE_RB', '3')))
NSAMP = int(os.environ.get('NSAMP', '800')); TOPK = int(os.environ.get('TOPK', '200'))
rng = np.random.default_rng(0)
def rerr(R, Rg): return float(np.degrees(np.arccos(np.clip((np.trace(R@Rg.T)-1)/2, -1, 1))))
def g24cos(plq, plr, idx, R, t, s):
    mq, dq, mr, dr = plq[:3, idx], plq[3:, idx], plr[:3, idx], plr[3:, idx]
    d_t = R@dq; m_t = s*(R@mq)+np.cross(t[None, :], d_t.T).T
    Yq = _yz_np(np.cross(m_t.T, d_t.T), d_t.T); Yr = _yz_np(np.cross(mr.T, dr.T), dr.T)
    return _s2_np(np.einsum('nak,nal->nkl', Yq, Yr))
def _expm(w):
    th = np.linalg.norm(w)
    if th < 1e-12: return np.eye(3)
    k = w/th; K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3)+np.sin(th)*K+(1-np.cos(th))*K@K
def refine(plq, plr, idx, R, t, s, n_iter=60):
    mq, dq, mr, dr = plq[:3, idx], plq[3:, idx], plr[:3, idx], plr[3:, idx]
    Yr = _yz_np(np.cross(mr.T, dr.T), dr.T)
    def g(R, t, s):
        d_t = R@dq; m_t = s*(R@mq)+np.cross(t[None, :], d_t.T).T
        Yq = _yz_np(np.cross(m_t.T, d_t.T), d_t.T); M = np.einsum('nak,nal->nkl', Yq, Yr)
        th = np.arccos(np.clip(_s2_np(M), -1, 1)); w = 1/(1+(th/RB)**2); return ((M**2).sum((1, 2))*w).sum()
    eps = 1e-4; step = .05; cur = g(R, t, s)
    for _ in range(n_iter):
        gr = np.zeros(7)
        for k in range(3):
            w = np.zeros(3); w[k] = eps; gr[k] = (g(_expm(w)@R, t, s)-g(_expm(-w)@R, t, s))/(2*eps)
        for k in range(3):
            e = np.zeros(3); e[k] = eps; gr[3+k] = (g(R, t+e, s)-g(R, t-e, s))/(2*eps)
        gr[6] = (g(R, t, s*np.exp(eps))-g(R, t, s*np.exp(-eps)))/(2*eps)
        if np.linalg.norm(gr) < 1e-9: break
        for _bt in range(20):
            Rn = _expm(step*gr[:3])@R; tn = t+step*gr[3:6]; sn = s*np.exp(step*gr[6]); v = g(Rn, tn, sn)
            if v > cur: R, t, s, cur = Rn, tn, sn, v; step *= 1.3; break
            step *= .5
        else: break
    return R, t, s
cache = pickle.load(open(sys.argv[1], 'rb'))
print(f"G13_GATE={np.degrees(np.arccos(G13)):.0f}deg  G24_TAUS={G24L}  REFINE_RB={np.degrees(RB):.0f}  NSAMP={NSAMP} TOPK={TOPK}")
SE, RE, TE, p5, p10 = [], [], [], 0, 0
for seq, d in cache.items():
    solver = Sim3Solver((d['q1'], d['q2']), (d['r1'], d['r2']), device=torch.device('cpu'))
    prob = d['prob']; nq = prob.shape[1]; k = min(TOPK, prob.size)
    flat = np.argpartition(prob.ravel(), -k)[-k:]; ir = flat//nq; iq = flat % nq
    plq = solver.p_q[iq].T.astype(float); plr = solver.p_r[ir].T.astype(float)
    w = prob.ravel()[flat].clip(min=0)
    out = solver.grass_ransac_rotation(plq, plr, w=w, thresh_deg=16., n_modes=12)
    R = out[0][0]
    idx = np.where(np.abs(((R@plq[3:])*plr[3:]).sum(0)) > G13)[0]
    best = (-1, None, None)
    if len(idx) >= 2:
        for _ in range(NSAMP):
            a, b = rng.choice(idx, 2, replace=False)
            t2, s2 = solve_translation_scale(plq[:, [a, b]], plr[:, [a, b]], R)
            if not (0.05 < s2 < 20): continue
            cv = g24cos(plq, plr, idx, R, np.asarray(t2), s2)
            sc = sum(int((cv > np.cos(np.deg2rad(a2))).sum()) for a2 in G24L)
            if sc > best[0]: best = (sc, np.asarray(t2), s2)
    t0, s0 = (best[1], best[2]) if best[1] is not None else (np.zeros(3), 1.0)
    R, t, s = refine(plq, plr, idx, R.copy(), t0.copy(), s0)
    t = np.asarray(t)/solver.alpha
    se = abs(s-d['s_gt'])/d['s_gt']*100; re = rerr(R, d['R_gt']); te = float(np.linalg.norm(t-d['t_gt']))
    SE.append(se); RE.append(re); TE.append(te)
    ok5 = se < 10 and re < 5; ok10 = se < 10 and re < 10; p5 += ok5; p10 += ok10
    print(f"  {seq:18s}: s_err={se:6.1f}%  rot={re:6.2f}  t={te:6.2f}m  (|dir-inl|={len(idx):3d})  [{'PASS' if ok5 else 'fail'}]")
n = len(SE)
print(f"\n  N={n}  @5(e_s<10 & e_R<5)={p5}/{n}  @10(e_R<10)={p10}/{n}")
print(f"  median e_s={np.median(SE):.1f}%  e_R={np.median(RE):.2f}deg  e_t={np.median(TE):.3f}m")
SE, RE, TE = map(np.asarray, (SE, RE, TE))
r5 = int((RE < 5).sum()); r10 = int((RE < 10).sum())
print(f"  rot med={np.median(RE):.2f} mean={RE.mean():.2f} deg  <5deg={r5}/{n}  <10deg={r10}/{n}")
print(f"  s_err med={np.median(SE):.1f}% mean={SE.mean():.1f}%  "
      f"t_err med={np.median(TE):.3f}m mean={TE.mean():.3f}m")
