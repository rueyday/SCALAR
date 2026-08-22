"""Sweep shipped-solver filtering/refine knobs on cached 7-Scenes v19 prob.
Rotation (grass) computed ONCE per pair (TOPK fixed 200); only G13 gate, G24
ladder, refine RB, NSAMP, NLINE vary per config. NO prior, NO PCM.
Usage: tune_7scenes.py <cache.pkl>"""
import sys, pickle, numpy as np, torch
sys.path.insert(0, 'third_party/ScalePluckerNet')
from lib.sim3_solver import Sim3Solver, solve_translation_scale, _yz_np, _s2_np
TOPK = 200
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
def refine(plq, plr, idx, R, t, s, RB, n_iter=60, rot_first=False):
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
# precompute rotation + geometry once per pair
PRE = {}
for seq, d in cache.items():
    solver = Sim3Solver((d['q1'], d['q2']), (d['r1'], d['r2']), device=torch.device('cpu'))
    prob = d['prob']; nq = prob.shape[1]; k = min(TOPK, prob.size)
    flat = np.argpartition(prob.ravel(), -k)[-k:]; ir = flat//nq; iq = flat % nq
    plq = solver.p_q[iq].T.astype(float); plr = solver.p_r[ir].T.astype(float)
    w = prob.ravel()[flat].clip(min=0)
    R = solver.grass_ransac_rotation(plq, plr, w=w, thresh_deg=16., n_modes=12)[0][0]
    PRE[seq] = (plq, plr, R, solver.alpha, d['s_gt'], np.asarray(d['R_gt']), d['t_gt'])
print(f"precomputed {len(PRE)} rotations")

def run(G13d, TAUS, RB_d, NSAMP, NLINE, NITER=60):
    G13 = np.cos(np.deg2rad(G13d)); RB = np.deg2rad(RB_d); rng = np.random.default_rng(0)
    p5 = p10 = 0; SE = []; RE = []; fails = []
    for seq, (plq, plr, R, alpha, s_gt, R_gt, t_gt) in PRE.items():
        idx = np.where(np.abs(((R@plq[3:])*plr[3:]).sum(0)) > G13)[0]
        best = (-1, None, None)
        if len(idx) >= NLINE:
            for _ in range(NSAMP):
                sel = rng.choice(idx, NLINE, replace=False)
                t2, s2 = solve_translation_scale(plq[:, sel], plr[:, sel], R)
                if not (0.05 < s2 < 20): continue
                cv = g24cos(plq, plr, idx, R, np.asarray(t2), s2)
                sc = sum(int((cv > np.cos(np.deg2rad(a2))).sum()) for a2 in TAUS)
                if sc > best[0]: best = (sc, np.asarray(t2), s2)
        t0, s0 = (best[1], best[2]) if best[1] is not None else (np.zeros(3), 1.0)
        Rr, t, s = refine(plq, plr, idx, R.copy(), t0.copy(), s0, RB, n_iter=NITER)
        t = np.asarray(t)/alpha
        se = abs(s-s_gt)/s_gt*100; re = rerr(Rr, R_gt)
        SE.append(se); RE.append(re)
        ok5 = se < 10 and re < 5; p5 += ok5; p10 += (se < 10 and re < 10)
        if not ok5: fails.append(f"{seq.split('/')[0][:4]}{seq[-2:]}:{se:.0f}/{re:.0f}")
    return p5, p10, np.median(SE), np.median(RE), fails

CONFIGS = [
    ("rb3+gate12",    12, (2,4,6),    3, 400, 2, 60),
    ("rb3+gate10",    10, (2,4,6),    3, 400, 2, 60),
    ("rb3+gate11",    11, (2,4,6),    3, 400, 2, 60),
    ("rb3+gate13",    13, (2,4,6),    3, 400, 2, 60),
    ("rb2.5+gate12",  12, (2,4,6),  2.5, 400, 2, 60),
    ("rb3.5+gate12",  12, (2,4,6),  3.5, 400, 2, 60),
    ("rb3+g12+ns800", 12, (2,4,6),    3, 800, 2, 60),
    ("rb3+g12+369",   12, (3,6,9),    3, 400, 2, 60),
    ("rb3+g12+134",   12, (1.5,3,4.5),3, 400, 2, 60),
    ("rb3+g10+ns800", 10, (2,4,6),    3, 800, 2, 60),
]
print(f"{'config':14s} {'@5':>5} {'@10':>5} {'med_es':>7} {'med_eR':>7}  fails(es/eR)")
for name, g13, taus, rb, ns, nl, ni in CONFIGS:
    p5, p10, mes, mer, fails = run(g13, taus, rb, ns, nl, ni)
    print(f"{name:14s} {p5:2d}/37 {p10:2d}/37 {mes:6.1f}% {mer:6.2f}   {' '.join(fails)}", flush=True)
