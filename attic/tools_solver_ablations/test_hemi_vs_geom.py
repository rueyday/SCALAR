"""Extensive 3-line HEMISPHERE vs GEOM(position-winding) sign canon, to justify
shipping hemisphere over the 'more principled' geom.

PART A  sign-consistency of TRUE inlier triples (GT rotation), + geom degeneracy rate,
        overall / per-scene / by non-coplanarity |det|.
PART B  end-to-end raw solver quality across the inlier-ratio spectrum, mean+/-std over
        several outlier-resampling seeds (so it isn't sampling luck).
Usage: test_hemi_vs_geom.py <glob> <label> [dataset_tag]
"""
import glob, os, re, sys, numpy as np, torch
sys.path.insert(0, 'third_party/ScalePluckerNet')
from lib.sim3_solver import Sim3Solver, _yz_np, _s2_np
pat, label = sys.argv[1], sys.argv[2]
NSAMP = 2500
def rerr(R, Rg): return float(np.degrees(np.arccos(np.clip((np.trace(R@Rg.T)-1)/2, -1, 1))))
def scene_of(f): return re.split(r'[_/]', os.path.basename(f))[0]

def maxabs_signs(D):
    j = np.abs(D).argmax(-1); return np.sign(np.take_along_axis(D, j[..., None], -1))[..., 0]
def closest_pt(p0i, di, p0j, dj):
    n = np.cross(di, dj); n2 = (n*n).sum(-1, keepdims=True)
    with np.errstate(invalid='ignore', divide='ignore'):
        t = (np.cross(p0j-p0i, dj)*n).sum(-1, keepdims=True)/n2
    return p0i + di*t
def geom_signs(M, D, ret_fb=False):                 # winding; falls back to hemi where degenerate
    p0 = np.cross(D, M); sg = np.empty((len(D), 3)); fb = np.zeros((len(D), 3), bool)
    for i in range(3):
        j, k = (i+1) % 3, (i-1) % 3
        w = closest_pt(p0[:, i], D[:, i], p0[:, j], D[:, j]) - closest_pt(p0[:, i], D[:, i], p0[:, k], D[:, k])
        proj = (D[:, i]*w).sum(-1); s = np.sign(proj)
        bad = ~np.isfinite(proj) | (np.abs(proj) < 1e-6); fb[:, i] = bad
        sg[:, i] = np.where(bad, maxabs_signs(D[:, i:i+1])[:, 0], s)
    return (sg, fb) if ret_fb else sg
def procrustes_batch(Dq, Dr):
    U, _, Vt = np.linalg.svd(np.einsum('nli,nlj->nij', Dr, Dq))
    det = np.linalg.det(U @ Vt); Dg = np.zeros((len(U), 3, 3)); Dg[:, 0, 0] = Dg[:, 1, 1] = 1; Dg[:, 2, 2] = det
    return U @ Dg @ Vt
def solve_ts_batch(Mq, Dq, Mr, Rs):
    NS, L, _ = Mq.shape; Rd = np.einsum('nij,nlj->nli', Rs, Dq); Rm = np.einsum('nij,nlj->nli', Rs, Mq)
    A = np.zeros((NS, 3*L, 4)); b = np.zeros((NS, 3*L))
    for l in range(L):
        r = 3*l; rd = Rd[:, l]
        A[:, r+0, 1] = rd[:, 2]; A[:, r+0, 2] = -rd[:, 1]; A[:, r+1, 0] = -rd[:, 2]; A[:, r+1, 2] = rd[:, 0]
        A[:, r+2, 0] = rd[:, 1]; A[:, r+2, 1] = -rd[:, 0]; A[:, r:r+3, 3] = Rm[:, l]; b[:, r:r+3] = Mr[:, l]
    AtA = np.einsum('nij,nik->njk', A, A) + 1e-9*np.eye(4)
    x = np.linalg.solve(AtA, np.einsum('nij,ni->nj', A, b)); return x[:, :3], x[:, 3]
def g24_batch(dq, mq, dr, mr, Rs, ts, ss):
    Yr = _yz_np(np.cross(mr.T, dr.T), dr.T); out = np.empty(len(Rs)); COST = np.cos(np.deg2rad([2., 4., 6.]))
    for lo in range(0, len(Rs), 150):
        Rc, tc, sc = Rs[lo:lo+150], ts[lo:lo+150], ss[lo:lo+150]
        d_t = np.einsum('hij,jn->hin', Rc, dq)
        m_t = sc[:, None, None]*np.einsum('hij,jn->hin', Rc, mq) + np.cross(tc[:, :, None], d_t, axis=1)
        Yq = _yz_np(np.transpose(np.cross(m_t, d_t, axis=1), (0, 2, 1)), np.transpose(d_t, (0, 2, 1)))
        cs = _s2_np(np.einsum('hkai,kaj->hkij', Yq, Yr))
        out[lo:lo+150] = (cs[:, :, None] > COST[None, None, :]).sum(1).sum(1)
    return out
def solve3(plq, plr, mode, rng):
    K = plq.shape[1]; T = rng.integers(0, K, (NSAMP, 3)); T = T[np.array([len(set(r)) == 3 for r in T])]
    if len(T) == 0: return np.eye(3), np.zeros(3), 1.0
    Dq = np.stack([plq[3:, T[:, l]].T for l in range(3)], 1); Dr = np.stack([plr[3:, T[:, l]].T for l in range(3)], 1)
    Mq = np.stack([plq[:3, T[:, l]].T for l in range(3)], 1); Mr = np.stack([plr[:3, T[:, l]].T for l in range(3)], 1)
    sq, sr = (geom_signs(Mq, Dq), geom_signs(Mr, Dr)) if mode == 'geom' else (maxabs_signs(Dq), maxabs_signs(Dr))
    Rs = procrustes_batch(Dq*sq[..., None], Dr*sr[..., None])
    ts, ss = solve_ts_batch(Mq*sq[..., None], Dq*sq[..., None], Mr*sr[..., None], Rs)
    ok = (ss > 0.05) & (ss < 20)
    if not ok.any(): return np.eye(3), np.zeros(3), 1.0
    Rs, ts, ss = Rs[ok], ts[ok], ss[ok]
    sc = g24_batch(plq[3:], plq[:3], plr[3:], plr[:3], Rs, ts, ss); bi = int(np.argmax(sc))
    return Rs[bi], ts[bi], float(ss[bi])

files = sorted(glob.glob(pat))
# ---------- PART A : sign-consistency on true inlier triples ----------
rngA = np.random.default_rng(0); Dq, Dr, Mq, Mr, SC = [], [], [], [], []
for f in files:
    d = np.load(f); inl = d['inlier'].astype(bool); ci = d['corr'][inl]; R_gt = d['R_gt']
    if len(ci) < 3: continue
    s = Sim3Solver((d['q1'], d['q2']), (d['r1'], d['r2']), device=torch.device('cpu'))
    plq = s.p_q[ci[:, 0]].T.astype(float); plr = s.p_r[ci[:, 1]].T.astype(float); K = plq.shape[1]
    T = rngA.integers(0, K, (min(4000, K*8), 3)); T = T[np.array([len(set(r)) == 3 for r in T])]
    Dq.append(np.stack([plq[3:, T[:, l]].T for l in range(3)], 1))
    Dr.append(np.stack([(R_gt.T @ plr[3:, T[:, l]]).T for l in range(3)], 1))
    Mq.append(np.stack([plq[:3, T[:, l]].T for l in range(3)], 1)); Mr.append(np.stack([plr[:3, T[:, l]].T for l in range(3)], 1))
    SC += [scene_of(f)]*len(T)
Dq = np.concatenate(Dq); Dr = np.concatenate(Dr); Mq = np.concatenate(Mq); Mr = np.concatenate(Mr); SC = np.array(SC)
det = np.abs(np.linalg.det(Dq))
def cons(sq, sr): return (((Dq*sq[..., None])*(Dr*sr[..., None])).sum(-1) > 0).all(1)
h_ok = cons(maxabs_signs(Dq), maxabs_signs(Dr))
gq, gfb = geom_signs(Mq, Dq, True); gr, _ = geom_signs(Mr, Dr, True); g_ok = cons(gq, gr)
print(f"\n=== {label}  PART A: sign-consistency on {len(Dq)} TRUE inlier triples ===")
print(f"  hemisphere  fully-consistent: {100*h_ok.mean():5.1f}%")
print(f"  geom        fully-consistent: {100*g_ok.mean():5.1f}%   (geom degenerate->hemi fallback on {100*gfb.mean():.1f}% of line-signs)")
bins = [(0, .05), (.05, .15), (.15, .30), (.30, .50), (.50, 1.01)]
print("  by |det|:   " + "".join(f"{f'[{a:.2f},{b:.2f})':>13}" for a, b in bins))
print("    hemi      " + "".join(f"{100*h_ok[(det>=a)&(det<b)].mean():>12.1f}" if ((det>=a)&(det<b)).any() else f"{'-':>12}" for a, b in bins))
print("    geom      " + "".join(f"{100*g_ok[(det>=a)&(det<b)].mean():>12.1f}" if ((det>=a)&(det<b)).any() else f"{'-':>12}" for a, b in bins))
print("  per-scene (hemi | geom):")
for sc in sorted(set(SC)):
    m = SC == sc; print(f"    {sc:<12} {100*h_ok[m].mean():5.1f} | {100*g_ok[m].mean():5.1f}   (n={m.sum()})")

# ---------- PART B : end-to-end raw quality across inlier ratios, mean+/-std over seeds ----------
FRACS = [0.10, 0.20, 0.30, 0.50, 0.80]; SEEDS = [1, 2, 3]
print(f"\n=== {label}  PART B: raw solver <5deg (mean+/-std over {len(SEEDS)} seeds), med e_s ===")
print(f"{'inlier%':>8} | {'hemi <5':>14} {'geom <5':>14} | {'hemi e_s':>9} {'geom e_s':>9}")
for fr in FRACS:
    h5, g5, hs, gs = [], [], [], []
    for sd in SEEDS:
        rs = np.random.default_rng(100+sd); h5s = g5s = 0; hS, gS = [], []
        for f in files:
            d = np.load(f); inl = d['inlier'].astype(bool); ii = np.where(inl)[0]; oo = np.where(~inl)[0]
            n_out = min(len(oo), int(round(len(ii)*(1-fr)/fr)))
            corr = d['corr'][np.concatenate([ii, rs.choice(oo, n_out, replace=False)])]
            R_gt, s_gt = d['R_gt'], float(d['s_gt'])
            s = Sim3Solver((d['q1'], d['q2']), (d['r1'], d['r2']), device=torch.device('cpu'))
            plq = s.p_q[corr[:, 0]].T.astype(float); plr = s.p_r[corr[:, 1]].T.astype(float)
            rng = np.random.default_rng(sd)
            for mode, c5, S in [('hemi', 'h', hS), ('geom', 'g', gS)]:
                R, t, sv = solve3(plq, plr, mode, np.random.default_rng(sd))
                e = rerr(R, R_gt) < 5
                if c5 == 'h': h5s += e
                else: g5s += e
                S.append(abs(sv-s_gt)/s_gt*100)
        h5.append(h5s); g5.append(g5s); hs.append(np.median(hS)); gs.append(np.median(gS))
    print(f"{fr*100:>7.0f}% | {np.mean(h5):>7.1f}+/-{np.std(h5):>4.1f} {np.mean(g5):>7.1f}+/-{np.std(g5):>4.1f} | "
          f"{np.mean(hs):>8.1f}% {np.mean(gs):>8.1f}%")
