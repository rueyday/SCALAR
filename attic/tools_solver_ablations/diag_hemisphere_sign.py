"""Does a TRIPLE-derived hemisphere canon ('point outward') give flip-free signs for
non-coplanar triples? Measure per-triple sign CONSISTENCY between query & reference
(true inlier correspondences, GT rotation known) as a function of non-coplanarity
|det[d1,d2,d3]|. If the claim holds, consistency -> 100% as |det| grows.

Canons compared (each assigns signs to a triple's 3 directions, q and r independently):
  maxabs  : per-line max-|component| hemisphere (the matcher's canon; external ref)
  outward : triple hemisphere -- pick signs maximizing min_i (eps_i d_i . n_hat), n=sum(eps_i d_i)
  geom    : position winding (needs moments; orient toward where lines meet)
Usage: diag_hemisphere_sign.py <glob> <label>
"""
import glob, sys, itertools, numpy as np, torch
sys.path.insert(0, 'third_party/ScalePluckerNet')
from lib.sim3_solver import Sim3Solver
pat, label = sys.argv[1], sys.argv[2]
rng = np.random.default_rng(0); NTRIP = 4000
PATS = np.array([[1, 1, 1], [1, 1, -1], [1, -1, 1], [1, -1, -1]], float)   # d0 fixed +

def maxabs_signs(D):                                # (NS,L,3) -> (NS,L)
    j = np.abs(D).argmax(-1)
    return np.sign(np.take_along_axis(D, j[..., None], -1))[..., 0]

def outward_signs(D):                               # (NS,3,3) -> (NS,3): most-outward hemisphere
    # (1) pick RELATIVE signs (d0 fixed) maximising the hemisphere margin, then
    # (2) resolve the leftover GLOBAL flip sign-invariantly via max-|comp| of the pole n.
    best_marg = np.full(len(D), -np.inf); best = np.ones((len(D), 3))
    for E in PATS:
        De = D*E[None, :, None]; n = De.sum(1); nh = n/(np.linalg.norm(n, axis=-1, keepdims=True)+1e-12)
        marg = (De*nh[:, None, :]).sum(-1).min(1)   # min_i eps_i d_i . n_hat
        m = marg > best_marg; best_marg[m] = marg[m]; best[m] = E[None, :]
    n = (D*best[..., None]).sum(1)                   # outward pole with the chosen relative signs
    g = maxabs_signs(n[:, None, :])[:, 0]            # global flip: make pole's max-|comp| positive
    return best*g[:, None]

def closest_pt(p0i, di, p0j, dj):
    n = np.cross(di, dj); n2 = (n*n).sum(-1, keepdims=True)
    with np.errstate(invalid='ignore', divide='ignore'):
        t = (np.cross(p0j-p0i, dj)*n).sum(-1, keepdims=True)/n2
    return p0i + di*t

def geom_signs(M, D):                               # winding (position-based)
    p0 = np.cross(D, M); sg = np.empty((len(D), 3))
    for i in range(3):
        j, k = (i+1) % 3, (i-1) % 3
        w = closest_pt(p0[:, i], D[:, i], p0[:, j], D[:, j]) - closest_pt(p0[:, i], D[:, i], p0[:, k], D[:, k])
        proj = (D[:, i]*w).sum(-1); s = np.sign(proj)
        bad = ~np.isfinite(proj) | (np.abs(proj) < 1e-6)
        sg[:, i] = np.where(bad, maxabs_signs(D[:, i:i+1])[:, 0], s)
    return sg

# gather inlier triples across the dataset
Dq, Dr, Mq, Mr = [], [], [], []
for f in sorted(glob.glob(pat)):
    d = np.load(f); corr = d['corr']; inl = d['inlier'].astype(bool); R_gt = d['R_gt']
    ci = corr[inl]
    if len(ci) < 3: continue
    s = Sim3Solver((d['q1'], d['q2']), (d['r1'], d['r2']), device=torch.device('cpu'))
    plq = s.p_q[ci[:, 0]].T.astype(float); plr = s.p_r[ci[:, 1]].T.astype(float)
    K = plq.shape[1]; nt = min(NTRIP, K*8)
    T = rng.integers(0, K, (nt, 3)); T = T[np.array([len(set(r)) == 3 for r in T])]
    dq = np.stack([plq[3:, T[:, l]].T for l in range(3)], 1)
    dr = np.stack([(R_gt.T @ plr[3:, T[:, l]]).T for l in range(3)], 1)  # ref dirs into query frame (d_ref=R d_q)
    Dq.append(dq); Dr.append(dr)
    Mq.append(np.stack([plq[:3, T[:, l]].T for l in range(3)], 1))
    Mr.append(np.stack([plr[:3, T[:, l]].T for l in range(3)], 1))
Dq = np.concatenate(Dq); Dr = np.concatenate(Dr); Mq = np.concatenate(Mq); Mr = np.concatenate(Mr)
det = np.abs(np.linalg.det(Dq))                     # non-coplanarity margin (unit dirs)

def consistency(sq, sr):                            # after canon, do all 3 dirs agree (q vs Rgt-mapped r)?
    dot = ((Dq*sq[..., None]) * (Dr*sr[..., None])).sum(-1)   # (NS,3) cos per line
    return (dot > 0).all(1)                          # fully sign-consistent triple

canons = {'maxabs': (maxabs_signs(Dq), maxabs_signs(Dr)),
          'outward': (outward_signs(Dq), outward_signs(Dr)),
          'geom (posn)': (geom_signs(Mq, Dq), geom_signs(Mr, Dr))}
bins = [(0.0, 0.05), (0.05, 0.15), (0.15, 0.30), (0.30, 0.50), (0.50, 1.01)]
print(f"\n=== {label}  {len(Dq)} inlier triples  |  sign-consistency (%) by non-coplanarity |det| ===")
hdr = "canon        " + "".join(f"{f'[{a:.2f},{b:.2f})':>14}" for a, b in bins) + f"{'ALL':>9}"
print(hdr)
cnt = [((det >= a) & (det < b)).sum() for a, b in bins]
print("n triples    " + "".join(f"{c:>14d}" for c in cnt) + f"{len(det):>9d}")
for name, (sq, sr) in canons.items():
    ok = consistency(sq, sr)
    row = []
    for a, b in bins:
        m = (det >= a) & (det < b)
        row.append(f"{100*ok[m].mean():>13.1f}" if m.sum() else f"{'-':>13}")
    print(f"{name:<13}" + " ".join(row) + f"{100*ok.mean():>9.1f}")
