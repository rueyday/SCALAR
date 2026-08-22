"""
Globally-optimal Grassmannian rotation via Branch-and-Bound over SO(3).

Minimises  f(R) = Σ_i d_geo(R·L_qi, L_ri)^2   over R in SO(3), where d_geo is the
G(2,4) geodesic on Shin et al.'s Y_z embedding (foot points centred per cloud).

BnB (Hartley-Kahl style): search the pi-ball in the so(3) Lie algebra as a cube
octree. For a cube of half-width h centred at w_c:
  - upper bound  = f(exp(w_c))                                   (feasible point)
  - lower bound  = Σ_i max(0, θ_i(exp(w_c)) - √2·σ)^2 ,  σ = √3·h
    where θ_i is the per-line geodesic and √2·σ bounds |θ_i(R) - θ_i(R_c)|:
    under a rotation of angle ≤ σ each of the 2 principal angles of line i moves
    by ≤ σ, so its geodesic (their L2 norm) moves by ≤ √2·σ. The cube's angular
    radius is √3·h (corner distance in the algebra ≥ SO(3) geodesic).
Prune cubes whose lower bound ≥ best upper bound. No initialisation needed;
returns a certified global optimum (to the octree resolution `tol`).
"""
import numpy as np, heapq

def _yz(p0, d):                                   # (N,3),(N,3) -> (N,4,2)
    N = len(p0)
    c0 = np.concatenate([p0, np.ones((N, 1))], 1); c0 /= np.linalg.norm(c0, axis=1, keepdims=True) + 1e-12
    c1 = np.concatenate([d, np.zeros((N, 1))], 1)
    c1 = c1 - c0 * (c1 * c0).sum(1, keepdims=True); c1 /= np.linalg.norm(c1, axis=1, keepdims=True) + 1e-12
    return np.stack([c0, c1], 2)

def _expm(w):                                     # Rodrigues
    a = np.linalg.norm(w)
    if a < 1e-12: return np.eye(3)
    k = w / a; K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * (K @ K)

def bnb_grass(dq, p0q, dr, p0r, max_nodes=40000, tol=0.02, subsample=120, seed=0):
    if len(dq) > subsample:
        rng = np.random.default_rng(seed); idx = rng.choice(len(dq), subsample, replace=False)
        dq, p0q, dr, p0r = dq[idx], p0q[idx], dr[idx], p0r[idx]
    p0q = p0q - p0q.mean(0); p0r = p0r - p0r.mean(0)          # centre (translation removed)
    Qr = _yz(p0r, dr)
    def thetas(R):                                            # per-line geodesic (N,)
        Qq = _yz((R @ p0q.T).T, (R @ dq.T).T)
        s = np.linalg.svd(np.matmul(Qq.transpose(0, 2, 1), Qr), compute_uv=False).clip(0, 1)
        return np.sqrt((np.arccos(s) ** 2).sum(1))
    def f(R): return float((thetas(R) ** 2).sum())
    best = np.inf; bestR = np.eye(3)
    pq = []; cnt = 0
    def push(wc, h):
        nonlocal cnt
        R = _expm(wc); th = thetas(R); fc = float((th ** 2).sum())
        nonlocal best, bestR
        if fc < best: best, bestR = fc, R
        sigma = np.sqrt(2) * np.sqrt(3) * h                   # √2 · (√3 h)
        lb = float((np.maximum(0.0, th - sigma) ** 2).sum())
        heapq.heappush(pq, (lb, cnt, wc, h)); cnt += 1
    push(np.zeros(3), np.pi)
    nodes = 0
    while pq and nodes < max_nodes:
        lb, _, wc, h = heapq.heappop(pq); nodes += 1
        if lb >= best - 1e-9: break                           # global optimum certified
        if h < tol: continue
        hh = h / 2
        for dx in (-hh, hh):
            for dy in (-hh, hh):
                for dz in (-hh, hh):
                    wcn = wc + np.array([dx, dy, dz])
                    if np.linalg.norm(wcn) > np.pi + hh: continue
                    push(wcn, hh)
    return best, bestR, nodes, (lb if pq else best)

def bnb_grass_robust(dq, p0q, dr, p0r, s_scale=1.0, tau_deg=12.0,
                     max_nodes=40000, tol=0.02, subsample=160, seed=0):
    """ROBUST G(2,4) BnB for MATCHER correspondences (with outliers).

    Same coupled principal-angle geodesic as bnb_grass, but a TRUNCATED cost
    f(R) = Σ_i min( d_geo(R·L_qi, L_ri)², τ² ) so outlier pairs saturate at τ²
    instead of dragging the L2 optimum. The position term (foot points, via the
    [p0;1] homogeneous Y_z column) is what rejects flip aliases a direction-only
    consensus would admit — but it is scale-sensitive, so the query feet are
    pre-scaled by `s_scale` (the solver's extent-ratio s0 estimate) to put both
    clouds at comparable radius before centring.

    BnB bound (truncated): per line, θ moves ≤ √2·σ over a cube of angular
    radius σ=√3·h, so a valid lower bound on min(θ²,τ²) in the cube is
    min( max(0, θ_c - √2σ)² , τ² ). Prune cubes whose Σ of these ≥ best.
    """
    if len(dq) > subsample:
        rng = np.random.default_rng(seed); idx = rng.choice(len(dq), subsample, replace=False)
        dq, p0q, dr, p0r = dq[idx], p0q[idx], dr[idx], p0r[idx]
    p0q = p0q * s_scale
    p0q = p0q - p0q.mean(0); p0r = p0r - p0r.mean(0)         # centre (translation removed)
    Qr = _yz(p0r, dr)
    tau = np.radians(tau_deg)
    def thetas(R):
        Qq = _yz((R @ p0q.T).T, (R @ dq.T).T)
        s = np.linalg.svd(np.matmul(Qq.transpose(0, 2, 1), Qr), compute_uv=False).clip(0, 1)
        return np.sqrt((np.arccos(s) ** 2).sum(1))
    best = np.inf; bestR = np.eye(3); pq = []; cnt = 0
    def push(wc, h):
        nonlocal cnt, best, bestR
        R = _expm(wc); th = thetas(R)
        fc = float(np.minimum(th ** 2, tau ** 2).sum())
        if fc < best: best, bestR = fc, R
        sigma = np.sqrt(2) * np.sqrt(3) * h
        lb = float(np.minimum(np.maximum(0.0, th - sigma) ** 2, tau ** 2).sum())
        heapq.heappush(pq, (lb, cnt, wc, h)); cnt += 1
    push(np.zeros(3), np.pi); nodes = 0
    while pq and nodes < max_nodes:
        lb, _, wc, h = heapq.heappop(pq); nodes += 1
        if lb >= best - 1e-9: break
        if h < tol: continue
        hh = h / 2
        for dx in (-hh, hh):
            for dy in (-hh, hh):
                for dz in (-hh, hh):
                    wcn = wc + np.array([dx, dy, dz])
                    if np.linalg.norm(wcn) > np.pi + hh: continue
                    push(wcn, hh)
    return bestR, best, nodes


if __name__ == '__main__':
    import sys; sys.path.insert(0, 'tools')
    from grass_rotation_probe import dirs_feet, solve_l2_canon, rot_err_deg
    for name in ['fire_seq02', 'chess_seq05', 'office_seq04', 'stairs_seq04']:
        z = np.load(f'test_data/7scenes/gt_corr/{name}.npz'); Rgt = z['R_gt'].astype(float); c = z['corr']
        dq, p0q = dirs_feet(z['q1'], z['q2']); dr, p0r = dirs_feet(z['r1'], z['r2'])
        iq, ir = c[:, 0], c[:, 1]
        dqm, p0qm, drm, p0rm = dq[iq].astype(float), p0q[iq].astype(float), dr[ir].astype(float), p0r[ir].astype(float)
        Rl2 = solve_l2_canon(dqm, drm)
        best, R, nodes, lbfinal = bnb_grass(dqm, p0qm, drm, p0rm)
        print(f"{name:16s} L2-canon e_R={rot_err_deg(Rl2,Rgt):6.2f} | BnB(cold) e_R={rot_err_deg(R,Rgt):6.2f}  "
              f"f*={best:.3f}  nodes={nodes}  certified_gap={best-lbfinal:.3f}")
