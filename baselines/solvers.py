"""Sim(3) estimator baselines for SCALAR (line-map registration).

All operate on the SAME ScalePluckerNet correspondences as our estimator so the
comparison isolates the solver. Plücker convention is [m; d] (moment first,
direction last), matching lib.sim3_solver:  d' = R d,  m' = s R m + t x d'.

Baselines:
  B2  bartoli_sim3_ransac   - 2-line minimal linear solution of Bartoli, Hartley
                              & Kahl (CVPR 2003) in a Sim(3) RANSAC (rotation
                              from directions by SVD, then the linear (t,s)
                              moment solve), inlier-maximizing. The classical
                              line-motion estimator lifted to Sim(3).
  B3  line_icp_sim3         - iterative closest-LINE refinement with per-iter
                              scale (the line analogue of point-ICP a metric
                              SLAM merge runs): coarse init, then re-associate
                              query->reference by nearest Plücker neighbour and
                              re-solve (R, t, s) each iteration. A local method.
  B4  point_reduction_sim3  - collapse each line to a single point (segment
                              midpoint) and register the resulting point clouds
                              by RANSAC + Umeyama with scale, or by TEASER++.
                              Discards direction; the point-based estimator an
                              ORB-SLAM-style merge would use.
"""
import numpy as np
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..',
                                'third_party', 'ScalePluckerNet'))
from lib.sim3_solver import solve_translation_scale, _skew


def solve_rotation_l2(dq, dr):
    """L2 (Horn/Procrustes) rotation from corresponding unit directions, NO
    sign alignment. dq, dr: (3, N). Self-contained here since the 2026-08-14
    lib rewrite removed it — baselines must not depend on our solver's
    evolving internals."""
    U, _, Vt = np.linalg.svd(np.asarray(dr) @ np.asarray(dq).T)
    D = np.eye(3)
    D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    return U @ D @ Vt


# ── shared line-residual scoring ────────────────────────────────────────────
def _line_inliers(pl_q, pl_r, R, t, s, ang_deg=10.0, tau=0.3):
    """Inlier mask for line correspondences under (s, R, t): a pair is an inlier
    if the transformed query direction and moment both match the reference.
    pl_q, pl_r: (6, N) [m; d]."""
    mq, dq = pl_q[:3], pl_q[3:]
    mr, dr = pl_r[:3], pl_r[3:]
    d_t = R @ dq                                   # (3, N) transformed dirs
    m_t = s * (R @ mq) + np.cross(t[:, None], d_t, axis=0)
    cos = np.abs((d_t * dr).sum(0))
    ang_ok = cos > np.cos(np.deg2rad(ang_deg))
    mom_ok = np.linalg.norm(m_t - mr, axis=0) < tau * max(s, 1e-6)
    return ang_ok & mom_ok


# ── B2: Bartoli-Hartley-Kahl (CVPR 2003) linear solution + Sim(3) RANSAC ─────
def bartoli_sim3_ransac(pl_q, pl_r, n_iter=2000, ang_deg=10.0, tau=0.3,
                        seed=0, min_sample=2):
    """Sim(3) RANSAC around the linear line-motion solution of Bartoli, Hartley
    & Kahl (CVPR 2003): rotation from the line directions (SVD Procrustes),
    then the linear (t, s) solve from the moment constraints. Inlier-maximizing;
    final least-squares refit on the winning inlier set.
    pl_q, pl_r: (6, N) [m; d]. Returns (s, R, t, n_inliers)."""
    N = pl_q.shape[1]
    rng = np.random.default_rng(seed)
    best = (-1, None, None, None)
    if N < min_sample:
        return (1.0, np.eye(3), np.zeros(3), 0)
    for _ in range(n_iter):
        idx = rng.choice(N, min_sample, replace=False)
        q, r = pl_q[:, idx], pl_r[:, idx]
        R = solve_rotation_l2(q[3:], r[3:])                 # dirs -> R (SVD)
        t, s = solve_translation_scale(q, r, R)             # linear (t, s)
        if not np.isfinite(s) or s <= 0:
            continue
        mask = _line_inliers(pl_q, pl_r, R, t, s, ang_deg, tau)
        ic = int(mask.sum())
        if ic > best[0]:
            best = (ic, R, t, s)
    ic, R, t, s = best
    if R is None:
        return (1.0, np.eye(3), np.zeros(3), 0)
    mask = _line_inliers(pl_q, pl_r, R, t, s, ang_deg, tau)
    if mask.sum() >= 2:                                     # refit on inliers
        R2 = solve_rotation_l2(pl_q[3:, mask], pl_r[3:, mask])
        t2, s2 = solve_translation_scale(pl_q[:, mask], pl_r[:, mask], R2)
        if np.isfinite(s2) and s2 > 0:
            R, t, s = R2, t2, s2
    return (float(s), R, np.asarray(t).reshape(3), int(mask.sum()))


# ── B3: iterative closest-line Sim(3) ICP (local, re-associating) ───────────
def _extent(pts):
    c = pts.mean(0)
    return float(np.sqrt(((pts - c) ** 2).sum(1).mean())) + 1e-9


def line_icp_sim3(q_full, r_full, mid_q, mid_r, s0=None, n_iter=30,
                  gate=0.5, ang_deg=10.0):
    """Iterative closest-LINE Sim(3) refinement over the FULL maps (no matcher).
    Coarse init: scale from the extent ratio, rotation = identity, translation
    aligns the midpoint centroids (the extent-ratio/foot-point init a metric
    SLAM merge would seed an ICP from). Then each iteration associates every
    query line to its nearest reference line (in transformed midpoint space,
    direction-gated) and re-solves (R, t, s). Local -- depends on the init.

    q_full, r_full: (6, N)/(6, M) [m; d] full line maps.
    mid_q, mid_r:   (N, 3)/(M, 3) segment midpoints. Returns (s, R, t)."""
    if s0 is None:
        s0 = _extent(mid_r) / _extent(mid_q)
    R = np.eye(3)
    s = float(s0)
    t = mid_r.mean(0) - s * (R @ mid_q.mean(0))
    dq, dr = q_full[3:], r_full[3:]                          # (3, N)/(3, M)
    cos_gate = np.cos(np.deg2rad(ang_deg))
    prev = None
    for _ in range(n_iter):
        # transform query midpoints + directions, associate to nearest ref line
        mq_t = (s * (R @ mid_q.T)).T + t                     # (N, 3)
        dq_t = R @ dq                                        # (3, N)
        D = np.linalg.norm(mq_t[:, None, :] - mid_r[None, :, :], axis=2)  # (N,M)
        # direction gate: forbid associating near-orthogonal lines
        C = np.abs(dq_t.T @ dr)                              # (N, M)
        D = np.where(C > cos_gate, D, np.inf)
        j = np.argmin(D, axis=1)
        dmin = D[np.arange(len(j)), j]
        m = np.isfinite(dmin) & (dmin < gate * max(s, 1e-6) * _extent(mid_r))
        if m.sum() < 3:
            break
        R = solve_rotation_l2(q_full[3:, m], r_full[3:, j[m]])
        t2, s2 = solve_translation_scale(q_full[:, m], r_full[:, j[m]], R)
        if not np.isfinite(s2) or s2 <= 0:
            break
        # midpoint translation is the covariant one; recompute from association
        s = float(s2)
        t = mid_r[j[m]].mean(0) - s * (R @ mid_q[m].mean(0))
        key = (R.copy(), t.copy(), s)
        if prev is not None and np.linalg.norm(R - prev[0]) < 1e-7 \
                and abs(s - prev[2]) < 1e-7:
            break
        prev = key
    return (float(s), R, np.asarray(t).reshape(3))


# ── B4: point-reduction (line -> midpoint) + Umeyama / TEASER++ ─────────────
def umeyama_sim3(src, dst):
    """Closed-form similarity (Umeyama 1991) from point correspondences WITH
    scale. src, dst: (N, 3). Returns (s, R, t) s.t. dst ~= s R src + t."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    Sc, Dc = src - mu_s, dst - mu_d
    Sigma = (Dc.T @ Sc) / len(src)
    U, Dg, Vt = np.linalg.svd(Sigma)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    var_s = (Sc ** 2).sum() / len(src)
    s = float((Dg * np.diag(S)).sum() / (var_s + 1e-12))
    t = mu_d - s * (R @ mu_s)
    return s, R, np.asarray(t).reshape(3)


def point_reduction_sim3(mid_q, mid_r, n_iter=2000, seed=0, tau=None,
                         method='umeyama'):
    """B4: register the line MIDPOINT clouds (matcher correspondences) as a
    point cloud. method='umeyama' -> RANSAC (3-point minimal) + Umeyama with
    scale; method='teaser' -> TEASER++ with scale (if installed).
    mid_q, mid_r: (N, 3) corresponding midpoints. Returns (s, R, t, n_inliers)."""
    N = len(mid_q)
    if N < 3:
        return (1.0, np.eye(3), np.zeros(3), 0)
    if tau is None:
        tau = 0.1 * _extent(mid_r)
    if method == 'teaser':
        return _teaser_sim3(mid_q, mid_r)
    rng = np.random.default_rng(seed)
    best = (-1, None, None, None)
    for _ in range(n_iter):
        idx = rng.choice(N, 3, replace=False)
        try:
            s, R, t = umeyama_sim3(mid_q[idx], mid_r[idx])
        except np.linalg.LinAlgError:
            continue
        if not np.isfinite(s) or s <= 0:
            continue
        res = np.linalg.norm((s * (R @ mid_q.T)).T + t - mid_r, axis=1)
        ic = int((res < tau).sum())
        if ic > best[0]:
            best = (ic, s, R, t)
    ic, s, R, t = best
    if R is None:
        return (1.0, np.eye(3), np.zeros(3), 0)
    res = np.linalg.norm((s * (R @ mid_q.T)).T + t - mid_r, axis=1)
    m = res < tau
    if m.sum() >= 3:                                          # refit on inliers
        s, R, t = umeyama_sim3(mid_q[m], mid_r[m])
    return (float(s), R, np.asarray(t).reshape(3), int(m.sum()))


def _teaser_sim3(mid_q, mid_r):
    """TEASER++ point registration with scale (B4b). Requires teaserpp_python."""
    import teaserpp_python
    p = teaserpp_python.RobustRegistrationSolver.Params()
    p.estimate_scaling = True
    p.cbar2 = 1.0
    p.noise_bound = 0.05 * _extent(mid_r)
    p.rotation_estimation_algorithm = \
        teaserpp_python.RobustRegistrationSolver.ROTATION_ESTIMATION_ALGORITHM.GNC_TLS
    p.rotation_gnc_factor = 1.4
    p.rotation_max_iterations = 100
    p.rotation_cost_threshold = 1e-6
    solver = teaserpp_python.RobustRegistrationSolver(p)
    solver.solve(mid_q.T, mid_r.T)                            # (3, N) each
    sol = solver.getSolution()
    return (float(sol.scale), np.asarray(sol.rotation),
            np.asarray(sol.translation).reshape(3), 0)


# ── B3b: 6D L2 ICP directly on the line cloud ──────────────────────────────
def line_icp_sim3_6d(q_full, r_full, s0=None, n_iter=50, trim=0.8,
                     sign_inv=True):
    """Sim(3) ICP whose association is a plain L2 nearest neighbour in the 6D
    Plucker space [m; d] itself (no midpoint proxy, no direction gate).

    Each iteration transforms the query lines by the current (R, t, s) --
    d' = R d,  m' = s R m + t x d' -- finds each one's nearest reference line
    under ||Lq - Lr||_2, and re-solves (R, t, s) from those associations
    (Procrustes on directions + the linear moment solve). Runs in the
    prenormed frame where the reference median foot radius is 1, so the
    moment and direction halves of the 6D vector are commensurate.

    sign_inv=True scores min(||Lq - Lr||, ||Lq + Lr||) and flips the matched
    reference line accordingly: the Plucker sign is arbitrary ([m;d] ~
    [-m;-d]) and ~47% of real correspondences are stored flipped, so a
    sign-blind L2 would penalise the baseline for a convention, not geometry.
    trim keeps the closest fraction of associations each iteration (standard
    trimmed ICP).  Returns (s, R, t)."""
    mq, dq = q_full[:3], q_full[3:]
    mr, dr = r_full[:3], r_full[3:]
    fq, fr = np.cross(dq.T, mq.T), np.cross(dr.T, mr.T)      # foot points
    s = float(_extent(fr) / _extent(fq)) if s0 is None else float(s0)
    R = np.eye(3)
    t = fr.mean(0) - s * (R @ fq.mean(0))
    Lr = np.concatenate([mr.T, dr.T], 1)                     # (M, 6)
    N = dq.shape[1]
    prev = None
    for _ in range(n_iter):
        d_t = R @ dq
        m_t = s * (R @ mq) + np.cross(np.tile(t, (N, 1)), d_t.T).T
        Lq = np.concatenate([m_t.T, d_t.T], 1)               # (N, 6)
        Dp = np.linalg.norm(Lq[:, None, :] - Lr[None, :, :], axis=2)
        if sign_inv:
            Dm = np.linalg.norm(Lq[:, None, :] + Lr[None, :, :], axis=2)
            flip, D = Dm < Dp, np.minimum(Dp, Dm)
        else:
            flip, D = np.zeros(Dp.shape, bool), Dp
        j = D.argmin(1)
        dmin = D[np.arange(N), j]
        keep = dmin <= np.quantile(dmin, trim)               # trimmed ICP
        if keep.sum() < 3:
            break
        tgt = Lr[j].copy()
        if sign_inv:
            tgt[flip[np.arange(N), j]] *= -1.0
        tgt = tgt[keep].T                                    # (6, K)
        R2 = solve_rotation_l2(dq[:, keep], tgt[3:])
        t2, s2 = solve_translation_scale(q_full[:, keep], tgt, R2)
        if not np.isfinite(s2) or s2 <= 0:
            break
        R, t, s = R2, np.asarray(t2).reshape(3), float(s2)
        if prev is not None and np.linalg.norm(R - prev[0]) < 1e-7 \
                and abs(s - prev[2]) < 1e-7:
            break
        prev = (R.copy(), t.copy(), s)
    return (float(s), R, np.asarray(t).reshape(3))
