"""Sim(3) solver baselines for line-map registration (the paper's baseline set, Ruey 2026-11-06).

Plücker convention [m; d] (moment first), as lib.sim3_solver:  d' = R d,  m' = s R m + t x d'.

  ransac_sim3                "RANSAC" (2026-11-17): PlueckerNet's RANSAC (lib/ransac_l2l.py + paper: hemisphere d_x > 0, 200 2-line
                             samples, SVD rotation, 6D L2 inlier test, refit on the inliers) with its SE(3) translation solve
                             replaced by the Bartoli line-motion Sim(3) solve (linear in t, s), fed OUR matcher's top-K.
                             Replaces the old Bartoli+SPN RANSAC (2000 samples, angle+moment test).  The CVPR'03 line-motion
                             paper is, as far as we know, Bartoli & Sturm -- check the citation before the paper uses it.
  teaser_fpfh_points         TEASER++ exactly as its authors' FPFH example (one knob, the voxel size) on the REAL clouds.
  line_icp_sim3_6d_pca       6D line ICP (trimmed L2 on the Plücker cloud) from a PCA start [F] (only the PCA rows run, 2026-11-17;
                             line_icp_sim3_6d / point_icp_sim3 = the extent-ratio inner loops they call).
  point_icp_sim3_pca         3D point ICP with scale on the real clouds from a PCA start [F].
  umeyama_sim3, pca_sim3_init, solve_rotation_l2, solve_translation_scale   shared closed forms.
[F] = same-extent assumption (scale from the two clouds' extent ratio), flagged in every table.
Removed 2026-11-06 with their rows: LiDAR-VGGT, TEASER++ on matched midpoints, midpoint RANSAC + Umeyama, the
re-associating line ICP (B3), TEASER++ FPFH on points sampled from lines.
"""
import numpy as np


def _skew(v):
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


def solve_translation_scale(L1, L2, R):
    """Linear 3Nx4 LS for (t, s) from m2 = s R m1 + t x (R d1). L*: (6, N).
    Self-contained here since the 2026-10 lib rewrite removed it -- baselines
    must not depend on our solver's evolving internals."""
    m1, d1, m2 = L1[:3], L1[3:], L2[:3]
    N = L1.shape[1]
    Rm1, Rd1 = R @ m1, R @ d1
    A = np.zeros((3 * N, 4)); b = np.zeros(3 * N)
    for i in range(N):
        r = 3 * i
        A[r:r + 3, :3] = -_skew(Rd1[:, i])
        A[r:r + 3, 3] = Rm1[:, i]
        b[r:r + 3] = m2[:, i]
    x, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    return x[:3], float(x[3])


def solve_rotation_l2(dq, dr):
    """L2 (Horn/Procrustes) rotation from corresponding unit directions, NO
    sign alignment. dq, dr: (3, N). Self-contained here since the 2026-08-14
    lib rewrite removed it — baselines must not depend on our solver's
    evolving internals."""
    U, _, Vt = np.linalg.svd(np.asarray(dr) @ np.asarray(dq).T)
    D = np.eye(3)
    D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    return U @ D @ Vt


# ── RANSAC: PlueckerNet's RANSAC (third_party/PlueckerNet/lib/ransac_l2l.py) with the Bartoli Sim(3) solve ──────
def hemisphere(pl):
    """PlueckerNet's hemisphere (paper Sec. 3.1, arXiv 2012.01096: "L2 normalizing its direction vector v to a unit-sphere, and then
    set the value of the first dimension of v to be greater than 0"): flip each [m; d] line so d_x > 0.  pl: (6, N)."""
    pl = np.asarray(pl, float)
    sg = np.sign(pl[3]); sg[sg == 0] = 1
    return pl * sg[None]


def _pn_rotation(q, r):
    """PlueckerNet's rotation: SVD of sum d_r d_q^T, divided by its determinant (ransac_l2l.model_estimate)."""
    U, _, Vt = np.linalg.svd(r[3:] @ q[3:].T)
    Rm = U @ Vt
    return Rm / np.linalg.det(Rm)


def _pn_score(pl_q, pl_r, R, t, s, thr):
    """PlueckerNet's inlier test (ransac_l2l.score) with the Sim(3) line motion: ||[m_r; d_r] - H [m_q; d_q]||_2 < thr,
    H = [[s R, [t]x R], [0, R]]."""
    d_t = R @ pl_q[3:]
    m_t = s * (R @ pl_q[:3]) + np.cross(t[:, None], d_t, axis=0)
    return np.linalg.norm(pl_r - np.vstack([m_t, d_t]), axis=0) < thr


def ransac_sim3(pl_q, pl_r, max_iterations=200, inlier_threshold=0.5, seed=0):
    """The paper's RANSAC baseline (Ruey 2026-11-17: "make it the original pluckernet ransac method, but just extend the solving
    with Bartoli sim3 formulation ... use the hemisphere they used in pluckernet").  PlueckerNet's run_ransac step by step:
    both clouds onto PlueckerNet's hemisphere (d_x > 0); max_iterations 2-line samples (np.random.choice with replacement, as theirs);
    rotation by SVD of the directions; then, in place of their SE(3) translation pinv, the Bartoli line-motion Sim(3) solve
    m_r = s R m_q + t x R d_q, linear in (t, s); best = most inliers under their 6D L2 test; final least-squares refit
    (rotation SVD + linear (t, s)) on the winning inliers.  pl_q, pl_r: (6, N) [m; d] correspondences.
    Returns (s, R, t, n_inliers)."""
    pl_q, pl_r = hemisphere(pl_q), hemisphere(pl_r)
    N = pl_q.shape[1]
    rng = np.random.default_rng(seed)
    best_ic, best = 0, None
    if N < 2:
        return (1.0, np.eye(3), np.zeros(3), 0)
    for _ in range(max_iterations):
        idx = rng.choice(N, 2)
        q, r = pl_q[:, idx], pl_r[:, idx]
        R = _pn_rotation(q, r)
        t, s = solve_translation_scale(q, r, R)
        if not (np.isfinite(s) and np.all(np.isfinite(t))):
            continue
        mask = _pn_score(pl_q, pl_r, R, t, s, inlier_threshold)
        ic = int(mask.sum())
        if ic > best_ic:
            best_ic, best = ic, (R, t, s, mask)
    if best is None:
        return (1.0, np.eye(3), np.zeros(3), 0)
    R, t, s, mask = best
    if best_ic > 1:                                           # their inlier-set optimisation (best_fit_transform), Sim(3)
        R = _pn_rotation(pl_q[:, mask], pl_r[:, mask])
        t, s = solve_translation_scale(pl_q[:, mask], pl_r[:, mask], R)
    return (float(s), R, np.asarray(t).reshape(3), best_ic)


def _extent(pts):
    c = pts.mean(0)
    return float(np.sqrt(((pts - c) ** 2).sum(1).mean())) + 1e-9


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
    N, M = dq.shape[1], Lr.shape[0]
    from scipy.spatial import cKDTree
    tree = cKDTree(np.vstack([Lr, -Lr]) if sign_inv else Lr)
    prev = None
    for _ in range(n_iter):
        d_t = R @ dq
        m_t = s * (R @ mq) + np.cross(np.tile(t, (N, 1)), d_t.T).T
        Lq = np.concatenate([m_t.T, d_t.T], 1)               # (N, 6)
        # exact nearest neighbour under ||Lq - Lr|| (and ||Lq + Lr|| when sign_inv) by a k-d tree over [Lr; -Lr] -- the same
        # association as the dense N x M argmin it replaced (2026-11-17: the dense arrays OOM-killed 6 workers at 28 GB)
        dmin, idx = tree.query(Lq)
        j, flp = idx % M, idx >= M
        keep = dmin <= np.quantile(dmin, trim)               # trimmed ICP
        if keep.sum() < 3:
            break
        tgt = Lr[j].copy()
        tgt[flp] *= -1.0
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


# ── B4b-std: TEASER++ with its OWN FPFH front-end (the published pipeline) ──
def teaser_fpfh_points(Pq, Pr, vox_frac=0.02, max_clique_s=30.0):
    """TEASER++ exactly as its authors' FPFH example runs it (teaser_python_fpfh_icp), on REAL point clouds.

    Their recipe has ONE knob, the voxel size v: voxel down-sampling at v, normals within 2v (30 neighbours), FPFH
    within 5v (100 neighbours), mutual nearest-neighbour feature correspondences, then TEASER++ with noise bound v,
    cbar2 1, GNC-TLS rotation (factor 1.4, 100 iterations, cost threshold 1e-12).  Two changes, both forced by the
    problem: v is a FRACTION of each cloud's own RMS extent (the mono map has no metric scale, so no metric voxel is
    knowable), and estimate_scaling is on (their example is SE(3)); the noise bound is v of the REFERENCE.  The
    max-clique time is bounded so one pathological pair cannot stall a pool.
    """
    import open3d as o3d
    import teaserpp_python as tpp
    from scipy.spatial import cKDTree
    out = []
    for P in (np.asarray(Pq, float), np.asarray(Pr, float)):
        e = _extent(P)
        if e <= 0 or len(P) < 3:
            return None
        v = vox_frac * e
        pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P)).voxel_down_sample(v)
        pc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=2 * v, max_nn=30))
        f = o3d.pipelines.registration.compute_fpfh_feature(pc, o3d.geometry.KDTreeSearchParamHybrid(radius=5 * v, max_nn=100))
        out.append((np.asarray(pc.points), np.asarray(f.data).T, v))
    (Aq, Fq, _), (Ar, Fr, vr) = out
    if len(Aq) < 3 or len(Ar) < 3:
        return None
    _, j = cKDTree(Fr).query(Fq, k=1)
    _, i = cKDTree(Fq).query(Fr, k=1)
    q = np.arange(len(Fq))
    keep = i[j] == q                                         # mutual filter, as their example
    src, dst = Aq[q[keep]], Ar[j[keep]]
    if len(src) < 3:
        return None
    params = tpp.RobustRegistrationSolverParams(
        cbar2=1.0, noise_bound=vr, estimate_scaling=True,
        rotation_estimation_algorithm=tpp.RotationEstimationAlgorithm.GNC_TLS,
        rotation_gnc_factor=1.4, rotation_max_iterations=100, rotation_cost_threshold=1e-12,
        max_clique_time_limit=max_clique_s, max_clique_num_threads=1)
    sv = tpp.RobustRegistrationSolver(*params)
    sv.solve(src.T, dst.T)
    sol = sv.solution
    return (float(sol.scale), np.asarray(sol.rotation), np.asarray(sol.translation).reshape(3), int(len(src)))


def fpfh_corr(Pq, Pr, vox_frac=0.02):
    """The FPFH correspondences of teaser_fpfh_points (same recipe, factored out 2026-12-12 for the other point solvers;
    teaser_fpfh_points itself is unchanged): -> (src, dst, v_ref) or None."""
    import open3d as o3d
    from scipy.spatial import cKDTree
    out = []
    for P in (np.asarray(Pq, float), np.asarray(Pr, float)):
        e = _extent(P)
        if e <= 0 or len(P) < 3:
            return None
        v = vox_frac * e
        pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P)).voxel_down_sample(v)
        pc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=2 * v, max_nn=30))
        f = o3d.pipelines.registration.compute_fpfh_feature(pc, o3d.geometry.KDTreeSearchParamHybrid(radius=5 * v, max_nn=100))
        out.append((np.asarray(pc.points), np.asarray(f.data).T, v))
    (Aq, Fq, _), (Ar, Fr, vr) = out
    if len(Aq) < 3 or len(Ar) < 3:
        return None
    _, j = cKDTree(Fr).query(Fq, k=1); _, i = cKDTree(Fq).query(Fr, k=1)
    q = np.arange(len(Fq)); keep = i[j] == q
    return Aq[q[keep]], Ar[j[keep]], vr


TURBOREG = '/home/rueyday/baselines_ext/Sim3-TurboReg/bindings'


def turboreg_fpfh_points(Pq, Pr, vox_frac=0.02, max_points=7000):
    """Sim(3)-TurboReg (Zhou, Yan et al., arXiv 2611.14135; official code 7cfa88d, `turboreg_gpu.register_sim3`, CPU) on the
    SAME FPFH correspondences as TEASER++ (fpfh_corr), README defaults (epsilon_scale 0.1) except inlier_threshold = v_ref,
    the noise bound TEASER++ gets.  Returns (s, R, t, n_corr) with dst ~= s R src + t, or None (it raises when no valid
    hypothesis exists)."""
    import sys as _s
    if TURBOREG not in _s.path:
        _s.path.insert(0, TURBOREG)
    import torch, turboreg_gpu as tr
    c = fpfh_corr(Pq, Pr, vox_frac)
    if c is None or len(c[0]) < 3:
        return None
    src, dst, v = c
    o = tr.Sim3Options(); o.epsilon_scale = 0.1; o.inlier_threshold = float(v); o.max_points = max_points
    try:
        r = tr.register_sim3(torch.as_tensor(src, dtype=torch.float32), torch.as_tensor(dst, dtype=torch.float32), o)
    except Exception:
        return None
    T = np.asarray(r.transformation.cpu() if hasattr(r.transformation, 'cpu') else r.transformation, float)
    s = float(r.scale); return s, T[:3, :3] / s, T[:3, 3], int(len(src))


def kiss_matcher_points(Pq, Pr, vox_frac=0.02):
    """KISS-Matcher (Lim et al., ICRA 2025; official `kiss-matcher` 1.0.2 wheel, MIT-SPARK) on REAL point clouds [F].

    Faster-PFH features + ROBIN k-core pruning + GNC-TLS, all inside the library, at its default gains (normal 3v,
    FPFH 5v, noise bounds 1.0 / 0.75 v). It solves SE(3) only, so the scale is the same-extent assumption [F]: the
    query is pre-scaled by the RMS-extent ratio s0 (as point_icp_sim3_pca), then registered rigidly. The one knob, the
    voxel v, is a FRACTION of the reference's RMS extent (as teaser_fpfh_points; no metric voxel exists for the mono map).
    Returns (s, R, t) with dst ~= s R src + t, or None when the library reports no valid solution.
    """
    import kiss_matcher as km
    A = np.asarray(Pq, float); B = np.asarray(Pr, float)
    if len(A) < 3 or len(B) < 3:
        return None
    er = _extent(B); s0 = er / _extent(A)
    v = vox_frac * er
    m = km.KISSMatcher(km.KISSMatcherConfig(voxel_size=v))
    sol = m.estimate((s0 * A).astype(np.float32), B.astype(np.float32))
    if not sol.valid:
        return None
    return float(s0), np.asarray(sol.rotation, float), np.asarray(sol.translation, float).reshape(3)


def _vote_scale(src, dst, noise, max_corr=1500, seed=0):
    """TEASER++'s scale step (Yang et al. T-RO 2020, Sec. V-A): every pair of correspondences gives a translation-invariant
    measurement (TIM) a = src_i - src_j, b = dst_i - dst_j and a scale s_k = |b| / |a| with bound alpha_k = 2 noise / |a|;
    adaptive voting returns the scale inside the most intervals [s_k - alpha_k, s_k + alpha_k] (the mid-point of that
    max-consensus set's s_k range).  Pairs are drawn from <= max_corr correspondences (all pairs: ~1.1M TIMs)."""
    rng = np.random.default_rng(seed)
    n = len(src)
    if n > max_corr:
        k = rng.choice(n, max_corr, replace=False); src, dst = src[k], dst[k]; n = max_corr
    i, j = np.triu_indices(n, 1)
    la = np.linalg.norm(src[i] - src[j], axis=1); lb = np.linalg.norm(dst[i] - dst[j], axis=1)
    ok = la > 2 * noise                                       # too short to say anything about scale
    if ok.sum() < 3:
        return None, 0
    sk, al = lb[ok] / la[ok], 2 * noise / la[ok]
    ev = np.concatenate([np.stack([sk - al, np.ones_like(sk)], 1), np.stack([sk + al, -np.ones_like(sk)], 1)])
    ev = ev[np.lexsort((-ev[:, 1], ev[:, 0]))]                # opens before closes at the same value
    c = np.cumsum(ev[:, 1]); b = int(np.argmax(c))
    x = ev[b, 0]
    sel = np.abs(sk - x) <= al
    return float(np.median(sk[sel])), int(c[b])


def kiss_sim3_points(Pq, Pr, vox_frac=0.02):
    """Sim(3) KISS-Matcher (2026-12-11, Ruey: "combine both making a sim3 kiss matcher"): KISS-Matcher's own Faster-PFH
    matching (official wheel, `match`) -> TEASER++'s scale estimation by adaptive voting over TIM length ratios
    (_vote_scale) -> query rescaled -> KISS-Matcher's own k-core pruning + GNC-TLS (`prune_and_solve`, valid once the
    scale is fixed).  Features need a common voxel, so the query is first pre-scaled by the RMS-extent ratio s0 (as
    kiss_matcher_points / teaser_fpfh_points); the voted scale then CORRECTS s0.  Returns (s, R, t, n_corr) with
    dst ~= s R src + t, or None."""
    import kiss_matcher as km
    A = np.asarray(Pq, float); B = np.asarray(Pr, float)
    if len(A) < 3 or len(B) < 3:
        return None
    er = _extent(B); s0 = er / _extent(A); v = vox_frac * er
    m = km.KISSMatcher(km.KISSMatcherConfig(voxel_size=v))
    sm, tm = m.match((s0 * A).T.astype(np.float64), B.T.astype(np.float64))
    src = np.asarray(sm, float).reshape(-1, 3); dst = np.asarray(tm, float).reshape(-1, 3)
    if len(src) < 3:
        return None
    s1, _ = _vote_scale(src, dst, v)
    if s1 is None:
        return None
    m2 = km.KISSMatcher(km.KISSMatcherConfig(voxel_size=v))
    sol = m2.prune_and_solve([x.astype(np.float32).reshape(3, 1) for x in s1 * src], [x.astype(np.float32).reshape(3, 1) for x in dst])
    if not sol.valid:
        return None
    return float(s0 * s1), np.asarray(sol.rotation, float), np.asarray(sol.translation, float).reshape(3), int(len(src))


# ── B3c: Sim(3) ICP directly on POINT CLOUDS ───────────────────────────────
def point_icp_sim3(Pq, Pr, s0=None, n_iter=50, trim=0.8, max_pts=20000, seed=0):
    """Trimmed Sim(3) ICP on two point clouds. The point-representation
    counterpart of line_icp_sim3_6d, and the control that separates the
    REPRESENTATION from the DESCRIPTOR: if FPFH+TEASER fails here but this
    works, the descriptor is the problem; if both fail, points are.

    Correspondence-free (nearest neighbour each iteration) but INITIALISATION-
    dependent: scale from the extent ratio, rotation identity, translation
    aligning centroids -- the seed a metric SLAM merge would supply.
    """
    from scipy.spatial import cKDTree
    rng = np.random.default_rng(seed)
    A = np.asarray(Pq, float); B = np.asarray(Pr, float)
    if len(A) > max_pts:
        A = A[rng.choice(len(A), max_pts, replace=False)]
    if len(B) > max_pts:
        B = B[rng.choice(len(B), max_pts, replace=False)]
    if len(A) < 3 or len(B) < 3:
        return 1.0, np.eye(3), np.zeros(3)
    s = float(_extent(B) / max(_extent(A), 1e-9)) if s0 is None else float(s0)
    R = np.eye(3); t = B.mean(0) - s * (R @ A.mean(0))
    tree = cKDTree(B)
    prev = None
    for _ in range(n_iter):
        X = (s * (R @ A.T).T) + t
        d, j = tree.query(X, k=1)
        keep = d <= np.quantile(d, trim)
        if keep.sum() < 3:
            break
        f = umeyama_sim3(A[keep], B[j[keep]])
        if f is None:
            break
        s2, R2, t2 = f
        if not np.isfinite(s2) or s2 <= 0:
            break
        R, t, s = R2, np.asarray(t2).reshape(3), float(s2)
        if prev is not None and np.linalg.norm(R - prev[0]) < 1e-7 and abs(s - prev[1]) < 1e-7:
            break
        prev = (R.copy(), s)
    return float(s), R, np.asarray(t).reshape(3)
def _fit_cost(Aq, Ar, R, t, s, trim=0.8):
    """Trimmed mean nearest-neighbour distance, in reference units. DATA FIT
    ONLY -- ground truth is never consulted."""
    from scipy.spatial import cKDTree
    P = s * (R @ np.asarray(Aq).T).T + np.asarray(t).reshape(3)
    d, _ = cKDTree(np.asarray(Ar)).query(P, k=1)
    d = np.sort(d)[:max(3, int(trim * len(d)))]
    return float(d.mean() / max(_extent(Ar), 1e-9))



# ── PCA initialisation: a REALIZABLE global init for the local methods ──────
# WHY THIS REPLACES THE GT-INIT ROW AS THE FAIR COMPARISON. Reporting ICP only
# from a ground-truth start measures a system nobody can deploy: if a local
# method needs an initialisation, the SYSTEM has to produce one. The standard
# GT-free answer is to align the two clouds' principal axes -- centroids give
# translation, the ratio of spreads gives scale, and the eigenvectors of the
# scatter matrices give rotation up to axis sign. That is computable from the
# two maps alone, at run time, with no ground truth anywhere.
#
# The sign ambiguity is real and must be handled: eigenvectors are defined up to
# sign, so the axes give 4 proper rotations (det=+1). All 4 are tried and the
# winner is chosen by DATA FIT, never by GT. Axis ORDER is not permuted -- that
# would be 24 candidates and assumes the spreads are comparable enough to rank,
# which cross-modal maps do not guarantee; the sign set is the honest minimum.
def pca_sim3_init(Aq, Ar):
    """-> list of (s, R, t) candidates aligning cloud Aq onto Ar. GT-free."""
    Aq, Ar = np.asarray(Aq, float), np.asarray(Ar, float)
    if len(Aq) < 4 or len(Ar) < 4:
        return [(1.0, np.eye(3), np.zeros(3))]
    cq, cr = Aq.mean(0), Ar.mean(0)
    Xq, Xr = Aq - cq, Ar - cr
    # principal axes, descending spread
    wq, Uq = np.linalg.eigh(Xq.T @ Xq / len(Xq))
    wr, Ur = np.linalg.eigh(Xr.T @ Xr / len(Xr))
    Uq, Ur = Uq[:, ::-1], Ur[:, ::-1]
    wq, wr = wq[::-1], wr[::-1]
    s0 = float(np.sqrt(max(wr.sum(), 1e-12) / max(wq.sum(), 1e-12)))
    out = []
    for sx in (1, -1):
        for sy in (1, -1):
            S = np.diag([sx, sy, 1.0])
            R = Ur @ S @ Uq.T
            if np.linalg.det(R) < 0:
                R = Ur @ np.diag([sx, sy, -1.0]) @ Uq.T
            out.append((s0, R, cr - s0 * (R @ cq)))
    return out


def point_icp_sim3_pca(Pq, Pr, n_iter=50, trim=0.8, max_pts=20000, seed=0):
    """point_icp_sim3 from a PCA initialisation. Candidate chosen by data fit."""
    Pq, Pr = np.asarray(Pq, float), np.asarray(Pr, float)
    # TWO-STAGE: screen the 4 sign candidates cheaply, refine only the winner.
    # Running all four to convergence cost 2.95 s/pair -- 13x the sign-handling
    # cost and the dominant term in the whole sweep.
    cands = pca_sim3_init(Pq, Pr)
    if len(cands) > 1:
        sc = []
        for s0, R0, t0 in cands:
            A = s0 * (R0 @ Pq.T).T + t0
            try:
                s, Rm, t = point_icp_sim3(A, Pr, s0=1.0, n_iter=8, trim=trim,
                                          max_pts=max_pts, seed=seed)
            except Exception:
                continue
            sc.append((_fit_cost(Pq, Pr, Rm @ R0, s * (Rm @ t0) + t, s * s0, trim),
                       (s0, R0, t0)))
        if sc:
            sc.sort(key=lambda z: z[0]); cands = [sc[0][1]]
    best = None
    for s0, R0, t0 in cands:
        A = s0 * (R0 @ Pq.T).T + t0
        try:
            s, Rm, t = point_icp_sim3(A, Pr, s0=1.0, n_iter=n_iter, trim=trim,
                                      max_pts=max_pts, seed=seed)
        except Exception:
            continue
        S, R, T = s * s0, Rm @ R0, s * (Rm @ t0) + t
        c = _fit_cost(Pq, Pr, R, T, S, trim)
        if best is None or c < best[0]:
            best = (c, S, R, T)
    if best is None:
        return point_icp_sim3(Pq, Pr, n_iter=n_iter, trim=trim, max_pts=max_pts, seed=seed)
    return best[1], best[2], best[3]


def line_icp_sim3_6d_pca(q_full, r_full, n_iter=50, trim=0.8, seed=0):
    """line_icp_sim3_6d from a PCA initialisation over the line FOOT POINTS."""
    q_full = np.asarray(q_full, float); r_full = np.asarray(r_full, float)
    fq = np.cross(q_full[3:].T, q_full[:3].T)
    fr = np.cross(r_full[3:].T, r_full[:3].T)
    # Foot points f = d x m are SIGN-INVARIANT, so the init is immune to the
    # Plucker ambiguity. TWO-STAGE screening as in point_icp_sim3_pca.
    def _ap(s0, R0, t0):
        m, d = q_full[:3], q_full[3:]
        d2 = R0 @ d
        m2 = s0 * (R0 @ m) + np.cross(np.tile(t0, (q_full.shape[1], 1)), d2.T).T
        return np.vstack([m2, d2])
    cands = pca_sim3_init(fq, fr)
    if len(cands) > 1:
        sc = []
        for s0, R0, t0 in cands:
            try:
                s, Rm, t = line_icp_sim3_6d(_ap(s0, R0, t0), r_full, s0=1.0,
                                            n_iter=8, trim=trim)
            except Exception:
                continue
            t = np.asarray(t).reshape(3)
            sc.append((_fit_cost(fq, fr, Rm @ R0, s * (Rm @ t0) + t, s * s0, trim),
                       (s0, R0, t0)))
        if sc:
            sc.sort(key=lambda z: z[0]); cands = [sc[0][1]]
    best = None
    for s0, R0, t0 in cands:
        m, d = q_full[:3], q_full[3:]
        d2 = R0 @ d
        m2 = s0 * (R0 @ m) + np.cross(np.tile(t0, (q_full.shape[1], 1)), d2.T).T
        try:
            s, Rm, t = line_icp_sim3_6d(np.vstack([m2, d2]), r_full, s0=1.0,
                                        n_iter=n_iter, trim=trim)
        except Exception:
            continue
        t = np.asarray(t).reshape(3)
        S, R, T = s * s0, Rm @ R0, s * (Rm @ t0) + t
        c = _fit_cost(fq, fr, R, T, S, trim)
        if best is None or c < best[0]:
            best = (c, S, R, T)
    if best is None:
        return line_icp_sim3_6d(q_full, r_full, n_iter=n_iter, trim=trim)
    return best[1], best[2], best[3]
