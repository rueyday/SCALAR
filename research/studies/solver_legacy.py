"""Retired helpers of lib/sim3_solver.py, moved here 2026-12-16 (codebase cleanup) so lib holds only the shipped solver.
The research/studies scripts that reproduce older solver variants import them from here.
    _observable              the 2-line skew gate |d1 x d2| > skew_min (the sample gate until 2026-12-11; now lib's _rank_ratio)
    _alternation_step(_batch) the latent alternation refit (upper-bound direction term, raw coordinates; the refit until 2026-12-11,
                             now lib's _exact_step)
    everything below the marker: lib/sim3_solver.py as of 2026-12-17 before the rewrite (basis-matrix _overlap(R, t, s, dq, fq, Yr),
                             _transform, _basis, _pair_cost, _ref_frame, _best_hypothesis / _refit with Yr, solve_sim3);
                             the rewrite gives bit-identical poses, the studies keep their old helper signatures
Verbatim copies; nothing here is used by registration.py or the C++ port."""
import numpy as np

def _observable(d, T, skew_min):
    """Keep line pairs that are not near-parallel: |d1 x d2| = sin(angle) > skew_min.  (The sample gate until 2026-12-11, now
    _rank_ratio; kept because the research/studies scripts import it.)"""
    return np.linalg.norm(np.cross(d[T[:, 0]], d[T[:, 1]]), axis=-1) > skew_min

# The latent alternation below (upper-bound direction term, raw coordinates) was the refit until 2026-12-11; it is kept
# because the research/studies scripts import it.  The solver now refits with _exact_step.
def _alternation_step_batch(dq, fq, dr, fr, R, t, s, sx_max=np.inf):
    """One step of closed-form alternating descent on the Grassmann projection cost, for N problems at once:
    dq, fq, dr, fr (N, L, 3), R (N, 3, 3), t (N, 3), s (N,) -> (R, t, s, ok); rows with ok False are degenerate
    (the caller keeps their previous pose)."""
    eta = 1.0 / np.sqrt(1.0 + (fr * fr).sum(-1))                       # (N, L)
    y = eta[..., None] * fr                                            # reference [f; 1]/n, spatial part
    u = np.einsum('nij,nlj->nli', R, dq)                               # transformed query direction
    q = s[:, None, None] * np.einsum('nij,nlj->nli', R, fq) + t[:, None, :]   # transformed query foot
    dot = lambda a, b: (a * b).sum(-1)
    perp = lambda a: a - u * dot(u, a)[..., None]
    # block 1: latents
    lam = dot(u, dr) / s[:, None]
    pq = perp(q)
    gam = (dot(pq, perp(y)) + eta) / (dot(pq, pq) + 1.0)
    alp = dot(u, y - gam[..., None] * q) / s[:, None]
    x_dir = dq * lam[..., None]
    x_aff = dq * alp[..., None] + gam[..., None] * fq
    # block 2: similarity Procrustes, with the affine points centred under weights gam
    H = (gam * gam).sum(-1)
    Hs = np.where(H < 1e-12, 1.0, H)
    mux = (gam[..., None] * x_aff).sum(1) / Hs[:, None]
    muy = (gam[..., None] * y).sum(1) / Hs[:, None]
    xa = x_aff - gam[..., None] * mux[:, None]
    ya = y - gam[..., None] * muy[:, None]
    U, S, Vt = np.linalg.svd(np.einsum('nli,nlj->nij', dr, x_dir) + np.einsum('nli,nlj->nij', ya, xa))
    det = np.linalg.det(U @ Vt)
    D = np.tile(np.eye(3), (len(U), 1, 1))
    D[:, 2, 2] = det
    Rn = U @ D @ Vt
    Sx = (x_dir ** 2).sum((1, 2)) + (xa ** 2).sum((1, 2))
    # degenerate: Sx grows like 1/s^2 as the scale collapses
    sn = np.clip((S[:, 0] + S[:, 1] + det * S[:, 2]) / np.where(Sx > 0, Sx, 1.0), 1e-3, 1e3)
    tn = muy - sn[:, None] * np.einsum('nij,nj->ni', Rn, mux)
    ok = ((H >= 1e-12) & (Sx / dq.shape[1] <= sx_max) & np.isfinite(Rn).all((1, 2)) & np.isfinite(tn).all(1)
          & np.isfinite(sn))
    return Rn, tn, sn, ok

def _alternation_step(dq, fq, dr, fr, R, t, s, sx_max=np.inf):
    """One alternating step for a single problem (L, 3) -> (R, t, s), or None if degenerate."""
    Rn, tn, sn, ok = _alternation_step_batch(dq[None], fq[None], dr[None], fr[None], R[None], np.asarray(t)[None],
                                             np.array([s], float), sx_max)
    return (Rn[0], tn[0], sn[0]) if ok[0] else None


# ---- lib/sim3_solver.py as of 2026-12-17, before the rewrite (verbatim) ----
def _dir_foot(L):
    """Plücker [m; d] (..., 6) -> unit direction d and foot point f = d x m """
    d = L[..., 3:] / np.linalg.norm(L[..., 3:], axis=-1, keepdims=True)
    return d, np.cross(d, L[..., :3])

def _transform(d, f, R, t, s):
    """Apply x -> s R x + t to lines (d, f) (K, 3) under H poses -> (H, K, 3) each."""
    Rt = np.swapaxes(R, 1, 2)
    d2 = d @ Rt
    p = s[:, None, None] * (f @ Rt) + t[:, None, :]
    return d2, p - d2 * (d2 * p).sum(-1, keepdims=True)

def _basis(d, f):
    """A line's point on G(2,4): the orthonormal 4x2 basis of span{[d; 0], [f; 1]} """
    n = np.sqrt(1.0 + (f * f).sum(-1, keepdims=True))
    z = np.zeros_like(n)
    return np.stack([np.concatenate([d, z], -1), np.concatenate([f, 1.0 + z], -1) / n], -1)

def _overlap(R, t, s, dq, fq, Yr):
    """||Yq^T Yr||_F^2 for H poses x K correspondences -> (H, K). It is 2 when the
    transformed query line coincides with its reference line; the projection distance is
    ||Pq - Pr||_F^2 = 4 - 2 * overlap."""
    Yq = _basis(*_transform(dq, fq, R, t, s))                  # (H, K, 4, 2)
    return ((np.swapaxes(Yq, -1, -2) @ Yr) ** 2).sum((-2, -1))

def _pair_cost(dq, fq, dr, fr, R, t, s):
    """2-line G(2,4) projection cost sum_l ||Pq_l - Pr_l||_F^2 = sum_l (4 - 2 overlap_l) for N hypotheses, each on its
    own 2 lines: dq, fq, dr, fr (N, 2, 3), R (N, 3, 3), t (N, 3), s (N,) -> (N,)."""
    Rt = np.swapaxes(R, 1, 2)
    v = dq @ Rt
    p = s[:, None, None] * (fq @ Rt) + t[:, None, :]
    p = p - v * (v * p).sum(-1, keepdims=True)
    ov = (np.swapaxes(_basis(v, p), -1, -2) @ _basis(dr, fr)) ** 2
    return (4.0 - 2.0 * ov.sum((-2, -1))).sum(-1)

def _procrustes(Dq, Dr):
    """Rotations best mapping directions Dq onto Dr (Kabsch): (NS, L, 3) -> (NS, 3, 3)."""
    U, _, Vt = np.linalg.svd(np.einsum('nli,nlj->nij', Dr, Dq))
    D = np.tile(np.eye(3), (len(U), 1, 1))
    D[:, 2, 2] = np.linalg.det(U @ Vt)
    return U @ D @ Vt

def _skew(v):
    x, y, z = v[..., 0], v[..., 1], v[..., 2]
    o = np.zeros_like(x)
    return np.stack([np.stack([o, -z, y], -1),
                     np.stack([z, o, -x], -1),
                     np.stack([-y, x, o], -1)], -2)

def _solve_ts(dq, mq, dr, mr, R):
    """(t, s) given R, by least squares on m_r = s R m_q + t x (R d_q); s is not clamped (s <= 0 = invalid, the caller drops it)"""
    v = np.einsum('nij,nlj->nli', R, dq)
    w = np.einsum('nij,nlj->nli', R, mq)
    sg = np.where((v * dr).sum(-1, keepdims=True) < 0, -1.0, 1.0)
    v, w = v * sg, w * sg
    n, L = dq.shape[:2]
    A = np.concatenate([-_skew(v), w[..., None]], -1).reshape(n, 3 * L, 4)  # t x v = -[v]_x t
    b = mr.reshape(n, 3 * L, 1)
    At = np.swapaxes(A, 1, 2)
    x = np.linalg.solve(At @ A + 1e-9 * np.eye(4), At @ b)[..., 0]
    return x[:, :3], x[:, 3]

def _best_hypothesis(R, t, s, dq, fq, Yr, thr, chunk=256, block=50):
    """Index of the hypothesis with the most inliers (overlap > thr); the first on ties. """
    K = len(Yr)
    best_n, best_i = -1, 0
    for lo in range(0, len(R), chunk):
        idx = np.arange(lo, min(lo + chunk, len(R)))
        n = np.zeros(len(idx), int)
        for k in range(0, K, block):
            ks = slice(k, k + block)
            n += (_overlap(R[idx], t[idx], s[idx], dq[ks], fq[ks], Yr[ks]) > thr).sum(1)
            alive = n + max(K - k - block, 0) > best_n
            idx, n = idx[alive], n[alive]
            if len(idx) == 0:
                break
        if len(idx) and n.max() > best_n:
            best_n, best_i = n.max(), idx[n.argmax()]
    return best_i

def _rank_ratio(d, f, T):
    """Solvability of 2-line samples T (n, 2) of one map: sigma_min / ||J||_F of the 12 x 7 Jacobian J of the 2-line Sim(3)
    constraints (d' = d + w x d, m' = (1 + sig) m + tau x d + w x m) in (w, tau, sig), lines (unit d, frame feet f) in the map's
    own frame.  Two lines give 8 constraints for 7 DOF; the rank drops iff the lines are coplanar (parallel or intersecting)."""
    D, M = d[T], np.cross(f, d)[T]                                         # (n, 2, 3)
    Z1, Z3 = np.zeros(D.shape[:2] + (3, 1)), np.zeros(D.shape[:2] + (3, 3))
    J = np.concatenate([np.concatenate([-_skew(D), Z3, Z1], -1),
                        np.concatenate([-_skew(M), -_skew(D), M[..., None]], -1)], -2).reshape(len(T), 12, 7)
    A = np.swapaxes(J, 1, 2) @ J
    tr = np.trace(A, axis1=1, axis2=2)
    return np.sqrt(np.maximum(np.linalg.eigvalsh(A)[:, 0], 0.0) / np.where(tr > 0, tr, 1.0))

def _frame_feet(d, f, c, L):
    """feet of lines (unit d, any foot f) in the frame (c, L): perp(f - c) / L."""
    x = f - c
    return (x - d * (x * d).sum(-1, keepdims=True)) / L

def _ref_frame(d, f):
    """Scoring frame of a reference map (unit directions d, feet f): c = the point closest to all its lines (least
    squares), L = the median distance of its lines from c (1 if degenerate)."""
    P = np.eye(3)[None] - d[:, :, None] * d[:, None, :]
    c = np.linalg.lstsq(P.sum(0), np.einsum('nij,nj->i', P, f), rcond=None)[0]
    q = (f - c) - d * ((f - c) * d).sum(-1, keepdims=True)
    L = float(np.median(np.linalg.norm(q, axis=-1)))
    return c, (L if np.isfinite(L) and L > 0 else 1.0)

def _exact_step(dq, fq, dr, fr, R, t, s):
    """One step of exact alternating descent on the G(2,4) projection cost sum_l (4 - 2 overlap_l), single problem
    (L, 3) -> (R, t, s), or None if degenerate.  Block 1: for each reference basis vector w ([d_r; 0] and the spatial
    part y of [f_r; 1]/n) its closest point a [u; 0] + g [z; 1] on the transformed query line's span (u = R d_q,
    z = s R f_q + t), in closed form; block 2: the g-weighted similarity Procrustes of those points.  Monotone on the
    exact cost, the true pose is a fixed point on noise-free lines."""
    eta = 1.0 / np.sqrt(1.0 + (fr * fr).sum(-1))
    y = eta[:, None] * fr
    u = dq @ R.T
    z = s * (fq @ R.T) + t
    perp = lambda a: a - u * (u * a).sum(-1, keepdims=True)
    zp = perp(z)
    den = (zp * zp).sum(-1) + 1.0
    X, W, G = [], [], []
    for w, om in ((dr, 0.0), (y, eta)):
        g = ((zp * perp(w)).sum(-1) + om) / den
        a = (u * (w - g[:, None] * z)).sum(-1)
        X.append(dq * (a / s)[:, None] + g[:, None] * fq); W.append(w); G.append(g)
    X, W, G = np.concatenate(X), np.concatenate(W), np.concatenate(G)
    H = (G * G).sum()
    if H < 1e-12:
        return None
    mux = (G[:, None] * X).sum(0) / H
    muy = (G[:, None] * W).sum(0) / H
    xa = X - G[:, None] * mux
    ya = W - G[:, None] * muy
    U, S, Vt = np.linalg.svd(ya.T @ xa)
    D = np.diag([1.0, 1.0, np.linalg.det(U @ Vt)])
    Rn = U @ D @ Vt
    Sx = (xa * xa).sum()
    if Sx <= 0:
        return None
    sn = float((S * np.diag(D)).sum() / Sx)
    tn = muy - sn * Rn @ mux                     # no finite / sn > 0 test: never triggers (2026-12-16, evaluation/solver_sweep10/guards)
    return Rn, tn, sn

def _refit(dq, fq, dr, fr, Yr, R, t, s, thr, iters):
    """Re-solve the winning pose on ALL its inliers (reference frame): closed-form L2 (Kabsch on the sign-aligned
    directions, then (t, s) least squares on the moments), then `iters` exact alternating steps on G(2,4)."""
    inl = _overlap(R[None], t[None], np.array([s]), dq, fq, Yr)[0] > thr    # the winner always has >= 2 inliers in practice
    dq, fq, dr, fr = dq[inl], fq[inl], dr[inl], fr[inl]
    sg = np.where(((dq @ R.T) * dr).sum(-1) < 0, -1.0, 1.0)[:, None]
    Rl = _procrustes((dq * sg)[None], dr[None])
    tl, sl = _solve_ts(dq[None], np.cross(fq, dq)[None], dr[None], np.cross(fr, dr)[None], Rl)
    if np.isfinite(tl).all() and np.isfinite(sl).all() and sl[0] > 0:
        R, t, s = Rl[0], tl[0], float(sl[0])
    for _ in range(iters):
        step = _exact_step(dq, fq, dr, fr, R, t, s)
        if step is None:
            break
        R, t, s = step
    return R, t, float(s)

CERT_MIN = 2.1   # sigma_min threshold of the certificate (2026-12-17; real v156 cells: 2/2905 strict solves lost, 44% of failures flagged)


def _certificate(dq, fq, dr, fr, Yr, R, t, s, thr):
    """sigma_min of the 7-DOF Sim(3) Jacobian of the line constraints over the pose's G(2,4) inliers, all in the reference
    frame (unit-free).  Small = the inliers do not pin the pose down (parallel -> slide / spin about d, coplanar or concurrent
    -> scale free, too few).  Post-hoc only: it never changes the pose.  Study evaluation/solver_sweep10/certificate/."""
    inl = _overlap(R[None], t[None], np.array([s]), dq, fq, Yr)[0] > thr
    n = int(inl.sum())
    if n < 2:
        return 0.0
    D, M = dr[inl], np.cross(fr[inl], dr[inl])
    Z1, Z3 = np.zeros((n, 3, 1)), np.zeros((n, 3, 3))
    J = np.concatenate([np.concatenate([-_skew(D), Z3, Z1], -1),
                        np.concatenate([-_skew(M), -_skew(D), M[..., None]], -1)], -2).reshape(6 * n, 7)
    return float(np.sqrt(max(np.linalg.eigvalsh(J.T @ J)[0], 0.0)))


def solve_sim3(p_q, p_r, prob, topk=600, nsamp=3000, proj_thresh=1.97,
               rank_min=1e-3, seed=0, refit_iters=1, certify=False):
    """Sim(3) estimate (R, t, s) from a matcher probability matrix, in the caller's frame.
    certify=True: returns (R, t, s, ok) instead, ok = the certificate sigma_min >= CERT_MIN (pose unchanged; False = reject)."""
    if certify:
        return _solve_sim3(p_q, p_r, prob, topk, nsamp, proj_thresh, rank_min, seed, refit_iters, True)
    return _solve_sim3(p_q, p_r, prob, topk, nsamp, proj_thresh, rank_min, seed, refit_iters, False)[:3]


def _solve_sim3(p_q, p_r, prob, topk, nsamp, proj_thresh, rank_min, seed, refit_iters, certify):
    # candidate correspondences = the top-k scores, sorted by index
    k = min(topk, prob.size)
    flat = np.sort(np.argpartition(prob.ravel(), -k)[-k:])
    ir, iq = np.divmod(flat, prob.shape[1])
    Lq, Lr = p_q[iq].astype(float), p_r[ir].astype(float)
    dq, fq = _dir_foot(Lq)
    dr, fr = _dir_foot(Lr)
    mq = Lq[:, :3]

    # each map's own frame (centre c, median line distance L): the reference frame scores and refits (step 4-5), both frames
    # make the rank check unit-free
    cq, Lsq = _ref_frame(*_dir_foot(np.asarray(p_q, float)))
    c, Ls = _ref_frame(*_dir_foot(np.asarray(p_r, float)))
    fn = _frame_feet(dr, fr, c, Ls)

    # random 2-line samples, kept iff the 2-line constraint system has full rank on both maps (not coplanar: neither
    # parallel nor intersecting), sigma_min / ||J||_F > rank_min
    T = np.random.default_rng(seed).integers(0, k, (nsamp, 2))
    T = T[T[:, 0] != T[:, 1]]
    T = T[(_rank_ratio(dq, _frame_feet(dq, fq, cq, Lsq), T) > rank_min) & (_rank_ratio(dr, fn, T) > rank_min)]
    if len(T) == 0:
        return np.eye(3), np.zeros(3), 1.0, False

    # rotation hypotheses per sample: two sign families, Kabsch on (d1, d2) (family P) and on (d1, -d2) (family M)
    # -> (d1', d2'), each with its 180-deg twin about the reference lines' common normal (it maps each line onto itself,
    # reversed); then (t, s) for each.  A 2-line Sim(3) has exactly two solutions (a pose and its twin) in the family
    # whose relative sign fits, both families fit at 90 deg; the family is chosen by its better 2-line G(2,4) fit
    # (min over its twins; P on ties), not by sign(d1.d2), which is noise near 90 deg; the fit is measured in the reference
    # frame, as the scoring; (t, s) are solved there too (reference moments about c / L: the least-squares weighting is then
    # origin- and unit-free).  Non-positive-scale ones dropped (finite: guaranteed by the rank check); the s > 0 test matters
    # in the family choice: without it a negative-scale twin can make the wrong family look better (2026-12-16).
    D = dq[T]
    Rpp = _procrustes(D, dr[T])
    Rpm = _procrustes(D * np.array([1.0, -1.0])[None, :, None], dr[T])
    n = np.cross(dr[T[:, 0]], dr[T[:, 1]])
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    Fn = 2 * n[:, :, None] * n[:, None, :] - np.eye(3)
    R = np.concatenate([Rpp, Fn @ Rpp, Rpm, Fn @ Rpm])
    TT = np.concatenate([T, T, T, T])
    t, s = _solve_ts(dq[TT], mq[TT], dr[TT], np.cross(fn, dr)[TT], R)        # pose in the reference frame
    ok = s > 0                                                               # finite: guaranteed by the rank check
    cost = np.where(ok, _pair_cost(dq[TT], fq[TT], dr[TT], fn[TT], R, np.where(ok[:, None], t, 0.0),
                                   np.where(ok, s, 1.0)), np.inf).reshape(4, -1)
    fam_m = np.minimum(cost[2], cost[3]) < np.minimum(cost[0], cost[1])        # True -> family M
    ok &= np.concatenate([~fam_m, ~fam_m, fam_m, fam_m])
    R, t, s = R[ok], t[ok], s[ok]
    if len(R) == 0:
        return np.eye(3), np.zeros(3), 1.0, False

    #  4. most G(2,4) inliers wins, in the reference frame;  5. refit it on its inliers
    Yr = _basis(dr, fn)
    b = _best_hypothesis(R, t, s, dq, fq, Yr, proj_thresh)
    R, t, s = _refit(dq, fq, dr, fn, Yr, R[b], t[b], float(s[b]), proj_thresh, refit_iters)
    ok = certify and _certificate(dq, fq, dr, fn, Yr, R, t, s, proj_thresh) >= CERT_MIN
    return R, t * Ls + c, s * Ls, ok
