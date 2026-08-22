"""
rotation_stage.py — direction-only global rotation candidate generation.
NO pose optimization: dense SO(3) grid + seed rotations + local GRID
refinement only.

Rationale (rotation study 2026-07-07, 33 seqs, synthetic-v3 candidates)
-----------------------------------------------------------------------
Max direction-consensus over matched pairs (Shin et al. arXiv:2507.17998
Eq. 8 — what a globally-optimal BnB would return) picks Manhattan flips:
14/33 top-1 <10°. No direction-only objective can rank the true rotation
first when the scene's direction populations are flip-symmetric — the
information is simply not in the directions. The correct output is a SMALL
CANDIDATE SET:

  top-1 accuracies (<10°):  maxdir 14/33 | corr 17/33 | probcorr 20/33
  GT within the union candidate set (<=24 rots): 30/33
  (median candidate err 2.5 deg, P90 8.4 deg, ~4 s/seq)

Objectives (both antipodally-symmetric Watson kernels, length-weighted):
  corr     — correspondence-FREE correlation of the two clouds' direction
             distributions: C(R) = sum_i w_i * KDE_ref(R d_i). The off-axis
             (non-Manhattan) population breaks most flip ties.
  probcorr — same correlation over the matcher's probability matrix
             (top-m reference pairs per query line as weights).

Misses (stairs/seq02+05, office/seq04) are degraded/extreme-scale mono maps.
Downstream: solve (t, s) per candidate and disambiguate with metric
(segment-endpoint) evidence — see solver_modes.py.
"""
import numpy as np
import torch
from scipy.spatial import cKDTree  # slow/offline variant only


def _rot_angle_deg(Ra, Rb):
    c = (np.trace(Ra @ Rb.T) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))))


# ---------- SO(3) sampling --------------------------------------------------
def super_fibonacci(n):
    """Uniform-ish SO(3) quaternion sampling (Alexa, CVPR 2022)."""
    phi = np.sqrt(2.0)
    psi = 1.533751168755204288118041
    s = np.arange(n, dtype=np.float64) + 0.5
    r = np.sqrt(s / n)
    R_ = np.sqrt(1.0 - s / n)
    alpha = 2 * np.pi * s / phi
    beta = 2 * np.pi * s / psi
    return np.stack([r * np.sin(alpha), r * np.cos(alpha),
                     R_ * np.sin(beta), R_ * np.cos(beta)], axis=1)


def quat_to_mat(q):
    x, y, z, w = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    R = np.empty((len(q), 3, 3))
    R[:, 0, 0] = 1 - 2 * (y * y + z * z)
    R[:, 0, 1] = 2 * (x * y - z * w)
    R[:, 0, 2] = 2 * (x * z + y * w)
    R[:, 1, 0] = 2 * (x * y + z * w)
    R[:, 1, 1] = 1 - 2 * (x * x + z * z)
    R[:, 1, 2] = 2 * (y * z - x * w)
    R[:, 2, 0] = 2 * (x * z - y * w)
    R[:, 2, 1] = 2 * (y * z + x * w)
    R[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def axis_angle_mats(deltas_deg):
    """Identity + small rotations about 13 axes for local grid refinement."""
    axes = []
    for a in ([1, 0, 0], [0, 1, 0], [0, 0, 1],
              [1, 1, 0], [1, -1, 0], [1, 0, 1], [1, 0, -1],
              [0, 1, 1], [0, 1, -1],
              [1, 1, 1], [1, 1, -1], [1, -1, 1], [-1, 1, 1]):
        v = np.asarray(a, float)
        axes.append(v / np.linalg.norm(v))
    mats = [np.eye(3)]
    for d in deltas_deg:
        ang = np.deg2rad(d)
        for ax in axes:
            for sgn in (1, -1):
                c, s = np.cos(sgn * ang), np.sin(sgn * ang)
                x, y, z = ax
                Kx = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
                mats.append(np.eye(3) + s * Kx + (1 - c) * (Kx @ Kx))
    return np.stack(mats)


# ---------- correlation objectives ------------------------------------------
class DirCorrelation:
    """Watson-kernel KDE of reference directions on a Fibonacci sphere grid;
    score(R) = weighted mean KDE at the rotated query directions."""

    def __init__(self, d_ref, w_ref, n_grid=4000, kappa=60.0):
        i = np.arange(n_grid) + 0.5
        phi = np.arccos(1 - 2 * i / n_grid)
        theta = np.pi * (1 + 5 ** 0.5) * i
        g = np.stack([np.cos(theta) * np.sin(phi),
                      np.sin(theta) * np.sin(phi), np.cos(phi)], axis=1)
        dots = np.abs(g @ d_ref)                         # (G, Nr)
        kde = (np.exp(kappa * (dots - 1.0)) * w_ref[None, :]).sum(axis=1)
        self.kde = kde / kde.max()
        self.tree = cKDTree(np.concatenate([g, -g]))     # antipodal lookup
        self.G = n_grid

    def score(self, Rs, d_q, w_q):
        H = len(Rs)
        out = np.empty(H)
        w = w_q / w_q.sum()
        chunk = max(1, int(2e6 // d_q.shape[1]))
        for lo in range(0, H, chunk):
            Rd = np.einsum('hij,jn->hni', Rs[lo:lo + chunk], d_q)
            _, idx = self.tree.query(Rd.reshape(-1, 3), workers=-1)
            out[lo:lo + chunk] = \
                self.kde[idx % self.G].reshape(len(Rd), -1) @ w
        return out


class PairCorrelation:
    """Probability-weighted direction correlation over matcher pairs."""

    def __init__(self, d_ref_paired, kappa=60.0):
        self.d_r = d_ref_paired                          # (3, M)
        self.kappa = kappa

    def score(self, Rs, d_q, w_q):
        dots = np.abs(np.einsum('hij,jn,in->hn', Rs, d_q, self.d_r))
        return (np.exp(self.kappa * (dots - 1.0)) * w_q[None]).sum(axis=1)


def global_rotation_search(scorer, d_q, w_q, seeds=None, n_grid_rot=30000,
                           n_peaks=8, peak_sep_deg=12.0):
    """Dense SO(3) grid + seeds -> distinct peaks -> local grid refinement
    of every peak. Pure search. Returns refined peaks sorted by score."""
    Rs = quat_to_mat(super_fibonacci(n_grid_rot))
    if seeds is not None and len(seeds):
        Rs = np.concatenate([Rs, seeds], axis=0)
    sc = scorer.score(Rs, d_q, w_q)
    peaks = []
    for h in np.argsort(-sc):
        if all(_rot_angle_deg(Rs[h], Rp) > peak_sep_deg for Rp in peaks):
            peaks.append(Rs[h])
            if len(peaks) >= n_peaks:
                break
    refined = []
    for Rp in peaks:
        R = Rp
        for deltas in ([4.0, 2.0], [1.0, 0.5], [0.25]):
            P = axis_angle_mats(deltas)
            cand = np.einsum('pij,jk->pik', P, R)
            R = cand[np.argmax(scorer.score(cand, d_q, w_q))]
        refined.append((R, float(scorer.score(R[None], d_q, w_q)[0])))
    refined.sort(key=lambda x: -x[1])
    return refined


# ---------- online (fast) variant -------------------------------------------
# Pure numpy, no scipy, no dense SO(3) grid: RANSAC-style 2-pair hypotheses
# scored against CLUSTERED direction populations with a hinge kernel.
def _fib_hemisphere(n):
    i = np.arange(2 * n) + 0.5
    phi = np.arccos(1 - 2 * i / (2 * n))
    theta = np.pi * (1 + 5 ** 0.5) * i
    g = np.stack([np.cos(theta) * np.sin(phi),
                  np.sin(theta) * np.sin(phi), np.cos(phi)], axis=1)
    return g[g[:, 2] >= 0]                            # ~n upper-hemisphere pts


def _cluster_dirs(d, w, n_bins=64):
    """Quantize antipodal directions into weighted bins. d: (3,N), w: (N,).
    Returns centers (3,C), weights (C,)."""
    g = _fib_hemisphere(n_bins)                       # (C~n_bins, 3)
    a = g @ d                                         # (C, N) signed dots
    bins = np.argmax(np.abs(a), axis=0)               # nearest bin per dir
    sgn = np.sign(a[bins, np.arange(d.shape[1])])
    sgn[sgn == 0] = 1.0
    C = len(g)
    sums = np.zeros((C, 3))
    ws = np.zeros(C)
    np.add.at(sums, bins, (d * (w * sgn)[None, :]).T)
    np.add.at(ws, bins, w)
    keep = ws > 0
    ctr = sums[keep]
    ctr /= (np.linalg.norm(ctr, axis=1, keepdims=True) + 1e-12)
    return ctr.T, ws[keep] / ws[keep].sum()


def _t_hinge_pop_score(Rs, dq, wq, dr, wr, cos_c):
    """Population correlation with hinge kernel (torch tensors, batched)."""
    Rd = torch.einsum('hij,jq->hiq', Rs, dq)                 # (H, 3, Cq)
    dots = torch.einsum('hiq,ir->hqr', Rd, dr).abs()         # (H, Cq, Cr)
    k = (dots - cos_c).clamp_min(0.0) / (1.0 - cos_c)
    return torch.einsum('hqr,q,r->h', k, wq, wr)


def _t_hinge_pair_score(Rs, dq, dr, w, cos_c):
    """Weighted matcher-pair correlation with hinge kernel (torch)."""
    dots = torch.einsum('hij,jm,im->hm', Rs, dq, dr).abs()   # (H, M)
    return ((dots - cos_c).clamp_min(0.0) / (1.0 - cos_c)) @ w


def _t_peaks_and_refine(Rs, sc, score_fn, n_peaks, dev, peak_sep_deg=12.0):
    """Vectorized peak extraction + local grid refinement (torch)."""
    cos_sep = float(np.cos(np.deg2rad(peak_sep_deg)))
    alive = torch.ones(len(Rs), dtype=torch.bool, device=dev)
    peaks = []
    for _ in range(n_peaks):
        if not alive.any():
            break
        idx = torch.where(alive)[0]
        h = idx[sc[idx].argmax()]
        Rp = Rs[h]
        peaks.append(Rp)
        # suppress everything within peak_sep of the new peak:
        # angle(Ra, Rb) < sep  <=>  (trace(Ra^T Rb) - 1) / 2 > cos(sep)
        tr = torch.einsum('hij,ij->h', Rs, Rp)
        alive &= (tr - 1.0) / 2.0 <= cos_sep
    global _P1_CACHE, _P2_CACHE
    try:
        P1, P2 = _P1_CACHE.to(dev), _P2_CACHE.to(dev)
    except NameError:
        P1 = torch.from_numpy(axis_angle_mats([3.0, 1.5])).float()
        P2 = torch.from_numpy(axis_angle_mats([0.75])).float()
        _P1_CACHE, _P2_CACHE = P1, P2
        P1, P2 = P1.to(dev), P2.to(dev)
    if not peaks:
        return []
    # refine ALL peaks together: one scoring pass per round instead of
    # per-peak kernel-launch loops (identical argmax per peak)
    R = torch.stack(peaks)                                   # (M, 3, 3)
    M = len(R)
    for P in (P1, P2):
        p = len(P)
        cand = torch.einsum('pij,mjk->mpik', P, R)           # (M, p, 3, 3)
        sc_r = score_fn(cand.reshape(-1, 3, 3)).view(M, p)
        R = cand[torch.arange(M, device=dev), sc_r.argmax(1)]
    fin = score_fn(R).cpu().numpy()
    refined = [(R[m], float(fin[m])) for m in range(M)]
    refined.sort(key=lambda x: -x[1])
    return refined


def rotation_candidates_fast(d_q, w_q, d_r, w_r,
                             pair_dq=None, pair_dr=None, pair_w=None,
                             cand_dq=None, cand_dr=None,
                             n_hyp=24000, n_grid=16000, n_peaks=12,
                             kernel_deg=8.0, dedup_deg=5.0,
                             q_bins=192, r_bins=384,
                             seed=0, device=None):
    """Online rotation candidate set: same objectives as rotation_candidates
    but RANSAC-sampled 2-pair hypotheses + fine-binned hinge-kernel scoring
    on the GPU (torch; numpy in/out, no scipy). ~40-120 ms on GPU.

    cand_dq, cand_dr: (3, K) matched candidate directions for hypothesis
        sampling (e.g. the network top-200). Defaults to pair_dq/pair_dr.
    """
    dev = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    rng = np.random.default_rng(seed)
    hq = cand_dq if cand_dq is not None else pair_dq
    hr = cand_dr if cand_dr is not None else pair_dr
    cos_c = float(np.cos(np.deg2rad(kernel_deg)))
    f32 = lambda a: torch.as_tensor(np.ascontiguousarray(a),
                                    dtype=torch.float32, device=dev)

    # hypotheses: sampled 2-pair Procrustes, 4 sign combos, batched on GPU
    K = hq.shape[1]
    n_pairs = max(1, n_hyp // 4)
    i = rng.integers(0, K, n_pairs)
    j = rng.integers(0, K, n_pairs)
    i, j = i[i != j], j[i != j]
    tq, tr = f32(hq), f32(hr)
    a1 = torch.cat([tq[:, i], tq[:, i], -tq[:, i], -tq[:, i]], dim=1)
    b1 = torch.cat([tq[:, j], -tq[:, j], tq[:, j], -tq[:, j]], dim=1)
    a2 = tr[:, i].repeat(1, 4)
    b2 = tr[:, j].repeat(1, 4)
    c1 = torch.cross(a1, b1, dim=0)
    c2 = torch.cross(a2, b2, dim=0)
    n1 = c1.norm(dim=0)
    good = n1 > 0.1
    H = (torch.einsum('ip,jp->pij', a2, a1) +
         torch.einsum('ip,jp->pij', b2, b1) +
         torch.einsum('ip,jp->pij', c2 / (c2.norm(dim=0) + 1e-12),
                                    c1 / (n1 + 1e-12)))[good]
    U, _, Vt = torch.linalg.svd(H)
    R = U @ Vt
    bad = torch.linalg.det(R) < 0
    if bad.any():
        U = U.clone()
        U[bad, :, -1] *= -1
        R[bad] = U[bad] @ Vt[bad]
    Rs = [R]
    if n_grid > 0:                                    # small uniform insurance
        Rs.append(f32(quat_to_mat(super_fibonacci(n_grid))))
    Rs = torch.cat(Rs, dim=0)

    # fine-binned population scoring (binning stays cheap in numpy)
    cq, cwq = _cluster_dirs(d_q, w_q, n_bins=q_bins)
    cr, cwr = _cluster_dirs(d_r, w_r, n_bins=r_bins)
    cq, cwq, cr, cwr = f32(cq), f32(cwq), f32(cr), f32(cwr)

    def pop_fn(R_):
        out = torch.empty(len(R_), device=dev)
        for lo in range(0, len(R_), 8192):
            out[lo:lo + 8192] = _t_hinge_pop_score(
                R_[lo:lo + 8192], cq, cwq, cr, cwr, cos_c)
        return out

    out = []
    for R_, s in _t_peaks_and_refine(Rs, pop_fn(Rs), pop_fn, n_peaks, dev):
        out.append((R_.cpu().numpy().astype(float), 'corr', s))

    if pair_dq is not None:
        pdq, pdr = f32(pair_dq), f32(pair_dr)
        pw = f32(pair_w.clip(min=0))
        pw = pw / (pw.sum() + 1e-12)
        pair_fn = lambda R_: _t_hinge_pair_score(R_, pdq, pdr, pw, cos_c)
        for R_, s in _t_peaks_and_refine(Rs, pair_fn(Rs), pair_fn,
                                         n_peaks, dev):
            out.append((R_.cpu().numpy().astype(float), 'probcorr', s))

    dedup = []
    for R_, src, s in out:
        if all(_rot_angle_deg(R_, R0) > dedup_deg for R0, _, _ in dedup):
            dedup.append((R_, src, s))
    return dedup


def rotation_candidates(d_q, w_q, d_r, w_r,
                        pair_dq=None, pair_dr=None, pair_w=None,
                        seeds=None, n_peaks=8, dedup_deg=5.0):
    """Direction-only global rotation candidate set.

    Args:
        d_q, d_r:  (3, Nq)/(3, Nr) unit directions of the FULL clouds
        w_q, w_r:  (Nq,)/(Nr,) weights (segment lengths)
        pair_dq, pair_dr, pair_w: optional matcher pairs for the probcorr
            objective — (3, M), (3, M), (M,) (e.g. top-5 refs per query line)
        seeds:     optional (H, 3, 3) extra rotations (e.g. 2-pair Procrustes
                   hypotheses from matcher candidates)

    Returns:
        list of (R, source, score) — union of corr(kappa 60), corr(kappa 150)
        and probcorr peaks, deduplicated at dedup_deg, probcorr-first order.
        GT rotation is within <10 deg of the set on 30/33 benchmark seqs.
    """
    out = []
    if pair_dq is not None:
        pc = PairCorrelation(pair_dr)
        for R, s in global_rotation_search(pc, pair_dq, pair_w, seeds=seeds,
                                           n_grid_rot=15000, n_peaks=n_peaks):
            out.append((R, 'probcorr', s))
    for kappa, n_grid in ((60.0, 4000), (150.0, 8000)):
        dc = DirCorrelation(d_r, w_r, n_grid=n_grid, kappa=kappa)
        for R, s in global_rotation_search(dc, d_q, w_q, seeds=seeds,
                                           n_peaks=n_peaks):
            out.append((R, f'corr{int(kappa)}', s))
    dedup = []
    for R, src, s in out:
        if all(_rot_angle_deg(R, R0) > dedup_deg for R0, _, _ in dedup):
            dedup.append((R, src, s))
    return dedup
