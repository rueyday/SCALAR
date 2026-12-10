"""GraffMatch lifted to Sim(3) by a scale VOTE (A4 baseline).

GraffMatch (Lusk, Parikh & How, RA-L 2022) is SE(3) only: its pairwise consistency test (their Eq. 8)
compares the affine-Grassmannian distance of two lines in one map with that of their partners in the
other, and that distance is not scale-invariant.  The extension here adds the one thing it lacks, a scale,
taken from the data and nothing else:

  1. putative associations = the matcher's top-K (as every SPN-fed baseline; their all-to-all hypothesis is
     intractable at thousands of lines);
  2. SCALE VOTE (pairwise consistency, PCM-style): every pair of associations whose inter-line ANGLE agrees in both maps (|theta_q - theta_r| <
     ang_deg; the angle is Sim(3)-invariant) votes  log s = log(delta_r / delta_q),  delta = the Euclidean
     line-line distance, which a similarity multiplies by exactly s.  The vote density (Gaussian kernel,
     bandwidth `bw` in log s) is mode-sought and its top `n_peaks` modes become scale hypotheses;
  3. for each hypothesis: scale the query by s and run GraffMatch unchanged -- Eq. 8 consistency with their
     per-pair shift (Prop. 1), rho scaling, eps 0.2 and weight exp(-c^2 / 2 sigma^2), sigma 0.05 -- then the
     densest consistent set by CLIPPER (their Eq. 9);
  4. the hypothesis whose consistent set is densest wins; (R, t, s) by their Eq. 10 lifted to Sim(3): rotation
     by SVD on the directions, then (t, s) by the linear moment least squares (scale is a 4th unknown).

Everything after the vote is their method as published, including the Prop. 1 shift as written.  No scale
range, prior or map-extent statistic is used.  rho is set per scene by their own rule (Sec. IV-B:
chosen so the relevant inter-landmark distances land in the linear regime, ~2 rho), from the REFERENCE map's
putative lines; the query is in reference units once scaled by the hypothesis.

CLIPPER: a numpy re-implementation of the published algorithm (Lusk, Fathian & How, ICRA 2021, Alg. 1:
projected gradient ascent on u^T M_d u over the unit sphere's positive orthant, M_d = M - d (1 - C), with
the penalty d raised until the support satisfies the constraints; omega = round(u^T M u) largest entries
selected).  The official C++ library (mit-acl/clipper) was not built here.

Lines are [m; d] (moment first), our convention: d' = R d, m' = s R m + t x d'.
"""
import numpy as np

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "solver"))
from solvers import solve_rotation_l2, solve_translation_scale  # noqa: E402


# ── pairwise line geometry ─────────────────────────────────────────────────────
def _unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def _dir_foot(P):
    d = _unit(P[:, 3:])
    return d, np.cross(d, P[:, :3])                      # foot point (closest point to the origin) = d x m


def _angle_dist(d, f, I, J):
    """Sign-free inter-line angle (rad) and Euclidean line-line distance for index pairs (I, J)."""
    di, dj, w = d[I], d[J], f[J] - f[I]
    cos = np.abs((di * dj).sum(1)).clip(0, 1)
    n = np.cross(di, dj)
    nn = np.linalg.norm(n, axis=1)
    par = nn < 1e-6
    dist = np.empty(len(I))
    dist[~par] = np.abs((w[~par] * n[~par]).sum(1)) / nn[~par]
    wp = w[par] - (w[par] * di[par]).sum(1, keepdims=True) * di[par]
    dist[par] = np.linalg.norm(wp, axis=1)
    return np.arccos(cos), dist


def _graff_dist(d, f, I, J, rho):
    """GraffMatch's d_Graff between lines I and J as they define it: Prop. 1 shift (both affine components
    translated by -b_I, b = the orthogonal displacement, i.e. the foot point), rho scaling, Eq. 4 embedding,
    principal angles.  Y_I = [[d_I, 0], [0, 1]], Y_J = [[d_J, b], [0, c]] with b = perp(f_J - f_I, d_J) / rho
    normalised, c = 1 / sqrt(1 + |b|^2); principal angles from the 2x2 Y_I^T Y_J = [[d_I.d_J, d_I.b], [0, c]]."""
    di, dj = d[I], d[J]
    w = f[J] - f[I]
    b = (w - (w * dj).sum(1, keepdims=True) * dj) / rho
    c = 1.0 / np.sqrt(1.0 + (b * b).sum(1))
    bh = b * c[:, None]
    a11, a12, a22 = (di * dj).sum(1), (di * bh).sum(1), c
    t = a11 ** 2 + a12 ** 2 + a22 ** 2                     # singular values of [[a11, a12], [0, a22]]
    det = np.abs(a11 * a22)
    disc = np.sqrt(np.maximum(t * t / 4 - det ** 2, 0))
    s1 = np.sqrt(np.maximum(t / 2 + disc, 0)).clip(0, 1)
    s2 = np.sqrt(np.maximum(t / 2 - disc, 0)).clip(0, 1)
    return np.sqrt(np.arccos(s1) ** 2 + np.arccos(s2) ** 2)


# ── CLIPPER (Lusk, Fathian & How, ICRA 2021), numpy ─────────────────────────────
def clipper(M, C, tol_u=1e-8, max_inner=200, max_outer=100, beta=0.25, step0=1.0, return_u=False):
    """Densest consistent subset.  M: (n, n) weighted affinity (diag 1), C: (n, n) bool constraint matrix
    (C_ij = False -> i and j may not both be selected).  Returns the selected indices and their density
    (and with return_u the final membership vector u, which ranks every association)."""
    n = len(M)
    if n == 0:
        return (np.zeros(0, int), 0.0) + ((np.zeros(0),) if return_u else ())
    w, V = np.linalg.eigh(M)                               # init: leading eigenvector, positive orthant
    u = np.abs(V[:, -1]) + 1e-12
    u /= np.linalg.norm(u)
    notC = (~C).astype(float)
    d = 0.0
    for _ in range(max_outer):
        Md = M - d * notC
        F = u @ Md @ u
        for _ in range(max_inner):                         # projected gradient ascent, backtracking step
            g = 2 * Md @ u
            step = step0
            while True:
                v = np.maximum(u + step * g, 0)
                nv = np.linalg.norm(v)
                v = v / nv if nv > 0 else u
                Fv = v @ Md @ v
                if Fv >= F or step < 1e-10:
                    break
                step *= beta
            done = np.linalg.norm(v - u) < tol_u
            u, F = v, Fv
            if done:
                break
        sup = u > 1e-8 * u.max()
        if not (notC[np.ix_(sup, sup)] > 0).any():         # support satisfies every constraint
            break
        d = max(2 * d, 1e-2) if d < 1e6 else d             # raise the penalty and re-solve
    omega = max(1, int(round(u @ M @ u)))
    sel = np.argsort(-u)[:omega]
    sub = M[np.ix_(sel, sel)]
    return (sel, float(sub.sum() / len(sel))) + ((u,) if return_u else ())


# ── the estimator ─────────────────────────────────────────────────────────────
def _scale_modes(logs, bw, n_peaks):
    """Top n_peaks modes of a Gaussian-kernel density over the log-scale votes (non-max suppressed at 2 bw)."""
    if len(logs) == 0:
        return np.zeros(0)
    grid = np.arange(logs.min() - 2 * bw, logs.max() + 2 * bw, bw / 4)
    hist, edges = np.histogram(logs, bins=np.r_[grid, grid[-1] + bw / 4])
    k = np.exp(-0.5 * (np.arange(-12, 13) / 4.0) ** 2)   # bandwidth bw on a bw/4 grid
    dens = np.convolve(hist, k, mode="same")
    peaks = []
    for i in np.argsort(-dens):
        if dens[i] <= 0 or len(peaks) == n_peaks:
            break
        x = grid[i] + bw / 8
        if all(abs(x - p) >= 2 * bw for p in peaks):
            peaks.append(x)
    return np.array(peaks)


def _sim3_from_set(Pq, Pr):
    """Their Eq. 10 lifted to Sim(3): rotation by SVD on directions (signs aligned under a seed rotation from
    the first two non-parallel associations, all four sign combinations tried), then (t, s) by linear least squares."""
    dq, dr = _unit(Pq[:, 3:]), _unit(Pr[:, 3:])
    best = None
    for j in range(1, len(dq)):
        if np.linalg.norm(np.cross(dq[0], dq[j])) > 0.2 and np.linalg.norm(np.cross(dr[0], dr[j])) > 0.2:
            for s0, sj in ((1, 1), (1, -1), (-1, 1), (-1, -1)):     # all four relative sign combinations
                R0 = solve_rotation_l2(np.c_[dq[0], dq[j]], np.c_[s0 * dr[0], sj * dr[j]])
                sc = np.abs(((dq @ R0.T) * dr).sum(1)).sum()
                if best is None or sc > best[0]:
                    best = (sc, R0)
            break
    if best is None:
        return None
    R = best[1]
    for _ in range(3):                                     # sign-align under the current R, re-solve
        sgn = np.sign(((dq @ R.T) * dr).sum(1))
        sgn[sgn == 0] = 1
        R = solve_rotation_l2(dq.T, (dr * sgn[:, None]).T)
    sgn = np.sign(((dq @ R.T) * dr).sum(1))
    sgn[sgn == 0] = 1
    t, s = solve_translation_scale(Pq.T, (Pr * sgn[:, None]).T, R)
    return R, t, s


def graffmatch_sim3(Pq, Pr, q, r, topk=300, ang_deg=5.0, bw=0.05, n_peaks=5, eps=0.2, sigma=0.05,
                    min_rel_dist=0.01, return_scores=False):
    """(R, t, s) mapping the query into the reference, or None.
    Pq, Pr: (Nq, 6), (Nr, 6) [m; d] lines; q, r: putative association indices sorted by matcher score.
    return_scores: return the winning hypothesis's CLIPPER membership u over the associations instead (zeros if
    none) -- the correspondence stage, ranked."""
    q, r = np.asarray(q[:topk]), np.asarray(r[:topk])
    n = len(q)
    if n < 3:
        return np.zeros(n) if return_scores else None
    dq, fq = _dir_foot(np.asarray(Pq, float)[q])
    dr, fr = _dir_foot(np.asarray(Pr, float)[r])
    I, J = np.triu_indices(n, 1)
    th_q, de_q = _angle_dist(dq, fq, I, J)
    th_r, de_r = _angle_dist(dr, fr, I, J)
    # 2. scale vote: angle-consistent pairs, both distances above a per-map degeneracy floor
    ok = ((np.abs(th_q - th_r) < np.radians(ang_deg)) & (de_q > min_rel_dist * np.median(de_q))
          & (de_r > min_rel_dist * np.median(de_r)))
    modes = _scale_modes(np.log(de_r[ok] / de_q[ok]), bw, n_peaks)
    rho = max(np.percentile(de_r, 95) / 2, 1e-9)           # their rule: relevant distances land at ~2 rho
    share = (q[I] == q[J]) | (r[I] == r[J])                # one-to-one: associations sharing a line conflict
    dg_r = _graff_dist(dr, fr, I, J, rho)
    best = None
    for ls in modes:
        s = np.exp(ls)
        dg_q = _graff_dist(dq, s * fq, I, J, rho)          # query scaled about its origin by the hypothesis
        c = np.abs(dg_q - dg_r)
        cons = (c < eps) & ~share
        M = np.eye(n)
        M[I[cons], J[cons]] = M[J[cons], I[cons]] = np.exp(-c[cons] ** 2 / (2 * sigma ** 2))
        C = M > 0
        sel, dens, u = clipper(M, C, return_u=True)
        if best is None or dens > best[0]:
            best = (dens, sel, s, u)
    if return_scores:
        return np.zeros(n) if best is None else best[3]
    if best is None or len(best[1]) < 2:
        return None
    sel = best[1]
    return _sim3_from_set(np.asarray(Pq, float)[q[sel]], np.asarray(Pr, float)[r[sel]])
