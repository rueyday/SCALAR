"""
solver_modes.py — decoupled SIM(3) rotation-mode solver for line-cloud
registration in repetitive / Manhattan-world scenes.

Why
---
Max-inlier RANSAC (and even globally-optimal inlier maximization, e.g. the
BnB of Shin et al., arXiv:2507.17998) fails on repetitive indoor scenes: a
large cluster of wrong-but-mutually-consistent correspondences outvotes the
true pose. On 7-Scenes chess/seq01 an exhaustive search over ALL C(200,3)
minimal samples showed the GT-closest hypothesis ranked #285k of 1.3M by
inlier count. The scoring rule, not the hypothesis search, is what fails.

Structure (follows Shin et al.'s decomposition, extended to SIM(3))
-------------------------------------------------------------------
A. Rotation-mode enumeration: 2-pair direction Procrustes hypotheses from
   the matcher's candidate correspondences, scored by SIGN-INVARIANT
   direction consensus (scale/translation-free), greedily clustered into
   the top modes — this keeps the whole Manhattan flip family AND the true
   rotation (which typically has LOWER direction consensus than the flips).
B. Per-mode (t, s): exhaustive 2-pair minimal solves among direction-
   consistent candidates, constrained to a correspondence-free scale prior
   (reference/query cloud-extent ratio: within 0.76-1.05x of GT scale on
   all sequences checked), wide dedupe, then rescored by the segment score.
C. Guarded full-cloud line-ICP: NN association on the G(2,4) metric, then
   alternating direction-Procrustes / median-of-per-pair-scale /
   translation-LS (the joint moment LS lets rotation drift and has a
   systematic downward scale bias). Reverted if it degrades the segment
   score. Run twice: round 2 re-proposes (t, s) with the refined rotation.
D. Mode selection by SEGMENT-ENDPOINT score (metric, scale-sensitive),
   NOT candidate inlier count and NOT the G(2,4) infinite-line metric —
   the affine-Grassmannian embedding saturates position error and is
   nearly scale-blind (a half-scale pose scores ~like GT).
"""
import itertools

import numpy as np
from scipy.spatial import cKDTree

from lib.ransac_grassmannian import (plucker_to_g24_basis, solve_translation_scale,
                                     transform_lines)


def _rot_angle_deg(Ra, Rb):
    c = (np.trace(Ra @ Rb.T) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))))


def segments_to_plucker(p1, p2):
    d = p2 - p1
    d = d / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-12)
    m = np.cross((p1 + p2) * 0.5, d)
    return np.concatenate([m, d], axis=1).astype(np.float32)


def _rotation_hypotheses(d1, d2):
    """All 2-pair direction Procrustes rotations (4 relative sign combos),
    from candidate direction pairs d1, d2: (3, K). Returns (H, 3, 3)."""
    K = d1.shape[1]
    pairs = np.array(list(itertools.combinations(range(K), 2)), np.int32)
    Rs = []
    for sgn in [(1, 1), (1, -1), (-1, 1), (-1, -1)]:
        a1, b1 = d1[:, pairs[:, 0]] * sgn[0], d1[:, pairs[:, 1]] * sgn[1]
        a2, b2 = d2[:, pairs[:, 0]], d2[:, pairs[:, 1]]
        c1 = np.cross(a1.T, b1.T).T
        c2 = np.cross(a2.T, b2.T).T
        n1 = np.linalg.norm(c1, axis=0)
        ok = n1 > 0.1                              # skip near-parallel pairs
        H = (np.einsum('ip,jp->pij', a2, a1) +
             np.einsum('ip,jp->pij', b2, b1) +
             np.einsum('ip,jp->pij', c2 / (np.linalg.norm(c2, axis=0) + 1e-12),
                                     c1 / (n1 + 1e-12)))[ok]
        U, _, Vt = np.linalg.svd(H)
        R = np.matmul(U, Vt)
        bad = np.linalg.det(R) < 0
        if bad.any():
            U[bad, :, -1] *= -1
            R[bad] = np.matmul(U[bad], Vt[bad])
        Rs.append(R)
    return np.concatenate(Rs, axis=0)


def solve_two_stage(pl_q, pl_r, eps_rot_deg=10.0, eps_cand_deg=25.0,
                    g24_thresh=0.2, max_combos=8000, seed=0):
    """Plain decoupled two-stage solver (ablation, no modes / segments / ICP):

    Stage 1: rotation by MAX sign-invariant direction consensus over all
             2-pair Procrustes hypotheses, then Procrustes refit on its
             direction inliers.
    Stage 2: (t, s) 2-pair RANSAC among direction-consistent candidates,
             scored by G(2,4) inliers over all candidates, then linear LS
             refit of (t, s) on the winning inlier set (sign-aligned).

    Args:  pl_q, pl_r: (6, K) candidate Plücker pairs.
    Returns (s, R, t, n_inliers) or (None, None, None, 0).
    """
    d1, d2 = pl_q[3:], pl_r[3:]
    cos_eps = np.cos(np.deg2rad(eps_rot_deg))
    Rs = _rotation_hypotheses(d1, d2)
    dots = np.abs(np.einsum('hij,jk,ik->hk', Rs, d1, d2))
    R = Rs[np.argmax((dots > cos_eps).sum(axis=1))]
    for _ in range(3):                             # refit on direction inliers
        dr = ((R @ d1) * d2).sum(axis=0)
        m = np.abs(dr) > cos_eps
        if m.sum() < 2:
            break
        sgn = np.sign(dr[m])
        H = (d2[:, m] * sgn) @ d1[:, m].T
        U, _, Vt = np.linalg.svd(H)
        R = U @ np.diag([1., 1., float(np.linalg.det(U @ Vt))]) @ Vt

    cand = np.where(np.abs((R @ d1 * d2).sum(axis=0))
                    > np.cos(np.deg2rad(eps_cand_deg)))[0]
    if len(cand) < 2:
        return None, None, None, 0
    combos = list(itertools.combinations(cand, 2))
    if len(combos) > max_combos:
        sel = np.random.default_rng(seed).choice(len(combos), max_combos,
                                                 replace=False)
        combos = [combos[i] for i in sel]
    Q2b = plucker_to_g24_basis(pl_r)

    def _ic(t, s):
        Lq = transform_lines(pl_q, R, t, s)
        Q1 = plucker_to_g24_basis(Lq)
        _, sig, _ = np.linalg.svd(np.matmul(Q1.transpose(0, 2, 1), Q2b),
                                  full_matrices=False)
        mask = np.arccos(np.clip(sig, 0, 1))[:, 1] < g24_thresh
        return mask, int(mask.sum())

    best = (0, None, None, None)
    for (i, j) in combos:
        try:
            t, s = solve_translation_scale(pl_q[:, [i, j]], pl_r[:, [i, j]], R)
        except np.linalg.LinAlgError:
            continue
        if not np.isfinite(s) or s <= 0:
            continue
        mask, ic = _ic(t, s)
        if ic > best[0]:
            best = (ic, t, s, mask)
    if best[1] is None:
        return None, None, None, 0
    ic, t, s, mask = best
    if mask.sum() >= 3:                            # LS refit on inliers
        L1 = pl_q[:, mask].copy()
        L2 = pl_r[:, mask]
        sgn = np.sign(((R @ L1[3:]) * L2[3:]).sum(axis=0))
        sgn[sgn == 0] = 1.0
        L1 *= sgn[None, :]
        try:
            t2, s2 = solve_translation_scale(L1, L2, R)
            if np.isfinite(s2) and s2 > 0:
                _, ic2 = _ic(t2, s2)
                if ic2 >= ic:
                    t, s, ic = t2, s2, ic2
        except np.linalg.LinAlgError:
            pass
    return float(s), R, np.asarray(t).reshape(3), ic


class ModeSolver:
    """One instance per (query cloud, reference cloud) pair.

    Args:
        q_ends: (q1, q2) query segment endpoints, (Nq, 3) each — must stay
                row-aligned with the plucker arrays / candidate indices.
        r_ends: (r1, r2) reference segment endpoints, (Nr, 3) each.
    """

    def __init__(self, q_ends, r_ends,
                 n_modes=40, mode_sep_deg=15.0,
                 eps_rot_deg=10.0, eps_cand_deg=25.0,
                 g24_thresh=0.2, icp_gate=0.18,
                 scale_band=1.8, seg_tau=0.15, seg_ang_deg=20.0):
        self.q1, self.q2 = np.asarray(q_ends[0], float), np.asarray(q_ends[1], float)
        self.r1, self.r2 = np.asarray(r_ends[0], float), np.asarray(r_ends[1], float)
        self.p_q = segments_to_plucker(self.q1, self.q2)          # (Nq, 6)
        self.p_r = segments_to_plucker(self.r1, self.r2)          # (Nr, 6)
        self.n_modes, self.mode_sep = n_modes, np.deg2rad(mode_sep_deg)
        self.eps_rot, self.eps_cand = np.deg2rad(eps_rot_deg), np.deg2rad(eps_cand_deg)
        self.g24_thresh, self.icp_gate = g24_thresh, icp_gate
        self.seg_tau, self.seg_ang = seg_tau, seg_ang_deg

        # correspondence-free scale prior from cloud extent ratio
        def _spread(a, b):
            mid = (a + b) / 2
            c = np.median(mid, axis=0)
            return np.median(np.linalg.norm(mid - c, axis=1))
        self.s0 = _spread(self.r1, self.r2) / (_spread(self.q1, self.q2) + 1e-12)
        self.s_lo, self.s_hi = self.s0 / scale_band, self.s0 * scale_band

        # reference structures for verification
        self._Q_ref = plucker_to_g24_basis(self.p_r.T)            # (Nr, 4, 2)
        seg_dir = self.r2 - self.r1
        self._ref_len = np.linalg.norm(seg_dir, axis=1)
        self._ref_u = seg_dir / (self._ref_len[:, None] + 1e-12)
        self._ref_tree = cKDTree((self.r1 + self.r2) / 2)
        self._qs_idx = np.random.default_rng(3).choice(
            len(self.q1), min(150, len(self.q1)), replace=False)

    # ---------------- verification metrics --------------------------------
    def _nn_dist(self, R, t, s):
        """Per-query-line NN max principal angle to the reference cloud."""
        Lq = transform_lines(self.p_q.T, R, t, s)
        Qq = plucker_to_g24_basis(Lq)
        Nq = Qq.shape[0]
        best = np.full(Nq, np.inf)
        nn = np.zeros(Nq, np.int64)
        for lo in range(0, Nq, 64):
            M = np.einsum('bij,nik->bnjk', Qq[lo:lo + 64], self._Q_ref)
            a = (M ** 2).sum(axis=(-1, -2))
            det = M[..., 0, 0] * M[..., 1, 1] - M[..., 0, 1] * M[..., 1, 0]
            disc = np.sqrt(np.maximum(a ** 2 - 4 * det ** 2, 0.0))
            smin = np.sqrt(np.maximum((a - disc) / 2, 0.0))
            ang = np.arccos(np.clip(smin, 0, 1))
            best[lo:lo + 64] = ang.min(axis=1)
            nn[lo:lo + 64] = ang.argmin(axis=1)
        return best, nn

    @staticmethod
    def _pt_seg_dist(p, a, u, L):
        ap = p - a
        tp = np.clip((ap * u).sum(-1), 0.0, L)
        return np.linalg.norm(p - (a + tp[..., None] * u), axis=-1)

    def seg_score(self, R, t, s, tau=None, k=12, sub=False):
        """Length-weighted fraction of query segments whose BOTH endpoints
        lie within tau metres of a direction-consistent reference segment.
        Metric and scale-sensitive — this is the selection criterion."""
        tau = self.seg_tau if tau is None else tau
        qa, qb = ((self.q1[self._qs_idx], self.q2[self._qs_idx])
                  if sub else (self.q1, self.q2))
        if sub:
            k = 6
        a1 = (s * (R @ qa.T)).T + t
        a2 = (s * (R @ qb.T)).T + t
        qd = a2 - a1
        ql = np.linalg.norm(qd, axis=1)
        qu = qd / (ql[:, None] + 1e-12)
        _, nn = self._ref_tree.query((a1 + a2) / 2, k=k)
        ca, cu, cL = self.r1[nn], self._ref_u[nn], self._ref_len[nn]
        d = np.maximum(self._pt_seg_dist(a1[:, None, :], ca, cu, cL),
                       self._pt_seg_dist(a2[:, None, :], ca, cu, cL))
        ok = np.abs((qu[:, None, :] * cu).sum(-1)) > np.cos(np.deg2rad(self.seg_ang))
        inl = ((d < tau) & ok).any(axis=1)
        return float((ql * inl).sum() / (ql.sum() + 1e-9))

    def _select_score(self, R, t, s):
        return self.seg_score(R, t, s, tau=0.10) + self.seg_score(R, t, s, tau=0.15)

    # ---------------- stage A: rotation modes -----------------------------
    def _rotation_modes(self, d1, d2):
        Rs = _rotation_hypotheses(d1, d2)
        dots = np.abs(np.einsum('hij,jk,ik->hk', Rs, d1, d2))
        dir_ic = (dots > np.cos(self.eps_rot)).sum(axis=1)
        modes = []
        for h in np.argsort(-dir_ic):
            if all(_rot_angle_deg(Rs[h], Rm) > np.degrees(self.mode_sep)
                   for Rm in modes):
                modes.append(Rs[h])
                if len(modes) >= self.n_modes:
                    break
        return modes

    # ---------------- stage B: per-mode (t, s) ----------------------------
    def _solve_ts(self, R, pl_q, pl_r, n_keep=15, max_combos=8000):
        dots = np.abs((R @ pl_q[3:] * pl_r[3:]).sum(axis=0))
        cand = np.where(dots > np.cos(self.eps_cand))[0]
        if len(cand) < 2:
            return None
        combos = list(itertools.combinations(cand, 2))
        if len(combos) > max_combos:
            sel = np.random.default_rng(0).choice(len(combos), max_combos,
                                                  replace=False)
            combos = [combos[i] for i in sel]
        L2b = self._g24_cand                                   # (K, 4, 2)
        scored = []
        for (i, j) in combos:
            idx = [i, j]
            try:
                t, s = solve_translation_scale(pl_q[:, idx], pl_r[:, idx], R)
            except np.linalg.LinAlgError:
                continue
            if not np.isfinite(s) or not (self.s_lo < s < self.s_hi):
                continue
            Lq = transform_lines(pl_q, R, t, s)
            Q1 = plucker_to_g24_basis(Lq)
            _, sig, _ = np.linalg.svd(np.matmul(Q1.transpose(0, 2, 1), L2b),
                                      full_matrices=False)
            ic = int((np.arccos(np.clip(sig, 0, 1))[:, 1] < self.g24_thresh).sum())
            scored.append((ic, t, s))
        if not scored:
            return None
        scored.sort(key=lambda x: -x[0])
        # WIDE dedupe: the correct proposal often has tiny inlier count and
        # must survive to the segment rescore
        kept = []
        for ic, t, s in scored:
            if any(abs(s - s_) / s_ < 0.05 and np.linalg.norm(t - t_) < 0.15
                   for _, t_, s_ in kept):
                continue
            kept.append((ic, t, s))
            if len(kept) >= 250:
                break
        kept.sort(key=lambda x: -self.seg_score(R, x[1], x[2], sub=True))
        best = max(kept[:n_keep], key=lambda x: self.seg_score(R, x[1], x[2]))
        return best[1], best[2]

    # ---------------- stage C: guarded full-cloud line-ICP ----------------
    def _icp(self, R, t, s, n_iter=12):
        for _ in range(n_iter):
            best, nn = self._nn_dist(R, t, s)
            m = best < self.icp_gate
            if m.sum() < 6:
                break
            d1a = self.p_q[m, 3:].T
            L2 = self.p_r[nn[m]].T
            sgn = np.sign(((R @ d1a) * L2[3:]).sum(axis=0))
            sgn[sgn == 0] = 1.0
            H = (L2[3:] * sgn) @ d1a.T
            U, _, Vt = np.linalg.svd(H)
            R2 = U @ np.diag([1., 1., float(np.linalg.det(U @ Vt))]) @ Vt
            m1 = self.p_q[m, :3].T * sgn[None, :]
            m2 = L2[:3]
            Rd1 = R2 @ (d1a * sgn[None, :])
            Rm1 = R2 @ m1
            t2, s2 = t, s
            for _ in range(2):                    # inner (s, t) alternation
                txd = np.cross(np.broadcast_to(t2, (Rd1.shape[1], 3)), Rd1.T).T
                num = ((m2 - txd) * Rm1).sum(axis=0)
                den = (m1 ** 2).sum(axis=0)
                ok = den > 1e-8
                if ok.sum() < 4:
                    break
                s2 = float(np.clip(np.median(num[ok] / den[ok]),
                                   self.s_lo, self.s_hi))
                rhs = (m2 - s2 * Rm1).T
                n = Rd1.shape[1]
                A = np.zeros((n, 3, 3))
                x, y, z = Rd1[0], Rd1[1], Rd1[2]
                A[:, 0, 1], A[:, 0, 2] = z, -y     # -skew(Rd1_i)
                A[:, 1, 0], A[:, 1, 2] = -z, x
                A[:, 2, 0], A[:, 2, 1] = y, -x
                t2, *_ = np.linalg.lstsq(A.reshape(-1, 3), rhs.reshape(-1),
                                         rcond=None)
            done = (_rot_angle_deg(R2, R) < 0.02 and abs(s2 - s) / s < 1e-3
                    and np.linalg.norm(t2 - t) < 1e-3)
            R, t, s = R2, t2, s2
            if done:
                break
        return R, t, s

    def _refine_mode(self, Rm, pl_q, pl_r):
        out = self._solve_ts(Rm, pl_q, pl_r)
        if out is None:
            return None
        t_m, s_m = out
        Ri, ti, si = self._icp(Rm, t_m, s_m)
        if self.seg_score(Ri, ti, si) < self.seg_score(Rm, t_m, s_m):
            Ri, ti, si = Rm, t_m, s_m            # ICP made it worse -> revert
        return Ri, ti, si

    # ---------------- entry point ------------------------------------------
    def solve(self, i_qry, i_ref):
        """Register query onto reference given candidate correspondences
        (indices into the endpoint arrays). Returns (s, R, t, score) with
        score = seg10 + seg15 of the winning pose, or (None,)*4."""
        pl_q = self.p_q[i_qry].T.astype(float)    # (6, K)
        pl_r = self.p_r[i_ref].T.astype(float)
        self._g24_cand = plucker_to_g24_basis(pl_r)
        best = (None, None, None, -1.0)
        for Rm in self._rotation_modes(pl_q[3:], pl_r[3:]):
            r1out = self._refine_mode(Rm, pl_q, pl_r)
            if r1out is None:
                continue
            Ri, ti, si = r1out
            r2out = self._refine_mode(Ri, pl_q, pl_r)   # round 2: better R
            if r2out is not None and \
               self.seg_score(*r2out) >= self.seg_score(Ri, ti, si):
                Ri, ti, si = r2out
            sc = self._select_score(Ri, ti, si)
            if sc > best[3]:
                best = (si, Ri, ti, sc)
        s, R, t, sc = best
        return (s, R, np.asarray(t).reshape(3), sc) if s is not None \
            else (None, None, None, -1.0)
