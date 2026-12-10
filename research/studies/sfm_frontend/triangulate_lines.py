"""Multi-view line triangulation from KNOWN camera poses (a LIMAP-lite front-end).

    python research/studies/sfm_frontend/triangulate_lines.py <seq dir> <poses_tum.txt> <out.npz> [--detector lsd]

Used with SfM poses (research/studies/sfm_frontend/sfm_poses.py) as the alternative to
Structure-PLP-SLAM's online line mapping.  The poses' frame and scale are the
SfM's own (arbitrary), so the output map needs the same GT Sim(3) alignment as a
SLAM map -- nothing here uses ground truth.

  1. detect 2D segments in every posed image (>= --min_px px);
  2. for each segment in view i and each neighbour j in a +-W window: candidates
     are segments of j that the two EPIPOLAR lines of i's endpoints cut with
     >= 50% overlap, not near-parallel to the epipolar direction (> 8 deg);
  3. each candidate is triangulated (back-projected endpoints of i intersected
     with j's line plane) and VERIFIED in the other window views: a detected
     segment within 3 deg / 2.5 px / 30% overlap of its projection counts as
     support; the candidate with most support wins, >= --min_support required
     (so every kept line is seen in >= 3 views);
  4. duplicates across reference views are merged (direction < 2 deg, perpendicular
     offset < 0.4% of the scene radius, overlapping or gap < 1% radius) and the
     merged EXTENT is the union of member extents along the cluster's fitted
     line -- extent fusion, which SPLP lacks (its endpoints come from one view).
     Clusters with < 2 member triangulations are dropped.
Writes lines (n,6) in the SfM world frame + per-line support counts.
"""
import argparse
import os

import cv2
import numpy as np
from scipy.spatial.transform import Rotation


def read_poses(path):
    rows = np.loadtxt(path, comments="#").reshape(-1, 8)
    out = {}
    for r in rows:
        T = np.eye(4)
        T[:3, :3] = Rotation.from_quat(r[4:8]).as_matrix()
        T[:3, 3] = r[1:4]
        out[round(r[0], 6)] = T
    return out


def detector(name):
    """LSD only (pytlsd).  DeepLSD was compared on Hubble A (2026-10-10) and lost on every column
    (11,529 vs 16,048 lines, 61% vs 65% on the mesh, 1,629 vs 2,609 GT corr), so it was removed."""
    if name == "lsd":
        import pytlsd

        def f(gray):
            s = pytlsd.lsd(gray.astype(np.float64))
            return s[:, :4] if len(s) else np.zeros((0, 4))
        return f
    raise ValueError(name)


def hom(p):
    return np.c_[p, np.ones(len(p))]


def seg_lines(S):
    return np.cross(hom(S[:, :2]), hom(S[:, 2:4]))


def project(K, Tcw, X):
    Pc = X @ Tcw[:3, :3].T + Tcw[:3, 3]
    uv = Pc[:, :2] / Pc[:, 2:3] * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]
    return uv, Pc[:, 2]


def support(K, Tcw, X1, X2, S, ang=3.0, px=2.5, ov=0.3):
    """For each hypothesis (X1[n], X2[n]), does a detected segment in S agree?"""
    if len(S) == 0:
        return np.zeros(len(X1), bool)
    a, za = project(K, Tcw, X1)
    b, zb = project(K, Tcw, X2)
    ok = (za > 0) & (zb > 0)
    d = b - a
    ln = np.linalg.norm(d, axis=1) + 1e-9
    u = d / ln[:, None]
    sd = S[:, 2:4] - S[:, :2]
    sl = np.linalg.norm(sd, axis=1) + 1e-9
    su = sd / sl[:, None]
    cosang = np.abs(u @ su.T) > np.cos(np.deg2rad(ang))
    nrm = np.c_[-u[:, 1], u[:, 0]]
    D1 = S[None, :, :2] - a[:, None, :]                      # (n, m, 2)
    D2 = S[None, :, 2:4] - a[:, None, :]
    p1 = np.abs(np.einsum("nj,nmj->nm", nrm, D1))
    p2 = np.abs(np.einsum("nj,nmj->nm", nrm, D2))
    t1 = np.einsum("nj,nmj->nm", u, D1)
    t2 = np.einsum("nj,nmj->nm", u, D2)
    lo, hi = np.minimum(t1, t2), np.maximum(t1, t2)
    over = np.minimum(hi, ln[:, None]) - np.maximum(lo, 0)
    good = cosang & (p1 < px) & (p2 < px) & (over > ov * np.minimum(ln[:, None], sl[None, :]))
    return ok & good.any(1)


def triangulate_pair(K, Ti, Tj, Si, Sj, Fij, min_ov=0.5, min_epi_deg=8.0, max_cand=0):
    """-> (idx_i, idx_j, X1, X2) for all epipolar-consistent candidate pairs."""
    Kinv = np.linalg.inv(K)
    e1 = (Fij @ hom(Si[:, :2]).T).T                 # epipolar lines in j of i's endpoints
    e2 = (Fij @ hom(Si[:, 2:4]).T).T
    mj = seg_lines(Sj)
    x1 = np.cross(e1[:, None, :], mj[None])        # (ni, nj, 3)
    x2 = np.cross(e2[:, None, :], mj[None])
    with np.errstate(all="ignore"):
        x1 = x1[..., :2] / x1[..., 2:3]
        x2 = x2[..., :2] / x2[..., 2:3]
    dj = Sj[:, 2:4] - Sj[:, :2]
    lj = np.linalg.norm(dj, axis=1) + 1e-9
    uj = dj / lj[:, None]
    t1 = np.einsum("abj,bj->ab", x1 - Sj[None, :, :2], uj)
    t2 = np.einsum("abj,bj->ab", x2 - Sj[None, :, :2], uj)
    lo, hi = np.fmin(t1, t2), np.fmax(t1, t2)
    over = np.fmin(hi, lj[None]) - np.fmax(lo, 0)
    shorter = np.fmin(hi - lo, lj[None])
    en = e1[:, :2] / (np.linalg.norm(e1[:, :2], axis=1, keepdims=True) + 1e-12)   # epipolar normal
    par = np.abs(en @ np.c_[-uj[:, 1], uj[:, 0]].T)                             # |cos| between line normals
    ok = (over > min_ov * shorter) & (shorter > 0) & (par < np.cos(np.deg2rad(min_epi_deg)))
    if max_cand and ok.shape[1] > max_cand:                 # keep the best-overlapping candidates per segment
        r = np.where(ok, over / np.maximum(shorter, 1e-9), -1.0)
        kth = -np.partition(-r, max_cand - 1, axis=1)[:, max_cand - 1:max_cand]
        ok &= r >= kth
    ii, jj = np.nonzero(ok)
    if len(ii) == 0:
        return ii, jj, np.zeros((0, 3)), np.zeros((0, 3))
    # plane of segment j in world: pi = P_j^T m_j, P_j = K [R|t] (world->cam j)
    Tcw_j = np.linalg.inv(Tj)
    Pj = K @ Tcw_j[:3]
    pis = mj[jj] @ Pj                                  # (n, 4)
    Ci = Ti[:3, 3]
    def ray(p):
        d = (Ti[:3, :3] @ (Kinv @ hom(p).T)).T
        return d / np.linalg.norm(d, axis=1, keepdims=True)
    out = []
    keep = np.ones(len(ii), bool)
    for p in (Si[ii, :2], Si[ii, 2:4]):
        d = ray(p)
        den = np.einsum("nj,nj->n", pis[:, :3], d)
        lam = -(pis[:, :3] @ Ci + pis[:, 3]) / np.where(np.abs(den) < 1e-12, 1e-12, den)
        out.append(Ci + lam[:, None] * d)
        keep &= lam > 0
    return ii[keep], jj[keep], out[0][keep], out[1][keep]


def fundamental(K, Ti, Tj):
    T = np.linalg.inv(Tj) @ Ti                         # cam i -> cam j
    Rm, t = T[:3, :3], T[:3, 3]
    tx = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]])
    Kinv = np.linalg.inv(K)
    return Kinv.T @ tx @ Rm @ Kinv


def merge(L, radius):
    """Greedy collinear clustering with extent union."""
    if len(L) == 0:
        return L, np.zeros(0, int)
    d = L[:, 3:6] - L[:, :3]
    ln = np.linalg.norm(d, axis=1)
    u = d / ln[:, None]
    order = np.argsort(-ln)
    used = np.zeros(len(L), bool)
    out, cnt = [], []
    perp_tol, gap_tol = 0.004 * radius, 0.01 * radius
    for i in order:
        if used[i]:
            continue
        c = L[i, :3]
        cos = np.abs(u @ u[i])
        cand = np.nonzero(~used & (cos > np.cos(np.deg2rad(2.0))))[0]
        p1 = np.linalg.norm(np.cross(L[cand, :3] - c, u[i]), axis=1)
        p2 = np.linalg.norm(np.cross(L[cand, 3:6] - c, u[i]), axis=1)
        cand = cand[(p1 < perp_tol) & (p2 < perp_tol)]
        ta = (L[cand, :3] - c) @ u[i]
        tb = (L[cand, 3:6] - c) @ u[i]
        lo, hi = np.minimum(ta, tb), np.maximum(ta, tb)
        cand = cand[(hi > -gap_tol) & (lo < ln[i] + gap_tol)]
        used[cand] = True
        ta = (L[cand, :3] - c) @ u[i]
        tb = (L[cand, 3:6] - c) @ u[i]
        out.append(np.r_[c + u[i] * min(ta.min(), tb.min()), c + u[i] * max(ta.max(), tb.max())])
        cnt.append(len(cand))
    return np.array(out), np.array(cnt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("seq")
    ap.add_argument("poses")
    ap.add_argument("out")
    ap.add_argument("--detector", default="lsd")
    ap.add_argument("--window", type=int, default=6)
    ap.add_argument("--min_px", type=float, default=15.0)
    ap.add_argument("--min_support", type=int, default=1)
    ap.add_argument("--min_cluster", type=int, default=2)
    ap.add_argument("--max_cand", type=int, default=0,
                    help="cap epipolar candidates per segment (0 = off, as in the 2026-10-10 spacecraft batch)")
    ap.add_argument("--frame_stride", type=int, default=1, help="use every k-th posed frame")
    a = ap.parse_args()

    K = np.loadtxt(f"{a.seq}/K.txt")
    poses = read_poses(a.poses)
    rows = [l.split() for l in open(f"{a.seq}/rgb.txt") if l.strip() and not l.startswith("#")]
    frames = [(float(r[0]), r[1]) for r in rows if round(float(r[0]), 6) in poses][:: a.frame_stride]
    det = detector(a.detector)
    segs, T = [], []
    for ts, name in frames:
        g = cv2.imread(f"{a.seq}/{name}", cv2.IMREAD_GRAYSCALE)
        S = det(g)
        S = S[np.linalg.norm(S[:, 2:4] - S[:, :2], axis=1) >= a.min_px] if len(S) else S
        segs.append(S)
        T.append(poses[round(ts, 6)])
    C = np.array([t[:3, 3] for t in T])
    radius = float(np.median(np.linalg.norm(C - C.mean(0), axis=1)))     # scene scale proxy (SfM units)
    tri = []
    n = len(frames)
    for i in range(n):
        if len(segs[i]) == 0:
            continue
        best = {}
        win = [j for j in range(max(0, i - a.window), min(n, i + a.window + 1)) if j != i]
        for j in win:
            if len(segs[j]) == 0 or np.linalg.norm(C[i] - C[j]) < 0.01 * radius:
                continue
            ii, jj, X1, X2 = triangulate_pair(K, T[i], T[j], segs[i], segs[j], fundamental(K, T[i], T[j]),
                                              max_cand=a.max_cand)
            if len(ii) == 0:
                continue
            sup = np.zeros(len(ii), int)
            for k in win:
                if k == j:
                    continue
                sup += support(K, np.linalg.inv(T[k]), X1, X2, segs[k])
            for m in range(len(ii)):
                if sup[m] >= a.min_support and sup[m] > best.get(ii[m], (-1,))[0]:
                    best[ii[m]] = (sup[m], X1[m], X2[m])
        for v in best.values():
            tri.append(np.r_[v[1], v[2], v[0]])
    tri = np.array(tri).reshape(-1, 7)
    L, cnt = merge(tri[:, :6], radius)
    keep = cnt >= a.min_cluster
    np.savez_compressed(a.out, lines=L[keep], cluster_size=cnt[keep], n_triangulated=len(tri), n_frames=n,
                        detector=a.detector, radius=radius)
    print(f"{os.path.basename(a.seq)} {a.detector}: frames {n}, segs/frame {np.median([len(s) for s in segs]):.0f}, "
          f"triangulated {len(tri)}, merged {len(L)}, kept {keep.sum()}")


if __name__ == "__main__":
    main()
