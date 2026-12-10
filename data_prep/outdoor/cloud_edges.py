"""Edge points (and lines) from a large point cloud, processed in TILES.

Memory-bounded: the cloud is voxelised once, then normals / surface variation /
edges are computed per 15 m tile with a 1 m halo, so peak memory scales with
the tile, not the site (the untiled version was OOM-killed on an 8.8 M-voxel
Keble crop on 2026-10-09).

Edge types (all restricted to PLANAR neighbourhoods, surface variation < 0.02,
which is what keeps vegetation and gravel out):
  crease     two planar patches meet (neighbour normals differ > 35 deg)
  boundary   boundary of a planar patch (Open3D boundary detection)
  intensity  laser-intensity edge on a planar patch: tangent-plane gradient of
             intensity (LS over neighbours) above a percentile, thinned to local
             maxima.  A genuine LiDAR quantity (the KITTI LiDAR extractor also
             uses intensity gradients), unlike TLS colour, which comes from the
             scanner's camera and would make the reference partly photographic.
"""
import numpy as np


def voxelize(X, vals, v):
    k = np.floor(X / v).astype(np.int64)
    _, inv, cnt = np.unique(k, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    P = np.c_[tuple(np.bincount(inv, weights=X[:, j]) / cnt for j in range(3))]
    V = np.c_[tuple(np.bincount(inv, weights=c) / cnt for c in vals)] if vals else None
    return P, V


def _tile_edges(X, val, inner, voxel, radius, crease_deg, planar_thr, int_pct_thr, planar_r=None, k=16):
    import open3d as o3d
    from scipy.spatial import cKDTree
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(X))
    pc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=radius, max_nn=30))
    N = np.asarray(pc.normals)
    T = cKDTree(X)
    _, nb = T.query(X, k=k, distance_upper_bound=radius)
    nbv = nb < len(X)
    nbi = np.where(nbv, nb, 0)
    if planar_r is None:              # original: planarity over the same k neighbours within `radius`
        pv, pi = nbv, nbi
    else:                             # planarity over a SMALLER radius (12 nn): keeps frames/reveals next to corners
        _, pnb = T.query(X, k=12, distance_upper_bound=planar_r)
        pv = pnb < len(X); pi = np.where(pv, pnb, 0)
    Xn = np.where(pv[..., None], X[pi], X[:, None, :])
    Xc = Xn - Xn.mean(1, keepdims=True)
    ev = np.linalg.eigvalsh(np.einsum("nki,nkj->nij", Xc, Xc))
    planar = ev[:, 0] / np.maximum(ev.sum(1), 1e-12) < planar_thr
    pn = nbv & planar[nbi]
    cosang = np.abs(np.einsum("ij,ikj->ik", N, N[nbi]))
    crease = (((cosang < np.cos(np.deg2rad(crease_deg))) & pn).sum(1) >= 2) & (pn.sum(1) >= 6)
    tp = o3d.t.geometry.PointCloud(o3d.core.Tensor(X.astype(np.float32)))
    tp.point.normals = o3d.core.Tensor(N.astype(np.float32))
    _, bm = tp.compute_boundary_points(radius, 30 if planar_r is None else k, 90.0)
    boundary = bm.numpy().astype(bool) & planar
    gm = np.zeros(len(X))
    if val is not None:
        d = X[nbi] - X[:, None, :]
        d = d - np.einsum("nkj,nj->nk", d, N)[..., None] * N[:, None, :]
        dv = (val[nbi] - val[:, None]) * nbv
        A = np.einsum("nki,nkj->nij", d * nbv[..., None], d) + 1e-6 * np.eye(3)
        b = np.einsum("nki,nk->ni", d, dv)
        gm = np.linalg.norm(np.linalg.solve(A, b[..., None])[..., 0], axis=1)
        gm = np.where(planar, gm, 0.0)
    return dict(crease=crease[inner], boundary=boundary[inner], grad=gm[inner],
                gmax=np.where(nbv, gm[nbi], 0).max(1)[inner], planar=planar[inner])


def cloud_edges(P, intensity=None, voxel=0.05, radius=None, tile=15.0, halo=1.0,
                crease_deg=35.0, planar_thr=0.02, planar_r=None, k=16):
    """-> (voxel centres X, dict of per-voxel masks/arrays: crease, boundary, grad, gmax, planar).
    planar_r / k (2026-11-06): planarity over 12 nn within planar_r instead of the k nn within radius, k nn for the
    crease vote and the boundary test. Defaults = the original detector. planar_r=0.06, k=32 recovers window
    frames, reveals and door outlines on Spires facades (the original rejects points whose 15 cm neighbourhood
    straddles the corner they lie on: evaluation/spires_viz/facade_edge_sweep.png)."""
    radius = radius or 5 * voxel
    X, V = voxelize(P, [intensity] if intensity is not None else [], voxel)
    val = None
    if V is not None:
        lo, hi = np.percentile(V[:, 0], [1, 99])
        val = np.clip((V[:, 0] - lo) / (hi - lo + 1e-9), 0, 1)
    out = {k: np.zeros(len(X), bool) for k in ("crease", "boundary", "planar")}
    out["grad"] = np.zeros(len(X))
    out["gmax"] = np.zeros(len(X))
    t = np.floor(X[:, :2] / tile).astype(np.int64)
    for key in np.unique(t, axis=0):
        inner = np.all(t == key, axis=1)
        lo = key * tile - halo
        hi = (key + 1) * tile + halo
        sel = np.all((X[:, :2] >= lo) & (X[:, :2] < hi), axis=1)
        if inner.sum() < 50:
            continue
        r = _tile_edges(X[sel], val[sel] if val is not None else None, inner[sel], voxel, radius,
                        crease_deg, planar_thr, None, planar_r, k)
        idx = np.nonzero(inner)[0]
        for key_, v in r.items():
            out[key_][idx] = v
    return X, out


def edge_set(X, E, kinds=("crease",), int_pct=95.0):
    m = np.zeros(len(X), bool)
    for k in kinds:
        if k == "intensity":
            g = E["grad"]
            thr = np.percentile(g[E["planar"]], int_pct) if E["planar"].any() else np.inf
            m |= E["planar"] & (g > thr) & (g >= 0.95 * E["gmax"])
        else:
            m |= E[k]
    return X[m]


def grow_lines(pts, voxel=0.05, scale=1.0, min_len=0.5):
    import os
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), d) for d in ('data_prep/common',)]   # repo layout 2026-11-06
    from build_lidar_maps_scannetpp_crease import grow
    if len(pts) < 10:
        return np.zeros((0, 6), np.float32)
    q = np.unique(np.floor(pts / voxel).astype(np.int64), axis=0)
    return grow((q + 0.5) * voxel, seed_r=0.12 * scale, min_pts=8, linearity=3.0, perp_tol=0.04 * scale,
                grow_step=0.15 * scale, min_len=min_len, max_len=40.0)
