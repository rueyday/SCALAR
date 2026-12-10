#!/usr/bin/env python3
"""PLANE-BASED 3D line extraction (Ruey 2026-11-27: "I don't like the render then segment ... prefer a more traditional
segmentation method"), after Lu, Liu, Zhou, Chen, Xu (2019) "Fast 3D Line Segment Detection From Unorganized Point Cloud"
(arXiv 1901.02532): planar region segmentation -> per plane, project its points into the plane, trace the region's
CONTOURS (outer boundary + holes) -> polygon simplification -> segments lifted back to 3D. Plane boundaries give both the
plane-plane creases and the free edges / object outlines (a table top's rim, a door frame, a monitor), which crease-only
detectors (cloud_edges) lack. Duplicates from the two planes of one crease are merged.

    python plane_lines.py --scenes s1,s2|@file --out DIR [--procs 6] [params]
Writes DIR/<scene>.npz {lines (N,6), n_planes, n_points, params}.
"""
import argparse, json, os, sys, time
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np
from multiprocessing import Pool
SCANNET = '/mnt/crucial/scannetpp/data'
P = dict(voxel=0.02, k=12, ang=10.0, dist=0.01, min_pts=150, planar_rms=0.01, px=0.02, close=1, eps=0.03,
         min_len=0.25, merge_ang=5.0, merge_dist=0.05)


def points(path, voxel):
    import open3d as o3d
    m = o3d.io.read_triangle_mesh(path); m.compute_triangle_normals()
    n = int(min(2.0e7, 3.0 * m.get_surface_area() / voxel ** 2))
    o3d.utility.random.seed(0)
    pc = m.sample_points_uniformly(n, use_triangle_normal=True).voxel_down_sample(voxel)
    return np.asarray(pc.points), np.asarray(pc.normals)


def segment_planes(X, N, p):
    """Union-find region growing on the kNN graph: an edge joins two points when their normals agree within `ang` and each
    lies within `dist` of the other's tangent plane (stops leakage across creases); components are then PCA-fitted and
    kept only if planar (rms <= planar_rms) with >= min_pts points."""
    from scipy.spatial import cKDTree
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    _, nb = cKDTree(X).query(X, p['k'] + 1)
    i = np.repeat(np.arange(len(X)), p['k']); j = nb[:, 1:].ravel()
    ok = j < len(X)
    i, j = i[ok], j[ok]
    d = X[j] - X[i]
    keep = (np.abs((N[i] * N[j]).sum(1)) > np.cos(np.radians(p['ang']))) & \
           (np.abs((N[i] * d).sum(1)) < p['dist']) & (np.abs((N[j] * d).sum(1)) < p['dist'])
    g = coo_matrix((np.ones(keep.sum()), (i[keep], j[keep])), shape=(len(X), len(X)))
    nc, lab = connected_components(g, directed=False)
    planes = []
    for c in np.flatnonzero(np.bincount(lab) >= p['min_pts']):
        idx = np.flatnonzero(lab == c); Y = X[idx]; mu = Y.mean(0)
        _, s, Vt = np.linalg.svd(Y - mu, full_matrices=False)
        if s[2] / np.sqrt(len(Y)) > p['planar_rms']:
            continue
        planes.append((mu, Vt, Y))
    return planes


def plane_contours(mu, Vt, Y, p):
    """Rasterize the plane's points in its own 2D frame, close small gaps, trace contours, simplify -> 3D segments."""
    import cv2
    uv = (Y - mu) @ Vt[:2].T
    lo = uv.min(0) - 3 * p['px']
    ij = np.floor((uv - lo) / p['px']).astype(int)
    H, W = ij.max(0) + 4
    img = np.zeros((W, H), np.uint8); img[ij[:, 1], ij[:, 0]] = 255
    if p['close']:
        k = np.ones((2 * p['close'] + 1,) * 2, np.uint8)
        img = cv2.morphologyEx(img, cv2.MORPH_CLOSE, k)
    cs, _ = cv2.findContours(img, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    segs = []
    for c in cs:
        if len(c) < 4:
            continue
        poly = cv2.approxPolyDP(c, p['eps'] / p['px'], True)[:, 0, :].astype(float)
        pts = (poly + 0.5) * p['px'] + lo                     # pixel centre -> plane coords
        for a, b in zip(pts, np.roll(pts, -1, 0)):
            if np.linalg.norm(b - a) >= p['min_len']:
                segs.append(np.r_[mu + a @ Vt[:2], mu + b @ Vt[:2]])
    return segs


def merge(S, p):
    """Collapse near-duplicates (the two planes of one crease each trace it): greedy, longest first; a segment is dropped
    when an already kept one is within merge_ang and both its endpoints are within merge_dist of the kept infinite line
    and it overlaps the kept segment by > 50% of its own length."""
    if not len(S):
        return S
    S = S[np.argsort(-np.linalg.norm(S[:, 3:] - S[:, :3], axis=1))]
    D = S[:, 3:] - S[:, :3]; Ln = np.linalg.norm(D, axis=1); U = D / Ln[:, None]
    from scipy.spatial import cKDTree
    tree = cKDTree((S[:, :3] + S[:, 3:]) / 2)
    keep = np.ones(len(S), bool); cosm = np.cos(np.radians(p['merge_ang']))
    for a in range(len(S)):
        if not keep[a]:
            continue
        for b in tree.query_ball_point((S[a, :3] + S[a, 3:]) / 2, Ln[a] / 2 + p['merge_dist']):
            if b <= a or not keep[b] or abs(U[a] @ U[b]) < cosm:
                continue
            ends = S[b].reshape(2, 3) - S[a, :3]
            perp = np.linalg.norm(ends - np.outer(ends @ U[a], U[a]), axis=1)
            if perp.max() > p['merge_dist']:
                continue
            t = np.sort(ends @ U[a]); ov = max(0.0, min(t[1], Ln[a]) - max(t[0], 0.0))
            if ov > 0.5 * Ln[b]:
                keep[b] = False
    return S[keep]


def one(t):
    sc, out, p = t
    dst = f'{out}/{sc}.npz'
    if os.path.exists(dst):
        return sc, 'skip'
    t0 = time.time()
    X, N = points(f'{SCANNET}/{sc}/scans/mesh_aligned_0.05.ply', p['voxel'])
    planes = segment_planes(X, N, p)
    S = [s for mu, Vt, Y in planes for s in plane_contours(mu, Vt, Y, p)]
    S = np.array(S).reshape(-1, 6); n_raw = len(S)
    S = merge(S, p)
    np.savez_compressed(dst, lines=S.astype(np.float32), n_planes=len(planes), n_points=len(X), n_raw=n_raw,
                        params=json.dumps(p))
    return sc, f'{len(X)} pts, {len(planes)} planes, {n_raw} -> {len(S)} lines, {time.time() - t0:.0f} s'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scenes', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--procs', type=int, default=6)
    for k, v in P.items():
        ap.add_argument(f'--{k}', type=type(v), default=v)
    a = ap.parse_args()
    p = {k: getattr(a, k) for k in P}
    sc = open(a.scenes[1:]).read().split() if a.scenes.startswith('@') else a.scenes.split(',')
    os.makedirs(a.out, exist_ok=True)
    with Pool(a.procs) as pool:
        for s, msg in pool.imap_unordered(one, [(s, a.out, p) for s in sc]):
            print(s, msg, flush=True)


if __name__ == '__main__':
    main()
