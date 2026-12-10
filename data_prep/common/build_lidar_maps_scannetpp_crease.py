#!/usr/bin/env python3
"""build_lidar_maps_scannetpp_crease.py — DENSE indoor LiDAR line maps.

WHY THIS REPLACES plane_int3d FOR SCANNET++: plane-plane intersection has a hard
ceiling -- a room contains ~20-47 planes, so it yields 26-73 lines (measured),
against 1524 for the depth maps. That starved the mono->LiDAR overlap to 0.8% of
query lines and made the cell unusable (1 of 14 pairs).

Faro meshes carry the structure directly as CREASE EDGES: mesh edges whose two
adjacent faces differ in normal by more than a dihedral threshold. There are
~222k of them per scene at ~6 mm each, so they are grown into long segments the
same way the KITTI LiDAR extractor grows LOAM curvature points -- PCA seed,
extension along the fitted direction, colinear merge.
"""
import argparse, glob, os, sys
from collections import defaultdict
import numpy as np
for _v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '2')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = f'{R}/evaluation/lidar_maps_scannetpp'


def crease_points(mesh, dihedral, voxel):
    """Mesh -> point cloud sampled along crease edges."""
    mesh.compute_triangle_normals()
    tn = np.asarray(mesh.triangle_normals); tr = np.asarray(mesh.triangles)
    V = np.asarray(mesh.vertices)
    adj = defaultdict(list)
    for i, t in enumerate(tr):
        for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
            adj[(min(a, b), max(a, b))].append(i)
    cth = np.cos(np.deg2rad(dihedral))
    keep = [(a, b) for (a, b), ts in adj.items()
            if len(ts) == 2 and abs(float(tn[ts[0]] @ tn[ts[1]])) < cth]
    if not keep:
        return np.zeros((0, 3))
    A = V[[k[0] for k in keep]]; B = V[[k[1] for k in keep]]
    return np.vstack([A, B, (A + B) / 2])


def grow(pts, seed_r, min_pts, linearity, perp_tol, grow_step, min_len, max_len):
    from scipy.spatial import cKDTree
    tree = cKDTree(pts)
    used = np.zeros(len(pts), bool)
    segs = []
    for seed in np.random.default_rng(0).permutation(len(pts)):
        if used[seed]:
            continue
        idx = [i for i in tree.query_ball_point(pts[seed], seed_r) if not used[i]]
        if len(idx) < min_pts:
            continue
        P = pts[idx]; c = P.mean(0)
        val, vec = np.linalg.eigh(np.cov((P - c).T))
        if val[2] < linearity * max(val[1], 1e-9):
            continue
        d = vec[:, 2]
        member = list(idx)
        t = (P - c) @ d
        lo, hi = t.min(), t.max()
        for _ in range(60):                       # extend along the direction
            grew = False
            for end, sgn in ((hi, 1.0), (lo, -1.0)):
                q = c + d * (end + sgn * grow_step * 0.5)
                cand = [i for i in tree.query_ball_point(q, grow_step) if not used[i]]
                cand = [i for i in cand
                        if np.linalg.norm(np.cross(pts[i] - c, d)) < perp_tol]
                new = [i for i in cand if i not in member]
                if new:
                    member.extend(new); grew = True
            if not grew:
                break
            P = pts[member]; c = P.mean(0)
            val, vec = np.linalg.eigh(np.cov((P - c).T)); d = vec[:, 2]
            t = (P - c) @ d; lo, hi = t.min(), t.max()
        if len(member) < min_pts or not (min_len < hi - lo < max_len):
            continue
        used[member] = True
        segs.append(np.r_[c + d * lo, c + d * hi])
    return np.array(segs, np.float32).reshape(-1, 6)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--scenes', default='')
    p.add_argument('--dihedral', type=float, default=35.0)
    p.add_argument('--voxel', type=float, default=0.03)
    p.add_argument('--seed-r', type=float, default=0.12)
    p.add_argument('--min-pts', type=int, default=12)
    p.add_argument('--linearity', type=float, default=3.0)
    p.add_argument('--perp-tol', type=float, default=0.04)
    p.add_argument('--grow-step', type=float, default=0.15)
    p.add_argument('--min-len', type=float, default=0.25)
    p.add_argument('--max-len', type=float, default=12.0)
    p.add_argument('--max-pts', type=int, default=250000)
    p.add_argument('--force', action='store_true')
    a = p.parse_args()
    import open3d as o3d
    scenes = a.scenes.split(',') if a.scenes else sorted(
        os.path.basename(d.rstrip('/')) for d in glob.glob('/mnt/crucial/scannetpp_seq/*/'))
    os.makedirs(OUT, exist_ok=True)
    for sc in scenes:
        out = f'{OUT}/{sc}__crease.npz'
        ply = f'/mnt/crucial/scannetpp/data/{sc}/scans/mesh_aligned_0.05.ply'
        if os.path.exists(out) and not a.force:
            print(f'  {sc}: exists', flush=True); continue
        if not os.path.exists(ply):
            print(f'  {sc}: no scan', flush=True); continue
        m = o3d.io.read_triangle_mesh(ply)
        P = crease_points(m, a.dihedral, a.voxel)
        if len(P) < 100:
            print(f'  {sc}: no crease edges', flush=True); continue
        pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P)).voxel_down_sample(a.voxel)
        P = np.asarray(pc.points)
        if len(P) > a.max_pts:
            P = P[np.random.default_rng(0).choice(len(P), a.max_pts, replace=False)]
        S = grow(P, a.seed_r, a.min_pts, a.linearity, a.perp_tol,
                 a.grow_step, a.min_len, a.max_len)
        ln = np.linalg.norm(S[:, 3:6] - S[:, :3], axis=1) if len(S) else np.zeros(1)
        np.savez_compressed(out, lines=S, support=np.ones(len(S), np.int32),
                            n_points=len(P), method='crease', scene=sc)
        print(f'  {sc:<12} {len(P):7d} crease pts -> {len(S):5d} lines  '
              f'med_len {np.median(ln):.2f} m', flush=True)


if __name__ == '__main__':
    main()
