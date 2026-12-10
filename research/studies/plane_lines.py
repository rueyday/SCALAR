#!/usr/bin/env python3
"""plane_lines.py -- structural lines as PLANE INTERSECTIONS of a fused point
cloud / mesh (the same primitive as the Faro crease reference), instead of
dihedral creases of a noisy sensor surface.

Measured 2026-09-24: crease extraction on iSDF / TSDF surfaces of iPhone depth
gives 5-8% of lines within 5 cm of the laser mesh -- the dihedral test fires on
sensor-noise bumps. Planes average that noise out: fit large, well-supported
planes, then a line exists only where two non-parallel planes BOTH have inliers
along the same stretch.

    python research/studies/plane_lines.py /mnt/crucial/scannetpp_isdf/<scene>/tsdf_mesh_crop.ply \
        --out /mnt/crucial/scannetpp_isdf/<scene>/tsdf_planes_lines.npz
"""
import argparse, os, time
import numpy as np


def fit_planes(P, dist, min_pts, max_planes, connect=0.08, seed=0):
    """Sequential RANSAC planes (Open3D). Returns list of (n, d, inlier_idx)."""
    import open3d as o3d
    o3d.utility.random.seed(seed)
    rest = np.arange(len(P)); planes = []
    pc = o3d.geometry.PointCloud()
    while len(rest) > min_pts and len(planes) < max_planes:
        pc.points = o3d.utility.Vector3dVector(P[rest])
        model, inl = pc.segment_plane(distance_threshold=dist, ransac_n=3, num_iterations=800)
        inl = np.asarray(inl)
        if len(inl) < min_pts:
            break
        # RANSAC in clutter returns "planes" made of scattered points from many
        # objects. Keep only CONNECTED patches of the inlier set, refit each.
        lab = np.asarray(o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P[rest[inl]]))
                         .cluster_dbscan(eps=connect, min_points=8))
        used = []
        for c in np.unique(lab[lab >= 0]):
            m = inl[lab == c]
            if len(m) < min_pts:
                continue
            Q = P[rest[m]]; cen = Q.mean(0)
            w, v = np.linalg.eigh(np.cov((Q - cen).T)); n = v[:, 0]
            planes.append((n, -n @ cen, rest[m])); used.append(m)
        rest = np.delete(rest, inl)          # scattered inliers are consumed, not re-fit
    return planes


def plane_lines(P, planes, ang_min=30.0, r=0.06, gap=0.20, min_len=0.25, min_bin=3):
    """Lines = intersections of plane pairs, kept only along stretches where
    BOTH planes have points within r of the line; split at gaps > gap."""
    from scipy.spatial import cKDTree
    segs = []
    sin_min = np.sin(np.radians(ang_min))
    trees = [cKDTree(P[idx]) for _, _, idx in planes]
    for i in range(len(planes)):
        ni, di, ii = planes[i]
        for j in range(i + 1, len(planes)):
            nj, dj, ij = planes[j]
            d = np.cross(ni, nj); s = np.linalg.norm(d)
            if s < sin_min:
                continue
            d /= s
            # a point on both planes: solve [ni; nj; d] x = [-di; -dj; 0]
            A = np.stack([ni, nj, d]); x0 = np.linalg.solve(A, np.array([-di, -dj, 0.0]))
            # candidate support: points of each plane within r of the line
            sup = []
            for tr, idx in ((trees[i], ii), (trees[j], ij)):
                Q = P[idx]
                v = Q - x0; t = v @ d
                perp = np.linalg.norm(v - t[:, None] * d, axis=1)
                sup.append(np.sort(t[perp < r]))
            if min(len(sup[0]), len(sup[1])) < 5:
                continue
            # stretches covered by BOTH planes: bin the axis, keep bins hit by both
            lo = max(sup[0][0], sup[1][0]); hi = min(sup[0][-1], sup[1][-1])
            if hi - lo < min_len:
                continue
            step = gap / 2
            bins = np.arange(lo, hi + step, step)
            hit = np.ones(len(bins), bool)
            for s_ in sup:                       # each plane must have >= min_bin points per bin
                cnt = np.bincount(np.clip(np.searchsorted(bins, s_) - 1, 0, len(bins) - 1), minlength=len(bins))
                hit &= cnt >= min_bin
            # runs of consecutive hit bins (allow one missing bin = gap/2)
            k = 0
            while k < len(bins):
                if not hit[k]:
                    k += 1; continue
                e = k
                while e + 1 < len(bins) and (hit[e + 1] or (e + 2 < len(bins) and hit[e + 2])):
                    e += 1
                t0, t1 = bins[k], min(bins[e] + step, hi)
                if t1 - t0 >= min_len:
                    segs.append(np.r_[x0 + d * t0, x0 + d * t1])
                k = e + 1
    return np.array(segs, np.float32).reshape(-1, 6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('src', help='.ply mesh/point cloud or .npz with "points"')
    ap.add_argument('--out', required=True)
    ap.add_argument('--voxel', type=float, default=0.03)
    ap.add_argument('--dist', type=float, default=0.03, help='plane inlier distance (m)')
    ap.add_argument('--min-pts', type=int, default=400, help='at 3 cm voxels ~0.36 m^2')
    ap.add_argument('--max-planes', type=int, default=80)
    ap.add_argument('--ang-min', type=float, default=30.0)
    ap.add_argument('--r', type=float, default=0.06)
    ap.add_argument('--gap', type=float, default=0.20)
    ap.add_argument('--min-len', type=float, default=0.25)
    ap.add_argument('--min-bin', type=int, default=3, help='points per plane per gap/2 bin along the line')
    ap.add_argument('--connect', type=float, default=0.08, help='DBSCAN eps for connected plane patches (m)')
    a = ap.parse_args()
    import open3d as o3d
    if a.src.endswith('.npz'):
        P = np.load(a.src)['points']
    else:
        m = o3d.io.read_triangle_mesh(a.src)
        P = np.asarray(m.vertices) if len(m.vertices) else np.asarray(o3d.io.read_point_cloud(a.src).points)
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P)).voxel_down_sample(a.voxel)
    P = np.asarray(pc.points)
    t0 = time.time()
    planes = fit_planes(P, a.dist, a.min_pts, a.max_planes, a.connect)
    t1 = time.time()
    S = plane_lines(P, planes, a.ang_min, a.r, a.gap, a.min_len, a.min_bin)
    ln = np.linalg.norm(S[:, 3:] - S[:, :3], axis=1) if len(S) else np.zeros(1)
    np.savez_compressed(a.out, lines=S, n_points=len(P), n_planes=len(planes), method='plane_int',
                        plane_sizes=np.array([len(p[2]) for p in planes]))
    print(f'{os.path.basename(a.src)}: {len(P)} pts -> {len(planes)} planes ({t1 - t0:.1f} s, '
          f'{sum(len(p[2]) for p in planes) / len(P):.0%} of points) -> {len(S)} lines, med len {np.median(ln):.2f} m '
          f'({time.time() - t1:.1f} s)')


if __name__ == '__main__':
    main()
