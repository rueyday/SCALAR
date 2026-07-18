#!/usr/bin/env python3
"""
generate_kitti_lidar_lines.py
=============================
Extract 3D line segments DIRECTLY from KITTI Velodyne scans (no depth-image
projection, no TSDF mesh) — LOAM-style:

  1. Per scan: recover the 64 laser rings from vertical angle, sort each ring
     by azimuth, compute LOAM curvature; keep high-curvature EDGE points
     (building corners, poles, curbs) with occlusion rejection + NMS.
  2. Transform edge points to the world frame with GT poses, accumulate over
     the sequence, voxel-downsample, and keep only voxels seen in >= 2
     different scans (kills moving objects + speckle).
  3. Grow 3D line segments through the edge cloud: PCA seed + iterative
     extension along the fitted direction (perpendicular gate), then
     colinear merge (reused from generate_kitti_mesh.py).
  4. Write the same msgpack landmark DB schema as the mesh generator.

Output: test_data/kitti/lidar_lines/<seq>_lidar.db

Usage:
  python tools/generate_kitti_lidar_lines.py --seqs 07 --stride 5
"""

import argparse
import sys
import time
from pathlib import Path

import msgpack
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from generate_kitti_mesh import (KITTI_ROOT, load_calib, load_poses,  # noqa: E402
                                 merge_colinear)

OUT_DIR = Path(__file__).resolve().parent.parent / "test_data" / "kitti" / "lidar_lines"

# Edge point extraction
RANGE_MIN, RANGE_MAX = 2.5, 45.0
CURV_WIN   = 5        # +/- neighbours for LOAM curvature
CURV_MIN   = 0.07     # curvature threshold (relative; v2: 0.10 -> 0.07,
                      # denser geometric edges for cross-modal overlap)
INT_GRAD_MIN = 0.15   # per-ring intensity gradient threshold (KITTI [0,1])
OCCL_GAP   = 0.4      # m — range jump that marks an occlusion edge
N_RINGS    = 64
ELE_MIN, ELE_MAX = -24.9, 2.1   # HDL-64E vertical FOV (deg)

# Accumulation / stability
VOXEL      = 0.15     # m
MIN_SCANS_PER_VOXEL = 2

# Line growing
SEED_R     = 0.6      # m — neighbourhood for PCA seed
LINEARITY  = 3.0      # lambda0 / lambda1 to accept a seed
PERP_TOL   = 0.20     # m — max perpendicular distance to the line
GROW_STEP  = 0.8      # m — extension query radius at segment ends
MIN_LEN    = 1.0      # m
MIN_PTS    = 8


def extract_edge_points(velo_path: Path) -> np.ndarray:
    """Edge points of one scan, in velodyne frame (N,3).

    Two detectors, union'd (v2, 2026-07-09):
      * LOAM curvature edges — geometric discontinuities (outlines, poles);
      * INTENSITY edges — strong per-ring intensity gradients on locally
        smooth surfaces (lane paint, curb paint, signage). These are the
        photometric structures a camera also sees; without them the
        cross-modal overlap with camera line maps was only 6-14%.
    """
    raw = np.fromfile(str(velo_path), dtype=np.float32).reshape(-1, 4)
    rng = np.linalg.norm(raw[:, :3], axis=1)
    ok = (rng > RANGE_MIN) & (rng < RANGE_MAX)
    pts, rng, inten = raw[ok, :3], rng[ok], raw[ok, 3]

    ele = np.rad2deg(np.arcsin(pts[:, 2] / rng))
    ring = ((ele - ELE_MIN) / (ELE_MAX - ELE_MIN) * (N_RINGS - 1) + 0.5).astype(int)
    ring = ring.clip(0, N_RINGS - 1)
    azi = np.arctan2(pts[:, 1], pts[:, 0])

    edges = []
    for r in range(N_RINGS):
        m = ring == r
        if m.sum() < 40:
            continue
        p = pts[m]
        rg = rng[m]
        it = inten[m]
        order = np.argsort(azi[m])
        p, rg, it = p[order], rg[order], it[order]
        n = len(p)

        # LOAM curvature: || sum of window diffs || / (2W * range)
        w = CURV_WIN
        csum = np.zeros((n, 3))
        for dj in range(1, w + 1):
            csum += (np.roll(p, dj, axis=0) - p) + (np.roll(p, -dj, axis=0) - p)
        curv = np.linalg.norm(csum, axis=1) / (2 * w * rg)
        curv[:w] = 0
        curv[-w:] = 0

        # occlusion rejection: farther side of a big range jump is unstable
        gap_prev = rg - np.roll(rg, 1)
        gap_next = rg - np.roll(rg, -1)
        occluded = (gap_prev > OCCL_GAP) | (gap_next > OCCL_GAP)

        cand = (curv > CURV_MIN) & ~occluded
        # NMS within the curvature window
        keep = cand.copy()
        ci = np.where(cand)[0]
        for i in ci:
            lo, hi = max(0, i - w), min(n, i + w + 1)
            if curv[i] < curv[lo:hi].max():
                keep[i] = False

        # intensity edges: gradient on locally SMOOTH range (painted flat
        # surfaces), so geometric and photometric detections don't alias
        igrad = np.abs(np.roll(it, -1) - np.roll(it, 1))
        igrad[:1] = igrad[-1:] = 0
        smooth = (np.abs(gap_prev) < 0.10) & (np.abs(gap_next) < 0.10)
        icand = smooth & (igrad > INT_GRAD_MIN) & (curv < CURV_MIN)
        ikeep = icand.copy()
        for i in np.where(icand)[0]:
            lo, hi = max(0, i - w), min(n, i + w + 1)
            if igrad[i] < igrad[lo:hi].max():
                ikeep[i] = False

        edges.append(p[keep | ikeep])

    if not edges:
        return np.zeros((0, 3), np.float32)
    return np.concatenate(edges).astype(np.float32)


def accumulate_edges(seq_dir: Path, poses, Tr, stride: int):
    """World-frame edge cloud with per-voxel distinct-scan counting."""
    velo_dir = seq_dir / "velodyne"
    files = sorted(velo_dir.glob("*.bin"))
    vox = {}   # voxel key -> [sum_xyz, n_pts, last_scan, n_scans]
    t0 = time.time()
    n_used = 0
    for si, f in enumerate(files[::stride]):
        fi = si * stride
        if fi >= len(poses):
            break
        e = extract_edge_points(f)
        if len(e) == 0:
            continue
        T = poses[fi] @ Tr           # velo -> cam0 -> world
        w = (T[:3, :3] @ e.T).T + T[:3, 3]
        keys = np.floor(w / VOXEL).astype(np.int64)
        for k, p in zip(map(tuple, keys), w):
            rec = vox.get(k)
            if rec is None:
                vox[k] = [p.copy(), 1, si, 1]
            else:
                rec[0] += p
                rec[1] += 1
                if rec[2] != si:
                    rec[2] = si
                    rec[3] += 1
        n_used += 1
    pts = np.array([r[0] / r[1] for r in vox.values()
                    if r[3] >= MIN_SCANS_PER_VOXEL], np.float64)
    print(f"    {n_used} scans, {len(vox):,} edge voxels, "
          f"{len(pts):,} stable ({time.time() - t0:.0f}s)", flush=True)
    return pts


def grow_lines(pts: np.ndarray) -> list[np.ndarray]:
    """Region-grow line segments through the edge cloud."""
    tree = cKDTree(pts)
    used = np.zeros(len(pts), bool)
    order = np.random.permutation(len(pts))
    segments = []

    for seed in order:
        if used[seed]:
            continue
        idx = tree.query_ball_point(pts[seed], SEED_R)
        idx = [i for i in idx if not used[i]]
        if len(idx) < MIN_PTS:
            continue
        P = pts[idx]
        c = P.mean(0)
        cov = np.cov((P - c).T)
        val, vec = np.linalg.eigh(cov)
        if val[2] < LINEARITY * max(val[1], 1e-9):
            continue
        d = vec[:, 2]

        # collect all points near the infinite line, extending outward
        members = set()
        frontier = [c.copy()]
        visited_q = set()
        while frontier:
            q = frontier.pop()
            qk = tuple(np.round(q / GROW_STEP).astype(int))
            if qk in visited_q:
                continue
            visited_q.add(qk)
            for i in tree.query_ball_point(q, GROW_STEP):
                if used[i] or i in members:
                    continue
                perp = np.linalg.norm(np.cross(pts[i] - c, d))
                if perp < PERP_TOL:
                    members.add(i)
            if members:
                t = np.array([np.dot(pts[i] - c, d) for i in members])
                lo_p = c + d * t.min()
                hi_p = c + d * t.max()
                for endpoint in (lo_p, hi_p):
                    ek = tuple(np.round(endpoint / GROW_STEP).astype(int))
                    if ek not in visited_q:
                        frontier.append(endpoint)

        if len(members) < MIN_PTS:
            continue
        M = pts[list(members)]
        # refit direction on members
        c2 = M.mean(0)
        val2, vec2 = np.linalg.eigh(np.cov((M - c2).T))
        d2 = vec2[:, 2]
        t = (M - c2) @ d2
        length = t.max() - t.min()
        if length < MIN_LEN:
            continue
        perp2 = np.linalg.norm(np.cross(M - c2, d2), axis=1)
        if np.median(perp2) > PERP_TOL:
            continue
        for i in members:
            used[i] = True
        segments.append(np.stack([c2 + d2 * t.min(), c2 + d2 * t.max()]))

    return segments


# ── wall-plane corner lines (v3, 2026-07-12) ────────────────────────────────
# The LOAM/intensity edges live below the HDL-64's +2 deg horizon (~2.5 m),
# while camera lines sit on upper facades — only ~18% cross-modal overlap.
# Building walls, however, are visible to BOTH: the LiDAR sees their bottom
# metres (enough to fit the vertical plane), the camera sees their full
# height. Wall-plane INTERSECTIONS are vertical corner lines shared by both
# maps as INFINITE lines (endpoint-free pipeline), and verticals are exactly
# the structure that pins translation along a street.

WALL_VOXEL = 0.25      # m — accumulation voxel for the full cloud
WALL_BEV = 0.25        # m — bird's-eye-view cell
WALL_MIN_HBINS = 3     # distinct 0.4 m height bins for a wall cell
WALL_MIN_HSPAN = 1.2   # m — vertical spread for a wall cell
WALL_INLIER = 0.30     # m — BEV RANSAC inlier distance
WALL_MIN_SPAN = 5.0    # m — min wall length in BEV
WALL_MIN_CELLS = 30
CORNER_ANG = (35.0, 145.0)   # deg — wall pair angle for a corner
CORNER_NEAR = 2.0      # m — both walls must have cells this close
CORNER_MIN_H = 1.2     # m — min observed vertical extent of the corner


def accumulate_full(seq_dir: Path, poses, Tr, stride: int, sub: int = 6):
    """Stable full point cloud (every sub-th point), world frame."""
    velo_dir = seq_dir / "velodyne"
    files = sorted(velo_dir.glob("*.bin"))
    vox = {}
    n_used = 0
    for si, f in enumerate(files[::stride]):
        fi = si * stride
        if fi >= len(poses):
            break
        raw = np.fromfile(str(f), dtype=np.float32).reshape(-1, 4)[::sub, :3]
        rng = np.linalg.norm(raw, axis=1)
        pts = raw[(rng > RANGE_MIN) & (rng < RANGE_MAX)]
        T = poses[fi] @ Tr
        w = (T[:3, :3] @ pts.T).T + T[:3, 3]
        keys = np.floor(w / WALL_VOXEL).astype(np.int64)
        for k, p in zip(map(tuple, keys), w):
            rec = vox.get(k)
            if rec is None:
                vox[k] = [p.copy(), 1, si, 1]
            else:
                rec[0] += p
                rec[1] += 1
                if rec[2] != si:
                    rec[2] = si
                    rec[3] += 1
        n_used += 1
    return np.array([r[0] / r[1] for r in vox.values()
                     if r[3] >= MIN_SCANS_PER_VOXEL], np.float64)


def wall_corner_lines(pts: np.ndarray) -> list[np.ndarray]:
    """Vertical corner lines from BEV wall-line intersections.

    World frame is cam0@t0: y points DOWN, so height h = -y and the BEV
    plane is (x, z)."""
    h = -pts[:, 1]
    bev = pts[:, [0, 2]]
    cell = np.floor(bev / WALL_BEV).astype(np.int64)
    # wall cells: tall vertical spread (kills ground/road/curbs)
    from collections import defaultdict
    hbins = defaultdict(set)
    hspan = {}
    for (cx, cz), hh in zip(map(tuple, cell), h):
        k = (cx, cz)
        hbins[k].add(int(hh / 0.4))
        lo, hi = hspan.get(k, (hh, hh))
        hspan[k] = (min(lo, hh), max(hi, hh))
    wall_keys = [k for k in hbins
                 if len(hbins[k]) >= WALL_MIN_HBINS
                 and hspan[k][1] - hspan[k][0] >= WALL_MIN_HSPAN]
    if len(wall_keys) < 2 * WALL_MIN_CELLS:
        return []
    C = (np.array(wall_keys, np.float64) + 0.5) * WALL_BEV   # cell centres

    # iterative 2D RANSAC for wall lines
    walls = []   # (point c, unit dir u, t_lo, t_hi, inlier centres)
    alive = np.ones(len(C), bool)
    rng_ = np.random.default_rng(0)
    for _ in range(80):
        idx = np.where(alive)[0]
        if len(idx) < WALL_MIN_CELLS:
            break
        best = (None, 0)
        P = C[idx]
        for _ in range(400):
            i, j = rng_.choice(len(P), 2, replace=False)
            u = P[j] - P[i]
            n = np.linalg.norm(u)
            if n < 2.0:
                continue
            u = u / n
            dperp = np.abs(np.cross(np.append(u, 0),
                                    np.c_[P - P[i], np.zeros(len(P))])[:, 2])
            inl = dperp < WALL_INLIER
            if inl.sum() > best[1]:
                best = ((P[i], u, inl), int(inl.sum()))
        if best[0] is None or best[1] < WALL_MIN_CELLS:
            break
        c0, u, inl = best[0]
        Q = P[inl]
        cm = Q.mean(0)
        _, vec = np.linalg.eigh(np.cov((Q - cm).T))
        u = vec[:, 1]
        t = (Q - cm) @ u
        if t.max() - t.min() < WALL_MIN_SPAN:
            alive[idx[inl]] = False
            continue
        walls.append((cm, u, t.min(), t.max(), Q))
        alive[idx[inl]] = False

    # corners: intersections of wall pairs
    corners = []
    for a in range(len(walls)):
        for b in range(a + 1, len(walls)):
            ca, ua, la, ha_, Qa = walls[a]
            cb, ub, lb, hb, Qb = walls[b]
            # |ua.ub| makes ang in [0,90]; corner needs >=35 deg between walls
            ang = np.degrees(np.arccos(np.clip(abs(ua @ ub), 0, 1)))
            if ang < CORNER_ANG[0]:
                continue
            # solve ca + ta*ua = cb + tb*ub
            A = np.stack([ua, -ub], 1)
            if abs(np.linalg.det(A)) < 1e-6:
                continue
            ta, tb = np.linalg.solve(A, cb - ca)
            # intersection near (or within) both walls' extents
            if not (la - CORNER_NEAR <= ta <= ha_ + CORNER_NEAR):
                continue
            if not (lb - CORNER_NEAR <= tb <= hb + CORNER_NEAR):
                continue
            x = ca + ta * ua
            # both walls must have observed cells near the corner
            if (np.linalg.norm(Qa - x, axis=1).min() > CORNER_NEAR or
                    np.linalg.norm(Qb - x, axis=1).min() > CORNER_NEAR):
                continue
            corners.append(x)
    if not corners:
        return []
    # dedupe corners within 1 m
    kept = []
    for x in corners:
        if all(np.linalg.norm(x - y) > 1.0 for y in kept):
            kept.append(x)

    # vertical extent from nearby wall points
    segs = []
    for x in kept:
        near = pts[np.linalg.norm(bev - x, axis=1) < 0.8]
        if len(near) < 6:
            continue
        hn = -near[:, 1]
        h_lo, h_hi = np.percentile(hn, 5), np.percentile(hn, 95)
        if h_hi - h_lo < CORNER_MIN_H:
            continue
        segs.append(np.array([[x[0], -h_lo, x[1]],
                              [x[0], -h_hi, x[1]]]))
    return segs


def write_db(segments, out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    landmarks = {}
    for i, seg in enumerate(segments):
        landmarks[str(i)] = {
            "pos_w": [float(x) for x in np.asarray(seg).ravel()],
            "n_fnd": 20, "n_vis": 20,
            "1st_keyfrm": 0, "ref_keyfrm": 0,
        }
    with open(out_path, "wb") as f:
        msgpack.pack({"landmarks_line": landmarks, "keyframes": {},
                      "landmarks": {}}, f)
    print(f"    wrote {len(segments)} lines -> {out_path}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqs", nargs="+", default=["07"])
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--suffix", default="lidar",
                    help="output name: <seq>_<suffix>.db")
    ap.add_argument("--planes", action="store_true",
                    help="add wall-plane intersection corner lines (v3)")
    args = ap.parse_args()
    np.random.seed(args.seed)

    for seq in args.seqs:
        seq_dir = KITTI_ROOT / "sequences" / seq
        print(f"\n=== seq {seq} ===", flush=True)
        calib = load_calib(seq_dir)
        poses = load_poses(seq_dir)
        pts = accumulate_edges(seq_dir, poses, calib["Tr"], args.stride)
        if len(pts) < 100:
            print("    too few edge points, skipped")
            continue
        t0 = time.time()
        segs = grow_lines(pts)
        print(f"    grew {len(segs)} raw segments ({time.time() - t0:.0f}s)", flush=True)
        segs = merge_colinear(segs)
        print(f"    {len(segs)} after colinear merge", flush=True)
        if args.planes:
            t0 = time.time()
            full = accumulate_full(seq_dir, poses, calib["Tr"], args.stride)
            corners = wall_corner_lines(full)
            print(f"    +{len(corners)} wall-corner verticals "
                  f"({time.time() - t0:.0f}s)", flush=True)
            segs = list(segs) + corners
        write_db(segs, OUT_DIR / f"{seq}_{args.suffix}.db")


if __name__ == "__main__":
    main()
