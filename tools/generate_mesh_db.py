#!/usr/bin/env python3
"""
Generate mesh.db for each 7-Scenes scene by:
  1. TSDF-fusing all frames from the RGBD reference sequence (seq01)
  2. Extracting the triangle mesh
  3. Finding "sharp" edges where adjacent triangle normals diverge > DIHEDRAL_THRESH
  4. Merging vertex chains (series of connected sharp edges) into single line segments
  5. Filtering by minimum length and writing to a msgpack DB

The output DB has the same format as third_party/Structure-PLP-SLAM's landmark DB:
  { "landmarks_line": { id: {"pos_w": [x1,y1,z1,x2,y2,z2], "n_fnd": N}, ... } }

Usage:
    python generate_mesh_db.py
    python generate_mesh_db.py --scene chess --stride 5
    python generate_mesh_db.py --scenes chess fire --voxel 0.015

Output:
    test_data/7scenes/mesh/<scene>_mesh.db
"""

import argparse
import os
import sys
from pathlib import Path

import msgpack
import numpy as np
import open3d as o3d
from scipy.spatial.transform import Rotation

ROOT      = Path(__file__).resolve().parent.parent
TEST_DATA = ROOT / "test_data" / "7scenes"

SCENES_7 = ["chess", "fire", "heads", "office", "pumpkin", "redkitchen", "stairs"]

# Camera intrinsics (Microsoft Kinect v1, 640x480)
FX, FY = 525.0, 525.0
CX, CY = 319.5, 239.5
DEPTH_SCALE = 1.0 / 1000.0   # uint16 mm → metres

# TSDF params
VOXEL_DEFAULT   = 0.02        # 2 cm voxels — good for room-scale scenes
SDF_TRUNC_MUL   = 4.0         # truncation = voxel * this factor
DEPTH_MAX       = 4.0         # metres; ignore pixels beyond this

# Edge extraction
DIHEDRAL_THRESH = 25.0        # degrees; keep edges sharper than this
MIN_LINE_LEN    = 0.08        # metres; discard shorter segments

# DB tag: pretend every mesh line was "found" in many frames so load_plucker keeps it
N_FND_SYNTHETIC = 20


# ── Helpers ───────────────────────────────────────────────────────────────────

def load_pose(pose_path: Path) -> np.ndarray:
    """Read a 4×4 camera-to-world matrix from a .pose.txt file."""
    rows = []
    with open(pose_path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append([float(x) for x in line.split()])
    return np.array(rows, np.float64)


def tsdf_fuse(seq_dir: Path, voxel: float, stride: int) -> o3d.geometry.TriangleMesh:
    """Fuse RGBD frames into a TSDF volume and return the extracted mesh."""
    frames   = sorted(seq_dir.glob("color/*.color.png"))
    n_total  = len(frames)
    selected = frames[::stride]
    print(f"  TSDF fusion: {len(selected)} / {n_total} frames (stride={stride})", flush=True)

    intrinsic = o3d.camera.PinholeCameraIntrinsic(
        width=640, height=480,
        fx=FX, fy=FY, cx=CX, cy=CY
    )
    tsdf = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=voxel,
        sdf_trunc=voxel * SDF_TRUNC_MUL,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
    )

    for i, color_path in enumerate(selected):
        depth_name = color_path.name.replace(".color.png", ".depth.png")
        depth_path = seq_dir / "depth" / depth_name
        pose_name  = color_path.name.replace(".color.png", ".pose.txt")
        pose_path  = seq_dir.parent.parent / "data" / "7scenes" / \
                     seq_dir.parent.name / "seq-01" / pose_name
        # Fall back: look relative to the seq dir's parent (test_data symlink)
        if not depth_path.exists():
            depth_path = color_path.parent.parent / "depth" / depth_name
        if not pose_path.exists():
            pose_path  = color_path.parent.parent / pose_name.replace(
                ".color.png", ".pose.txt"
            )

        color_img = o3d.io.read_image(str(color_path))
        depth_img = o3d.io.read_image(str(depth_path))
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            color_img, depth_img,
            depth_scale=1.0 / DEPTH_SCALE,   # o3d expects depth / scale = mm
            depth_trunc=DEPTH_MAX / DEPTH_SCALE,
            convert_rgb_to_intensity=False,
        )

        T_wc = load_pose(pose_path)           # camera-to-world
        T_cw = np.linalg.inv(T_wc)           # world-to-camera (extrinsic for o3d)
        tsdf.integrate(rgbd, intrinsic, T_cw)

        if (i + 1) % 50 == 0:
            print(f"    {i+1}/{len(selected)} integrated", flush=True)

    print("  Extracting mesh …", flush=True)
    mesh = tsdf.extract_triangle_mesh()
    mesh.remove_unreferenced_vertices()
    print(f"  Mesh: {len(mesh.vertices)} vertices, {len(mesh.triangles)} triangles", flush=True)
    return mesh


# ── Sharp edge extraction ─────────────────────────────────────────────────────

def extract_sharp_edges(mesh: o3d.geometry.TriangleMesh,
                        dihedral_thresh_deg: float) -> list[tuple]:
    """
    Return a list of (v_i, v_j) index pairs for edges where the dihedral angle
    between adjacent triangles exceeds dihedral_thresh_deg degrees.

    Also includes boundary edges (only one adjacent triangle — sharp by definition).
    """
    mesh.compute_triangle_normals()
    verts     = np.asarray(mesh.vertices)       # (V, 3)
    tris      = np.asarray(mesh.triangles)      # (T, 3) — vertex indices
    normals   = np.asarray(mesh.triangle_normals)  # (T, 3)

    cos_thresh = np.cos(np.radians(dihedral_thresh_deg))

    # Build edge → list of triangle indices
    edge_to_tri: dict[tuple, list] = {}
    for ti, tri in enumerate(tris):
        for j in range(3):
            a, b = int(tri[j]), int(tri[(j + 1) % 3])
            key = (min(a, b), max(a, b))
            edge_to_tri.setdefault(key, []).append(ti)

    sharp = []
    for (a, b), tri_list in edge_to_tri.items():
        if len(tri_list) == 1:
            # boundary edge — keep
            sharp.append((a, b))
        elif len(tri_list) == 2:
            n1 = normals[tri_list[0]]
            n2 = normals[tri_list[1]]
            cos_angle = float(np.clip(np.dot(n1, n2), -1.0, 1.0))
            # cos close to 1 → flat (same normal) → NOT sharp
            if cos_angle < cos_thresh:
                sharp.append((a, b))

    return sharp


# ── Chain merging ─────────────────────────────────────────────────────────────

def merge_edge_chains(sharp_edges: list[tuple], vertices: np.ndarray,
                      min_len: float) -> list[np.ndarray]:
    """
    Group connected sharp edges into chains and fit a single 3D line segment
    through each chain.  Returns list of (2, 3) endpoint arrays.

    Chains are found by building an adjacency graph and traversing paths
    that continue through degree-2 vertices (no junction).
    """
    if not sharp_edges:
        return []

    # Build adjacency: vertex → set of connected vertices (via sharp edges)
    adj: dict[int, set] = {}
    for a, b in sharp_edges:
        adj.setdefault(a, set()).add(b)
        adj.setdefault(b, set()).add(a)

    visited_edges: set[tuple] = set()
    segments = []

    # Start chains from junction/endpoint vertices (degree != 2) first,
    # then handle isolated cycles.
    starters = [v for v, nbrs in adj.items() if len(nbrs) != 2]
    remaining = set(adj.keys())

    def walk_chain(start: int, prev: int) -> list[int]:
        """Walk a chain until we hit a junction/endpoint or revisit."""
        chain = [start]
        cur, last = start, prev
        while True:
            nbrs = adj[cur] - {last}
            if len(nbrs) != 1:
                break  # junction or dead-end
            nxt = next(iter(nbrs))
            edge_key = (min(cur, nxt), max(cur, nxt))
            if edge_key in visited_edges:
                break
            visited_edges.add(edge_key)
            chain.append(nxt)
            last, cur = cur, nxt
            if len(adj.get(cur, set())) != 2:
                break  # reached a junction
        return chain

    def chain_to_segment(chain: list[int]):
        pts = vertices[chain]        # (K, 3)
        if len(pts) == 2:
            return pts.copy()
        # Fit a line: PCA of the point set
        centroid = pts.mean(0)
        _, _, Vt = np.linalg.svd(pts - centroid, full_matrices=False)
        d = Vt[0]                    # principal direction
        t = (pts - centroid) @ d
        p1 = centroid + d * t.min()
        p2 = centroid + d * t.max()
        return np.stack([p1, p2])

    for start in starters:
        remaining.discard(start)
        for nbr in list(adj.get(start, [])):
            edge_key = (min(start, nbr), max(start, nbr))
            if edge_key in visited_edges:
                continue
            visited_edges.add(edge_key)
            chain = [start] + walk_chain(nbr, start)
            seg = chain_to_segment(chain)
            ln = float(np.linalg.norm(seg[1] - seg[0]))
            if ln >= min_len:
                segments.append(seg)
        remaining.discard(start)

    # Handle cycles (all vertices have degree 2, no starter found above)
    for v in list(remaining):
        if v not in adj:
            continue
        edge_key = (min(v, next(iter(adj[v]))), max(v, next(iter(adj[v]))))
        if edge_key in visited_edges:
            continue
        chain = walk_chain(v, -1)
        seg = chain_to_segment(chain)
        ln = float(np.linalg.norm(seg[1] - seg[0]))
        if ln >= min_len:
            segments.append(seg)
        for vtx in chain:
            remaining.discard(vtx)

    return segments


# ── Co-linear segment merge ───────────────────────────────────────────────────

def merge_colinear(segments: list[np.ndarray],
                   angle_tol_deg: float = 8.0,
                   perp_gap: float = 0.04,
                   along_gap: float = 0.12) -> list[np.ndarray]:
    """
    Secondary merge pass: group short segments that lie on the same 3D line and
    merge them into a single longer segment.

    Two segments are considered co-linear if:
      - directions are nearly parallel (|cos θ| > cos(angle_tol_deg))
      - perpendicular distance between their lines < perp_gap metres
      - their extents along the shared direction either overlap or have a gap
        smaller than along_gap metres

    Uses union-find to transitively group segments, then fits a PCA line through
    all pooled endpoints in each group.
    """
    n = len(segments)
    if n == 0:
        return []

    # Represent each segment as (midpoint, direction, half-length)
    mids  = np.array([(s[0] + s[1]) * 0.5 for s in segments])   # (n, 3)
    dirs_ = np.array([s[1] - s[0]         for s in segments])   # (n, 3)
    lens  = np.linalg.norm(dirs_, axis=1, keepdims=True)
    dirs_ = dirs_ / np.where(lens > 0, lens, 1.0)

    # Canonical direction: flip so the largest-magnitude component is positive
    for i in range(n):
        idx = np.argmax(np.abs(dirs_[i]))
        if dirs_[i, idx] < 0:
            dirs_[i] *= -1.0

    cos_thresh = np.cos(np.radians(angle_tol_deg))

    # Union-Find
    parent = list(range(n))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    def union(x, y):
        parent[find(x)] = find(y)

    # For efficiency: bucket midpoints into a grid so we only compare nearby segs
    # Grid cell size = along_gap so nearby means within 1 cell
    cell = along_gap
    grid: dict[tuple, list] = {}
    for i, mid in enumerate(mids):
        key = (int(np.floor(mid[0] / cell)),
               int(np.floor(mid[1] / cell)),
               int(np.floor(mid[2] / cell)))
        grid.setdefault(key, []).append(i)

    # Neighbour offsets in the grid (3³ = 27 cells)
    offsets = [(dx, dy, dz)
               for dx in (-1, 0, 1)
               for dy in (-1, 0, 1)
               for dz in (-1, 0, 1)]

    checked: set[tuple] = set()
    for i, mid_i in enumerate(mids):
        key_i = (int(np.floor(mid_i[0] / cell)),
                 int(np.floor(mid_i[1] / cell)),
                 int(np.floor(mid_i[2] / cell)))
        d_i = dirs_[i]
        half_i = lens[i, 0] * 0.5

        for ox, oy, oz in offsets:
            nbr_key = (key_i[0] + ox, key_i[1] + oy, key_i[2] + oz)
            for j in grid.get(nbr_key, []):
                if j <= i:
                    continue
                pair = (i, j)
                if pair in checked:
                    continue
                checked.add(pair)

                # ① direction check
                cos_a = abs(float(np.dot(d_i, dirs_[j])))
                if cos_a < cos_thresh:
                    continue

                # Use d_i as the shared direction
                d = d_i if cos_a > 0 else -d_i

                # ② perpendicular distance: distance from mid_j to the line (mid_i, d)
                diff = mids[j] - mid_i
                perp = diff - float(np.dot(diff, d)) * d
                if float(np.linalg.norm(perp)) > perp_gap:
                    continue

                # ③ along-axis overlap / gap check
                t_i_min = -half_i
                t_i_max =  half_i
                t_j_c   = float(np.dot(mids[j] - mid_i, d))
                half_j  = lens[j, 0] * 0.5
                t_j_min = t_j_c - half_j
                t_j_max = t_j_c + half_j
                # gap between extents (negative = overlap)
                gap = max(t_i_min, t_j_min) - min(t_i_max, t_j_max)
                if gap > along_gap:
                    continue

                union(i, j)

    # Build groups and merge
    groups: dict[int, list] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)

    result = []
    for members in groups.values():
        if len(members) == 1:
            result.append(segments[members[0]])
            continue
        # Pool all endpoints, fit a PCA line
        pts = np.concatenate([segments[m] for m in members], axis=0)  # (2k, 3)
        centroid = pts.mean(0)
        _, _, Vt = np.linalg.svd(pts - centroid, full_matrices=False)
        d = Vt[0]
        t = (pts - centroid) @ d
        p1 = centroid + d * t.min()
        p2 = centroid + d * t.max()
        result.append(np.stack([p1, p2]))

    return result


# ── DB writing ────────────────────────────────────────────────────────────────

def write_mesh_db(segments: list[np.ndarray], out_path: Path):
    """Write line segments as a msgpack DB in third_party/Structure-PLP-SLAM landmark format."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    landmarks_line = {}
    for i, seg in enumerate(segments):
        p1, p2 = seg[0].tolist(), seg[1].tolist()
        landmarks_line[str(i)] = {
            "pos_w": p1 + p2,
            "n_fnd": N_FND_SYNTHETIC,
            "n_vis": N_FND_SYNTHETIC,
            "1st_keyfrm": 0,
            "ref_keyfrm": 0,
        }
    db = {
        "landmarks_line": landmarks_line,
        "landmarks": {},
        "keyframes": {},
        "cameras": {},
        "frame_next_id": 0,
        "keyframe_next_id": 0,
        "landmark_next_id": 0,
        "landmark_line_next_id": len(segments),
    }
    with open(out_path, "wb") as f:
        msgpack.pack(db, f, use_bin_type=True)
    print(f"  Wrote {len(segments)} line segments → {out_path}", flush=True)


# ── Per-scene pipeline ────────────────────────────────────────────────────────

def find_seq01_dir(scene_dir: Path) -> Path | None:
    """Return the test_data seq directory for the RGBD reference sequence."""
    # The reference is always the one with seq01_rgbd.db (set by pick_best_seq,
    # but chess always ends up as seq01 since it has the most edges).
    # More robustly: find the seq dir that has a depth/ subdirectory.
    for d in sorted(scene_dir.iterdir()):
        if d.is_dir() and (d / "depth").exists():
            return d
    return None


def find_src_seq_dir(scene_name: str, scene_dir: Path) -> Path | None:
    """
    Return the raw data directory for the RGBD reference sequence.
    Tries the SSD location, then falls back to the test_data symlinks.
    """
    ssd = Path("/mnt/crucial/rueyday/data/7scenes") / scene_name
    # Prefer the raw SSD directory so we can access .pose.txt alongside frames
    for seq_n in range(1, 10):
        candidate = ssd / f"seq-{seq_n:02d}"
        if candidate.exists():
            return candidate
    # Fall back: first seq dir in test_data that has depth/ and GT poses
    seq_dir = find_seq01_dir(scene_dir)
    return seq_dir


def process_scene(scene: str, scene_dir: Path, voxel: float,
                  stride: int, dihedral: float, min_len: float):
    out_db = scene_dir.parent / "mesh" / f"{scene}_mesh.db"
    out_db.parent.mkdir(parents=True, exist_ok=True)
    print(f"\n{'='*60}", flush=True)
    print(f"Scene: {scene}", flush=True)

    # Find the raw RGBD sequence dir (has .pose.txt next to frames)
    src = find_src_seq_dir(scene, scene_dir)
    if src is None:
        print(f"  [skip] could not find raw sequence with depth + poses", flush=True)
        return

    # Check which seq has depth in test_data and which raw dir to use
    # The raw SSD dir has frames directly alongside pose.txt; test_data has symlinks
    # We'll resolve the pose.txt path relative to the raw SSD dir.
    ssd_dir = Path("/mnt/crucial/rueyday/data/7scenes") / scene / f"seq-01"
    seq_test = find_seq01_dir(scene_dir)

    if seq_test is None:
        print(f"  [skip] no seq dir with depth/ in {scene_dir}", flush=True)
        return

    print(f"  RGB+depth from: {seq_test}", flush=True)
    print(f"  Poses from:     {ssd_dir}", flush=True)

    # Build a combined view: color and depth come from test_data symlinks,
    # poses come from the raw SSD dir.
    frames   = sorted((seq_test / "color").glob("*.color.png"))
    selected = frames[::stride]
    print(f"  TSDF fusion: {len(selected)} / {len(frames)} frames (stride={stride})", flush=True)

    intrinsic = o3d.camera.PinholeCameraIntrinsic(
        width=640, height=480, fx=FX, fy=FY, cx=CX, cy=CY
    )
    tsdf = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=voxel,
        sdf_trunc=voxel * SDF_TRUNC_MUL,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
    )

    n_fused = 0
    for color_path in selected:
        stem       = color_path.name.replace(".color.png", "")
        depth_path = seq_test / "depth" / f"{stem}.depth.png"
        pose_path  = ssd_dir / f"{stem}.pose.txt"

        if not depth_path.exists() or not pose_path.exists():
            continue

        color_img = o3d.io.read_image(str(color_path))
        depth_img = o3d.io.read_image(str(depth_path))
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            color_img, depth_img,
            depth_scale=1000.0,          # divide raw uint16 mm by 1000 → metres
            depth_trunc=DEPTH_MAX,
            convert_rgb_to_intensity=False,
        )

        T_wc = load_pose(pose_path)
        T_cw = np.linalg.inv(T_wc)
        tsdf.integrate(rgbd, intrinsic, T_cw)
        n_fused += 1

    print(f"  Fused {n_fused} frames", flush=True)
    if n_fused == 0:
        print(f"  [skip] no valid frames", flush=True)
        return

    print("  Extracting mesh …", flush=True)
    mesh = tsdf.extract_triangle_mesh()
    mesh.remove_unreferenced_vertices()
    n_v = len(mesh.vertices)
    n_t = len(mesh.triangles)
    print(f"  Mesh: {n_v} vertices, {n_t} triangles", flush=True)

    if n_t == 0:
        print("  [skip] empty mesh", flush=True)
        return

    print(f"  Extracting sharp edges (dihedral > {dihedral}°) …", flush=True)
    sharp = extract_sharp_edges(mesh, dihedral)
    print(f"  Sharp edges: {len(sharp)}", flush=True)

    if not sharp:
        print("  [skip] no sharp edges found", flush=True)
        return

    print("  Merging edge chains …", flush=True)
    verts = np.asarray(mesh.vertices, np.float64)
    segs  = merge_edge_chains(sharp, verts, min_len=0.0)   # keep all, filter after colinear merge
    print(f"  Chain segments: {len(segs)}", flush=True)

    print("  Co-linear merge …", flush=True)
    segs = merge_colinear(segs)
    segs = [s for s in segs if float(np.linalg.norm(s[1] - s[0])) >= min_len]
    print(f"  Line segments (len ≥ {min_len}m): {len(segs)}", flush=True)

    write_mesh_db(segs, out_db)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenes",    nargs="+", default=SCENES_7,
                    help="Which scenes to process (default: all 7)")
    ap.add_argument("--scene",     default=None,
                    help="Single scene shorthand (overrides --scenes)")
    ap.add_argument("--voxel",     type=float, default=VOXEL_DEFAULT,
                    help="TSDF voxel size in metres (default: 0.02)")
    ap.add_argument("--stride",    type=int,   default=5,
                    help="Frame stride for TSDF fusion (default: 5 → 200 frames)")
    ap.add_argument("--dihedral",  type=float, default=DIHEDRAL_THRESH,
                    help="Minimum dihedral angle in degrees to call an edge 'sharp'")
    ap.add_argument("--min_len",   type=float, default=MIN_LINE_LEN,
                    help="Minimum segment length in metres to keep")
    ap.add_argument("--overwrite", action="store_true",
                    help="Overwrite existing mesh.db files")
    args = ap.parse_args()

    scenes = [args.scene] if args.scene else args.scenes

    for scene in scenes:
        scene_dir = TEST_DATA / scene
        if not scene_dir.exists():
            print(f"[skip] {scene_dir} not found")
            continue
        out_db = scene_dir.parent / "mesh" / f"{scene}_mesh.db"
        if out_db.exists() and not args.overwrite:
            print(f"[skip] {out_db} already exists (--overwrite to redo)")
            continue
        process_scene(scene, scene_dir, args.voxel, args.stride,
                      args.dihedral, args.min_len)

    print("\nDone.")


if __name__ == "__main__":
    main()
