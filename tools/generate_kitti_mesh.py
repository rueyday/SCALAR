#!/usr/bin/env python3
"""
Generate line cloud mesh.db for KITTI odometry sequences.

Pipeline (same as generate_mesh_db.py for 7-Scenes):
  1. TSDF-fuse LiDAR depth + left colour images into a 3-D volume
  2. Extract triangle mesh
  3. Find sharp edges (high dihedral angle between adjacent triangles)
  4. Merge vertex chains into line segments
  5. Co-linear merge pass → clean, long lines
  6. Write msgpack mesh.db

LiDAR provides metric depth projected onto the left colour camera (image_2).

Usage:
  python generate_kitti_mesh.py --seq 00 --preview
  python generate_kitti_mesh.py --seqs 00 01 02 05 06 07 08 09 10
"""

import argparse
from pathlib import Path

import cv2
import msgpack
import numpy as np
import open3d as o3d

KITTI_ROOT = Path("/mnt/crucial/kitti")
OUT_DIR    = Path(__file__).resolve().parent.parent / "test_data" / "kitti" / "mesh"

# Accumulation
STRIDE    = 5       # use every Nth frame
DIST_MIN  = 2.0     # metres — skip close LiDAR returns
DIST_MAX  = 50.0    # metres
DEPTH_DILATE = 2    # pixel radius — fills gaps in sparse far-range depth

# TSDF
VOXEL     = 0.20    # metres (20 cm for outdoor — keeps mesh manageable)
SDF_TRUNC = 0.60    # metres (3 × voxel)

# Edge extraction (same meaning as generate_mesh_db.py)
DIHEDRAL_THRESH = 12.0   # degrees — lower catches gentle outdoor edges
MIN_LINE_LEN    = 0.15   # metres

# Co-linear merge
MERGE_ANGLE = 8.0    # degrees
MERGE_PERP  = 0.20   # metres
MERGE_GAP   = 2.0    # metres — larger gap bridges short segments into long lines

# Safety limits — abort before OOM
MAX_TRIANGLES  = 3_000_000   # decimate mesh if larger
MAX_CHAIN_SEGS = 300_000     # random-subsample chains if larger

N_FND_SYNTHETIC = 20


# ── Calibration / poses ────────────────────────────────────────────────────────

def load_calib(seq_dir: Path) -> dict:
    mats = {}
    with open(seq_dir / "calib.txt") as f:
        for line in f:
            if ':' not in line:
                continue
            key, vals = line.split(':', 1)
            mats[key.strip()] = list(map(float, vals.strip().split()))

    Tr = np.eye(4); Tr[:3, :] = np.array(mats['Tr']).reshape(3, 4)
    P2 = np.array(mats['P2']).reshape(3, 4)
    K2 = P2[:3, :3].copy()
    t2 = np.linalg.solve(K2, P2[:, 3])   # cam0→cam2 baseline (metres)
    return dict(Tr=Tr, P2=P2, K2=K2, t2=t2)


def load_poses(seq_dir: Path) -> list[np.ndarray]:
    seq_id = seq_dir.name
    # poses.txt may live inside the sequence dir or in KITTI_ROOT/poses/
    for candidate in [seq_dir / "poses.txt",
                      KITTI_ROOT / "poses" / f"{seq_id}.txt"]:
        if candidate.exists():
            poses_path = candidate
            break
    else:
        raise FileNotFoundError(f"poses.txt not found for seq {seq_id}")
    poses = []
    with open(poses_path) as f:
        for line in f:
            T = np.eye(4)
            T[:3, :] = np.array(list(map(float, line.split()))).reshape(3, 4)
            poses.append(T)
    return poses


# ── LiDAR → depth image ────────────────────────────────────────────────────────

def lidar_depth(velo_path: Path, P2: np.ndarray, Tr: np.ndarray,
                h: int, w: int) -> np.ndarray:
    """
    Project LiDAR scan onto the left-camera image plane.
    Each hit is dilated to a DEPTH_DILATE-pixel disk so the TSDF gets ~full coverage.
    Returns float32 depth image (0 = no data).
    """
    raw  = np.fromfile(str(velo_path), dtype=np.float32).reshape(-1, 4)
    pts  = raw[:, :3]
    dist = np.linalg.norm(pts, axis=1)
    pts  = pts[(dist > DIST_MIN) & (dist < DIST_MAX)]

    pts_h = np.hstack([pts, np.ones((len(pts), 1), np.float32)])
    cam0  = (Tr @ pts_h.T).T[:, :3]
    fwd   = cam0[:, 2] > 0.5
    cam0  = cam0[fwd]

    cam0_h = np.hstack([cam0, np.ones((len(cam0), 1), np.float32)])
    proj   = (P2 @ cam0_h.T).T
    u = (proj[:, 0] / proj[:, 2]).astype(np.int32)
    v = (proj[:, 1] / proj[:, 2]).astype(np.int32)
    d = cam0[:, 2]

    ok = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    u, v, d = u[ok], v[ok], d[ok]

    # Build sparse depth (closer point wins)
    sparse = np.zeros((h, w), np.float32)
    order  = np.argsort(d)[::-1]          # far first, close overwrites
    sparse[v[order], u[order]] = d[order]

    # Dilate: expand each hit to a disk so TSDF coverage improves from ~20% to ~100%
    if DEPTH_DILATE > 0:
        from scipy.ndimage import grey_dilation
        struct = np.zeros((2*DEPTH_DILATE+1, 2*DEPTH_DILATE+1), bool)
        r = DEPTH_DILATE
        yy, xx = np.ogrid[-r:r+1, -r:r+1]
        struct[yy*yy + xx*xx <= r*r] = True
        # Dilate using the max value (background=0 so max fills gaps with neighbour depth)
        dilated = grey_dilation(sparse, footprint=struct)
        # Only fill truly empty pixels; don't overwrite valid hits
        sparse = np.where(sparse > 0, sparse, dilated)

    return sparse


# ── TSDF fusion ────────────────────────────────────────────────────────────────

def tsdf_fuse(seq_dir: Path, frames: list[int],
              calib: dict, poses: list[np.ndarray]) -> o3d.geometry.TriangleMesh:
    """TSDF-integrate selected frames → extract triangle mesh."""
    P2, Tr, K2, t2 = calib['P2'], calib['Tr'], calib['K2'], calib['t2']

    imgs  = sorted((seq_dir / "image_2").glob("*.png"))
    velos = sorted((seq_dir / "velodyne").glob("*.bin"))

    # Get image size from first frame
    sample = cv2.imread(str(imgs[0]))
    h, w   = sample.shape[:2]          # 375, 1242

    fx, fy = float(K2[0, 0]), float(K2[1, 1])
    cx, cy = float(K2[0, 2]), float(K2[1, 2])
    intrinsic = o3d.camera.PinholeCameraIntrinsic(w, h, fx, fy, cx, cy)

    tsdf = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=VOXEL,
        sdf_trunc=SDF_TRUNC,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
    )

    n_fused = 0
    for fi in frames:
        if fi >= len(imgs) or fi >= len(velos) or fi >= len(poses):
            continue

        color_bgr = cv2.imread(str(imgs[fi]), cv2.IMREAD_COLOR)
        if color_bgr is None:
            continue
        color_rgb = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2RGB)
        depth     = lidar_depth(velos[fi], P2, Tr, h, w)

        color_o3d = o3d.geometry.Image(color_rgb.astype(np.uint8))
        depth_o3d = o3d.geometry.Image(depth)
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            color_o3d, depth_o3d,
            depth_scale=1.0,
            depth_trunc=DIST_MAX,
            convert_rgb_to_intensity=False,
        )

        # cam2-to-world: T_wc0 @ [I | t2; 0 1]
        T_wc2         = poses[fi].copy()
        T_wc2[:3, 3] += poses[fi][:3, :3] @ t2
        T_c2w         = np.linalg.inv(T_wc2)
        tsdf.integrate(rgbd, intrinsic, T_c2w)
        n_fused += 1

        if n_fused % 100 == 0:
            print(f"    {n_fused}/{len(frames)} frames fused", flush=True)

    print(f"  fused {n_fused} frames", flush=True)
    print("  extracting mesh …", flush=True)
    mesh = tsdf.extract_triangle_mesh()
    mesh.remove_unreferenced_vertices()
    print(f"  mesh: {len(mesh.vertices)} vertices, {len(mesh.triangles)} triangles",
          flush=True)
    return mesh


# ── Sharp edge extraction (identical to generate_mesh_db.py) ──────────────────

def extract_sharp_edges(mesh: o3d.geometry.TriangleMesh,
                        dihedral_thresh_deg: float) -> list[tuple]:
    mesh.compute_triangle_normals()
    verts   = np.asarray(mesh.vertices)
    tris    = np.asarray(mesh.triangles)
    normals = np.asarray(mesh.triangle_normals)
    cos_thresh = np.cos(np.radians(dihedral_thresh_deg))

    edge_to_tri: dict[tuple, list] = {}
    for ti, tri in enumerate(tris):
        for j in range(3):
            a, b = int(tri[j]), int(tri[(j + 1) % 3])
            key  = (min(a, b), max(a, b))
            edge_to_tri.setdefault(key, []).append(ti)

    sharp = []
    for (a, b), tri_list in edge_to_tri.items():
        if len(tri_list) == 1:
            sharp.append((a, b))
        elif len(tri_list) == 2:
            cos_a = float(np.clip(np.dot(normals[tri_list[0]], normals[tri_list[1]]), -1, 1))
            if cos_a < cos_thresh:
                sharp.append((a, b))
    return sharp


def merge_edge_chains(sharp_edges: list[tuple], vertices: np.ndarray,
                      min_len: float) -> list[np.ndarray]:
    if not sharp_edges:
        return []
    adj: dict[int, set] = {}
    for a, b in sharp_edges:
        adj.setdefault(a, set()).add(b)
        adj.setdefault(b, set()).add(a)

    visited_edges: set[tuple] = set()
    segments = []
    starters = [v for v, nbrs in adj.items() if len(nbrs) != 2]
    remaining = set(adj.keys())

    def walk_chain(start, prev):
        chain = [start]
        cur, last = start, prev
        while True:
            nbrs = adj[cur] - {last}
            if len(nbrs) != 1:
                break
            nxt = next(iter(nbrs))
            ek  = (min(cur, nxt), max(cur, nxt))
            if ek in visited_edges:
                break
            visited_edges.add(ek)
            chain.append(nxt)
            last, cur = cur, nxt
            if len(adj.get(cur, set())) != 2:
                break
        return chain

    def chain_to_seg(chain):
        pts = vertices[chain]
        if len(pts) == 2:
            return pts.copy()
        c  = pts.mean(0)
        _, _, Vt = np.linalg.svd(pts - c, full_matrices=False)
        d = Vt[0]
        t = (pts - c) @ d
        return np.stack([c + d * t.min(), c + d * t.max()])

    for start in starters:
        remaining.discard(start)
        for nbr in list(adj.get(start, [])):
            ek = (min(start, nbr), max(start, nbr))
            if ek in visited_edges:
                continue
            visited_edges.add(ek)
            chain = [start] + walk_chain(nbr, start)
            seg   = chain_to_seg(chain)
            if np.linalg.norm(seg[1] - seg[0]) >= min_len:
                segments.append(seg)
        remaining.discard(start)

    for v in list(remaining):
        if v not in adj:
            continue
        ek = (min(v, next(iter(adj[v]))), max(v, next(iter(adj[v]))))
        if ek in visited_edges:
            continue
        chain = walk_chain(v, -1)
        seg   = chain_to_seg(chain)
        if np.linalg.norm(seg[1] - seg[0]) >= min_len:
            segments.append(seg)
        for vtx in chain:
            remaining.discard(vtx)

    return segments


def merge_colinear(segments: list[np.ndarray]) -> list[np.ndarray]:
    n = len(segments)
    if n == 0:
        return []

    mids  = np.array([(s[0] + s[1]) * 0.5 for s in segments])
    dirs_ = np.array([s[1] - s[0]         for s in segments], np.float64)
    lens  = np.linalg.norm(dirs_, axis=1, keepdims=True)
    dirs_ /= np.where(lens > 0, lens, 1.0)
    for i in range(n):
        k = np.argmax(np.abs(dirs_[i]))
        if dirs_[i, k] < 0:
            dirs_[i] *= -1.0

    cos_thresh = np.cos(np.radians(MERGE_ANGLE))
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x, y):
        parent[find(x)] = find(y)

    cell = MERGE_GAP
    grid: dict[tuple, list] = {}
    for i, mid in enumerate(mids):
        key = tuple(int(np.floor(mid[k] / cell)) for k in range(3))
        grid.setdefault(key, []).append(i)

    offsets = [(dx,dy,dz) for dx in(-1,0,1) for dy in(-1,0,1) for dz in(-1,0,1)]
    checked: set[tuple] = set()
    for i, mid_i in enumerate(mids):
        key_i  = tuple(int(np.floor(mid_i[k] / cell)) for k in range(3))
        d_i    = dirs_[i]
        half_i = lens[i, 0] * 0.5
        for ox,oy,oz in offsets:
            for j in grid.get((key_i[0]+ox, key_i[1]+oy, key_i[2]+oz), []):
                if j <= i or (i,j) in checked:
                    continue
                checked.add((i,j))
                if abs(float(np.dot(d_i, dirs_[j]))) < cos_thresh:
                    continue
                diff = mids[j] - mid_i
                perp = diff - float(np.dot(diff, d_i)) * d_i
                if np.linalg.norm(perp) > MERGE_PERP:
                    continue
                t_jc   = float(np.dot(mids[j] - mid_i, d_i))
                half_j = lens[j, 0] * 0.5
                gap = max(-half_i, t_jc-half_j) - min(half_i, t_jc+half_j)
                if gap > MERGE_GAP:
                    continue
                union(i, j)

    groups: dict[int, list] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)

    result = []
    for members in groups.values():
        pts = np.concatenate([segments[m] for m in members], axis=0)
        c   = pts.mean(0)
        _, _, Vt = np.linalg.svd(pts - c, full_matrices=False)
        d = Vt[0]
        t = (pts - c) @ d
        p1 = c + d * t.min()
        p2 = c + d * t.max()
        if np.linalg.norm(p2 - p1) >= MIN_LINE_LEN:
            result.append(np.stack([p1, p2]))
    return result


# ── DB writer ──────────────────────────────────────────────────────────────────

def write_mesh_db(segments: list[np.ndarray], out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lm = {}
    for i, seg in enumerate(segments):
        lm[str(i)] = {
            "pos_w": seg[0].tolist() + seg[1].tolist(),
            "n_fnd": N_FND_SYNTHETIC,
            "n_vis": N_FND_SYNTHETIC,
            "1st_keyfrm": 0, "ref_keyfrm": 0,
        }
    db = {
        "landmarks_line": lm,
        "landmarks": {}, "keyframes": {}, "cameras": {},
        "frame_next_id": 0, "keyframe_next_id": 0,
        "landmark_next_id": 0,
        "landmark_line_next_id": len(segments),
    }
    with open(out_path, "wb") as f:
        msgpack.pack(db, f, use_bin_type=True)
    print(f"  wrote {len(segments)} lines → {out_path}", flush=True)


# ── Visualisation ──────────────────────────────────────────────────────────────

def visualize(segments: list[np.ndarray], title: str):
    # KITTI world frame: Y-down, Z-forward (camera convention).
    # Flip to Y-up, Z-backward for natural Open3D viewing:
    #   x_vis =  x,  y_vis = -y,  z_vis = -z
    flip = np.diag([1.0, -1.0, -1.0])

    pts_ls, segs_ls = [], []
    for s in segments:
        i = len(pts_ls)
        pts_ls.append(flip @ s[0])
        pts_ls.append(flip @ s[1])
        segs_ls.append([i, i + 1])

    ls = o3d.geometry.LineSet()
    ls.points = o3d.utility.Vector3dVector(np.array(pts_ls, np.float64))
    ls.lines  = o3d.utility.Vector2iVector(np.array(segs_ls, np.int32))
    ls.paint_uniform_color([0.1, 0.9, 1.0])

    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name=title, width=1600, height=900)
    vis.add_geometry(ls)
    vis.add_geometry(o3d.geometry.TriangleMesh.create_coordinate_frame(size=5.0))
    ro = vis.get_render_option()
    ro.line_width = 2.0
    ro.background_color = np.array([0.05, 0.05, 0.05])
    vis.run()
    vis.destroy_window()


# ── Per-sequence pipeline ──────────────────────────────────────────────────────

def process_seq(seq: str, stride: int, preview: bool):
    print(f"\n{'='*60}", flush=True)
    print(f"Sequence {seq}  (stride={stride}, voxel={VOXEL}m)", flush=True)

    seq_dir = KITTI_ROOT / "sequences" / seq
    calib   = load_calib(seq_dir)
    poses   = load_poses(seq_dir)
    n_imgs  = len(sorted((seq_dir / "image_2").glob("*.png")))
    frames  = list(range(0, n_imgs, stride))
    print(f"  {len(frames)}/{n_imgs} frames selected", flush=True)

    mesh = tsdf_fuse(seq_dir, frames, calib, poses)

    if len(mesh.triangles) == 0:
        print("  [skip] empty mesh", flush=True)
        return

    # Safety: decimate if mesh is too large
    n_tri = len(mesh.triangles)
    if n_tri > MAX_TRIANGLES:
        ratio = MAX_TRIANGLES / n_tri
        print(f"  decimating mesh {n_tri:,} → ~{MAX_TRIANGLES:,} triangles (ratio={ratio:.2f}) …", flush=True)
        mesh = mesh.simplify_quadric_decimation(MAX_TRIANGLES)
        mesh.compute_vertex_normals()
        print(f"  after decimation: {len(mesh.vertices):,} verts, {len(mesh.triangles):,} tris", flush=True)

    print(f"  extracting sharp edges (dihedral > {DIHEDRAL_THRESH}°) …", flush=True)
    sharp = extract_sharp_edges(mesh, DIHEDRAL_THRESH)
    print(f"  sharp edges: {len(sharp)}", flush=True)

    verts = np.asarray(mesh.vertices, np.float64)
    segs  = merge_edge_chains(sharp, verts, min_len=0.0)
    print(f"  chain segments: {len(segs)}", flush=True)

    # Safety: subsample chains before expensive co-linear merge
    if len(segs) > MAX_CHAIN_SEGS:
        idx  = np.random.choice(len(segs), MAX_CHAIN_SEGS, replace=False)
        segs = [segs[i] for i in idx]
        print(f"  subsampled to {len(segs):,} chain segments (safety limit)", flush=True)

    segs  = merge_colinear(segs)
    print(f"  after co-linear merge: {len(segs)}", flush=True)

    out_path = OUT_DIR / f"{seq}_mesh.db"
    write_mesh_db(segs, out_path)

    if preview:
        visualize(segs, f"KITTI seq{seq}  {len(segs)} lines")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seq",     default="00")
    ap.add_argument("--seqs",    nargs="+", default=None)
    ap.add_argument("--stride",  type=int,  default=STRIDE)
    ap.add_argument("--preview", action="store_true")
    args = ap.parse_args()

    seqs = args.seqs if args.seqs else [args.seq]
    for s in seqs:
        process_seq(s, args.stride, args.preview)
    print("\nDone.")


if __name__ == "__main__":
    main()
