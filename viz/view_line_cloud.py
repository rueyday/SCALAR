#!/usr/bin/env python3
"""Interactive viewer for one or more third_party/Structure-PLP-SLAM .db map files.

Shows per-map:
  Lines      — distinct color per map
  Points     — grey (subsampled)
  Trajectory — lighter shade of map color

Usage:
  python view_line_cloud.py map1.db [map2.db ...]
"""

import sys
import msgpack
import numpy as np
import open3d as o3d
from scipy.spatial.transform import Rotation

DB_DEFAULT = "third_party/Structure-PLP-SLAM/fastcamo_stairwell_line_map.db"

MAP_COLORS = [
    [1.0, 0.85, 0.0],   # yellow
    [0.0, 0.8,  1.0],   # cyan
    [1.0, 0.3,  0.3],   # red
    [0.3, 1.0,  0.3],   # green
]


def load_db(path):
    with open(path, "rb") as f:
        return msgpack.unpack(f, raw=False)


def make_lineset(data, color, min_length=0.05, min_obs=2, top_pct=100):
    """Build a LineSet from SLAM landmarks.

    top_pct: keep only the longest top_pct% lines per map (0–100).
    """
    raw = []
    for lm in data.get("landmarks_line", {}).values():
        pw = lm.get("pos_w")
        if pw is None or len(pw) < 6:
            continue
        if lm.get("n_fnd", 0) < min_obs:
            continue
        sp, ep = np.array(pw[:3]), np.array(pw[3:6])
        ln = np.linalg.norm(ep - sp)
        if ln < min_length:
            continue
        raw.append((ln, sp, ep))

    if not raw:
        return None

    # per-map percentile filter
    if top_pct < 100:
        lengths = np.array([r[0] for r in raw])
        thresh = float(np.percentile(lengths, 100 - top_pct))
        raw = [r for r in raw if r[0] >= thresh]

    pts, segs = [], []
    for _, sp, ep in raw:
        i = len(pts)
        pts += [sp.tolist(), ep.tolist()]
        segs.append([i, i + 1])
    if not segs:
        return None
    ls = o3d.geometry.LineSet()
    ls.points = o3d.utility.Vector3dVector(np.array(pts))
    ls.lines  = o3d.utility.Vector2iVector(np.array(segs))
    ls.paint_uniform_color(color)
    return ls


def make_point_cloud(data, max_pts=6000):
    pts = []
    for lm in data.get("landmarks", {}).values():
        pw = lm.get("pos_w")
        if pw and len(pw) >= 3:
            pts.append(pw[:3])
    if not pts:
        return None
    pts = np.array(pts)
    if len(pts) > max_pts:
        idx = np.random.choice(len(pts), max_pts, replace=False)
        pts = pts[idx]
    pc = o3d.geometry.PointCloud()
    pc.points = o3d.utility.Vector3dVector(pts)
    pc.paint_uniform_color([0.75, 0.75, 0.75])
    return pc


def make_trajectory(data, color):
    poses = []
    for kf in data.get("keyframes", {}).values():
        t_cw = np.array(kf["trans_cw"])
        R_cw = Rotation.from_quat(np.array(kf["rot_cw"])).as_matrix()
        poses.append((-R_cw.T @ t_cw, kf["ts"]))
    if len(poses) < 2:
        return None
    poses.sort(key=lambda x: x[1])
    cam_pos = np.array([p[0] for p in poses])
    traj = o3d.geometry.LineSet()
    traj.points = o3d.utility.Vector3dVector(cam_pos)
    traj.lines  = o3d.utility.Vector2iVector(
        [[i, i + 1] for i in range(len(cam_pos) - 1)])
    traj.paint_uniform_color([c * 0.55 for c in color])
    return traj


def _show(geoms, title, width=1280, height=800, left=50, top=50, line_width=3):
    """Open an Open3D window with a forced line width."""
    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name=title, width=width, height=height,
                      left=left, top=top)
    for g in geoms:
        vis.add_geometry(g)
    ro = vis.get_render_option()
    ro.line_width = float(line_width)
    ro.point_size = 2.0
    ro.background_color = np.array([0.05, 0.05, 0.05])
    vis.run()
    vis.destroy_window()


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("dbs", nargs="*", default=[DB_DEFAULT])
    ap.add_argument("--single", action="store_true",
                    help="One window per map (sequential)")
    ap.add_argument("--top-pct", type=int, default=100,
                    help="Keep only longest top-N%% lines per map (default: 100 = all)")
    ap.add_argument("--min-length", type=float, default=0.05,
                    help="Minimum 3D line length in metres (default: 0.05)")
    ap.add_argument("--min-obs", type=int, default=2,
                    help="Minimum n_fnd observations (default: 2)")
    args = ap.parse_args()

    paths = args.dbs
    single = args.single
    top_pct = args.top_pct
    min_length = args.min_length
    min_obs = args.min_obs

    if single or len(paths) == 1:
        # one window per map, positioned across the screen
        cols, rows = 3, 2
        win_w, win_h = 640, 480
        for i, path in enumerate(paths):
            color = MAP_COLORS[i % len(MAP_COLORS)]
            print(f"Loading: {path.split('/')[-1]}")
            data = load_db(path)
            n_lines = len(data.get("landmarks_line", {}))
            n_kfs   = len(data.get("keyframes", {}))
            print(f"  {n_lines} lines | {n_kfs} keyframes")

            geoms = []
            ls = make_lineset(data, color, min_length=min_length,
                              min_obs=min_obs, top_pct=top_pct)
            if ls:
                print(f"  → {len(ls.lines)} after filtering")
                geoms.append(ls)
            traj = make_trajectory(data, color)
            if traj: geoms.append(traj)
            geoms.append(o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.2))

            col = i % cols
            row = i // cols
            left = col * (win_w + 4)
            top  = row * (win_h + 28)
            parts = path.replace("\\", "/").split("/")
            # Include dataset/scene/filename in title
            scene_label = "/".join(parts[-3:]).replace(".db", "")
            title = f"{scene_label}  top{top_pct}%" if top_pct < 100 else scene_label
            _show(geoms, title, win_w, win_h, left, top, line_width=3)
        return

    # default: all maps in one window
    geoms = []
    for i, path in enumerate(paths):
        color = MAP_COLORS[i % len(MAP_COLORS)]
        print(f"Loading [{i+1}]: {path.split('/')[-1]}")
        data = load_db(path)
        n_lines = len(data.get("landmarks_line", {}))
        n_pts   = len(data.get("landmarks", {}))
        n_kfs   = len(data.get("keyframes", {}))
        print(f"  {n_lines} lines  |  {n_pts} points  |  {n_kfs} keyframes  | color={color}")

        ls = make_lineset(data, color, min_length=min_length,
                          min_obs=min_obs, top_pct=top_pct)
        if ls:
            print(f"  → {len(ls.lines)} after filtering")
            geoms.append(ls)
        traj = make_trajectory(data, color)
        if traj: geoms.append(traj)

    if not geoms:
        print("Nothing to show.")
        return

    geoms.append(o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.2))
    title = "Line Cloud — " + ", ".join(p.split("/")[-1] for p in paths)
    print("\nControls: left-drag=rotate  ctrl+drag=pan  scroll=zoom  "
          "ctrl+±=line width  R=reset  Q=quit")
    _show(geoms, title, 1280, 800, line_width=3)
    print("done")


if __name__ == "__main__":
    main()
