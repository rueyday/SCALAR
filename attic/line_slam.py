"""
line_slam_realtime.py
=====================
Run Structure-PLP-SLAM and visualise the growing line map in real-time.

The SLAM binary publishes its 3-D line landmarks, keyframe poses, and
factor graph edges over ZMQ every --zmq-interval seconds.  This script
subscribes, decodes the msgpack payload, and shows three views:

  • Open3D 3-D window  — line map (plasma by obs count) + factor graph
                         (blue = spanning-tree edges, orange = loop closures,
                          green sphere = current camera)
  • OpenCV window      — current RGB frame being tracked

Usage:
  TUM_DIR=test_data/seq02 \\
  /path/to/envs/depth_anything/bin/python line_slam.py

Env vars (all optional):
  TUM_DIR        Pre-prepared TUM dataset.  Default: test_data/seq02
  CONFIG         Camera YAML.               Default: replica_mono.yaml
  MAP_DB         Output map DB.             Default: Structure-PLP-SLAM/slam_map.db
  ZMQ_ENDPOINT   ZMQ address for SLAM publisher.  Default: tcp://localhost:5557
  ZMQ_INTERVAL   How often SLAM publishes (sec).  Default: 3
  ZMQ_FPS        Publish rate used on the SLAM side (frames/s).  Default: 15
"""

import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import cv2
import msgpack
import numpy as np
import open3d as o3d

# ── Config ─────────────────────────────────────────────────────────────────────
ROOT     = Path(__file__).resolve().parent
SLAM_DIR = ROOT / "Structure-PLP-SLAM"
SLAM_BIN = SLAM_DIR / "build" / "run_tum_rgbd_slam_with_line"
VOCAB    = SLAM_DIR / "orb_vocab" / "orb_vocab.dbow2"

TUM_DIR      = Path(os.environ.get("TUM_DIR",   "test_data/seq02"))
CONFIG       = Path(os.environ.get("CONFIG",    str(ROOT / "replica_mono.yaml")))
MAP_DB       = Path(os.environ.get("MAP_DB",    str(SLAM_DIR / "slam_map.db")))
ZMQ_ENDPOINT = os.environ.get("ZMQ_ENDPOINT",  "tcp://localhost:5557")
ZMQ_BIND     = os.environ.get("ZMQ_BIND",      "tcp://*:5557")
ZMQ_INTERVAL = float(os.environ.get("ZMQ_INTERVAL", "3"))
FPS          = float(os.environ.get("ZMQ_FPS",      "15"))

# ── Prepare TUM dataset at target FPS ─────────────────────────────────────────
def ensure_dataset(tum_dir: Path, fps: float) -> tuple[Path, list]:
    import tempfile
    rgb_txt = tum_dir / "rgb.txt"
    entries = [l.split() for l in open(rgb_txt) if not l.startswith("#") and l.strip()]

    staging = Path(tempfile.mkdtemp(prefix="slam_rt_"))
    (staging / "rgb").symlink_to(tum_dir.resolve() / "rgb")

    with open(staging / "rgb.txt", "w") as f:
        f.write("# color images\n# timestamp filename\n#\n")
        for i, (_, name) in enumerate(entries):
            f.write(f"{i/fps:.6f} {name}\n")

    with open(staging / "depth.txt", "w") as f:
        f.write("# depth images\n# timestamp filename\n#\n")
        for i, (_, name) in enumerate(entries):
            f.write(f"{i/fps:.6f} {name}\n")

    print(f"[dataset] {len(entries)} frames at {fps} fps  →  {staging}")
    return staging, entries          # entries: [(orig_ts, rel_path), ...]


# ── SLAM subprocess ────────────────────────────────────────────────────────────
def run_slam_subprocess(tum_dir, config, map_db, zmq_bind, zmq_interval):
    cmd = [
        str(SLAM_BIN),
        "-v", str(VOCAB),
        "-d", str(tum_dir.resolve()),
        "-c", str(config.resolve()),
        "--auto-term",
        "--eval-log",
        "-p", str(map_db.resolve()),
        f"--zmq-endpoint={zmq_bind}",
        f"--zmq-interval={zmq_interval}",
    ]
    env = os.environ.copy()
    conda_lib = str(Path(sys.executable).parent.parent / "lib")
    env["LD_LIBRARY_PATH"] = conda_lib + ":" + env.get("LD_LIBRARY_PATH", "")

    print(f"[slam] starting:  {' '.join(cmd[-6:])}")
    return subprocess.Popen(cmd, cwd=str(SLAM_DIR), env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True)


# ── ZMQ subscriber thread ──────────────────────────────────────────────────────
_lock     = threading.Lock()
_payload  = {}          # {"lines": [...], "keyframes": [...], "edges": [...], ...}
_new_data = threading.Event()
_stop     = threading.Event()


def zmq_recv_thread(endpoint: str):
    import zmq
    ctx  = zmq.Context()
    sock = ctx.socket(zmq.SUB)
    sock.connect(endpoint)
    sock.setsockopt(zmq.SUBSCRIBE, b"")
    sock.setsockopt(zmq.RCVTIMEO, 500)
    print(f"[zmq] subscribed to {endpoint}")

    while not _stop.is_set():
        try:
            raw = sock.recv()
        except Exception:
            continue
        try:
            data = msgpack.unpackb(raw, raw=False)
        except Exception as e:
            print(f"[zmq] decode error: {e}")
            continue

        # Support old format (plain list of lines) and new format (dict)
        if isinstance(data, list):
            data = {"lines": data, "keyframes": [], "edges": [], "loops": []}

        with _lock:
            _payload.clear()
            _payload.update(data)
        _new_data.set()
        n_l  = len(data.get("lines", []))
        n_kf = len(data.get("keyframes", []))
        print(f"[zmq] {n_l} lines  {n_kf} keyframes")

    sock.close()
    ctx.term()


# ── Open3D geometry helpers ────────────────────────────────────────────────────
def _build_lineset(lines: list) -> o3d.geometry.LineSet:
    import matplotlib.cm as cm
    ls = o3d.geometry.LineSet()
    if not lines:
        return ls

    obs = np.array([seg.get("num_obs", 1) for seg in lines], dtype=float)
    obs_range = max(obs.ptp(), 1.0)
    cmap = cm.plasma

    pts, idx, colors = [], [], []
    for i, seg in enumerate(lines):
        sp = np.array(seg["sp"], dtype=float)
        ep = np.array(seg["ep"], dtype=float)
        if np.linalg.norm(ep - sp) < 0.01:
            continue
        base = len(pts)
        pts.extend([sp, ep])
        idx.append([base, base + 1])
        c = np.array(cmap((obs[i] - obs.min()) / obs_range)[:3])
        colors.extend([c, c])

    if pts:
        ls.points = o3d.utility.Vector3dVector(np.array(pts))
        ls.lines  = o3d.utility.Vector2iVector(np.array(idx))
        ls.colors = o3d.utility.Vector3dVector(np.array(colors))
    return ls


def _build_factor_graph(keyframes: list, edges: list, loops: list):
    """Return (graph LineSet, loop LineSet, cam sphere TriangleMesh)."""
    if not keyframes:
        return o3d.geometry.LineSet(), o3d.geometry.LineSet()

    # Build id → position index map
    id2idx = {}
    pts = []
    for kf in keyframes:
        id2idx[kf["id"]] = len(pts)
        pts.append(np.array(kf["pos"], dtype=float))
    pts = np.array(pts)

    # Spanning-tree edges — blue
    graph_ls = o3d.geometry.LineSet()
    if edges:
        valid = [(id2idx[a], id2idx[b])
                 for a, b in edges
                 if a in id2idx and b in id2idx]
        if valid:
            graph_ls.points = o3d.utility.Vector3dVector(pts)
            graph_ls.lines  = o3d.utility.Vector2iVector(np.array(valid))
            graph_ls.paint_uniform_color([0.2, 0.5, 1.0])

    # Loop-closure edges — orange
    loop_ls = o3d.geometry.LineSet()
    if loops:
        valid_l = [(id2idx[a], id2idx[b])
                   for a, b in loops
                   if a in id2idx and b in id2idx]
        if valid_l:
            loop_ls.points = o3d.utility.Vector3dVector(pts)
            loop_ls.lines  = o3d.utility.Vector2iVector(np.array(valid_l))
            loop_ls.paint_uniform_color([1.0, 0.55, 0.1])

    return graph_ls, loop_ls


def _cam_sphere(pos, radius=0.05):
    sphere = o3d.geometry.TriangleMesh.create_sphere(radius=radius, resolution=8)
    sphere.translate(pos)
    sphere.paint_uniform_color([0.1, 0.9, 0.2])
    sphere.compute_vertex_normals()
    return sphere


# ── RGB frame display thread ───────────────────────────────────────────────────
def rgb_display_thread(staging_dir: Path, entries: list, slam_start: float, fps: float):
    """Show the RGB frame corresponding to the current SLAM time in an OpenCV window."""
    win = "RGB feed"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 640, 360)

    n = len(entries)
    while not _stop.is_set():
        elapsed = time.time() - slam_start
        idx = min(int(elapsed * fps), n - 1)
        _, rel_path = entries[idx]

        img_path = str(TUM_DIR.resolve() / rel_path)
        frame = cv2.imread(img_path)
        if frame is not None:
            # Overlay frame counter
            cv2.putText(frame, f"frame {idx}/{n-1}", (10, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.imshow(win, frame)

        key = cv2.waitKey(max(1, int(1000 / fps)))
        if key == ord('q') or _stop.is_set():
            break


# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    staging_dir, entries = ensure_dataset(TUM_DIR, FPS)

    slam_proc   = run_slam_subprocess(staging_dir, CONFIG, MAP_DB, ZMQ_BIND, ZMQ_INTERVAL)
    slam_start  = time.time()

    recv_thread = threading.Thread(target=zmq_recv_thread, args=(ZMQ_ENDPOINT,), daemon=True)
    recv_thread.start()

    rgb_thread = threading.Thread(target=rgb_display_thread,
                                   args=(staging_dir, entries, slam_start, FPS),
                                   daemon=True)
    rgb_thread.start()

    # ── Open3D window ──────────────────────────────────────────────
    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name="Line map + Factor graph  (Q to quit)",
                      width=1400, height=900)
    ro = vis.get_render_option()
    ro.background_color = np.array([0.08, 0.08, 0.08])
    ro.line_width        = 2.5
    ro.point_size        = 4.0

    coord = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.3)
    vis.add_geometry(coord)

    # Placeholder geometries updated in-place each tick
    ls_lines   = o3d.geometry.LineSet()   # line landmarks
    ls_graph   = o3d.geometry.LineSet()   # spanning-tree edges
    ls_loops   = o3d.geometry.LineSet()   # loop-closure edges
    vis.add_geometry(ls_lines)
    vis.add_geometry(ls_graph)
    vis.add_geometry(ls_loops)

    # Camera marker — replaced each update (sphere can't be updated in place easily)
    cam_sphere_geom = [None]

    def _update_geom(geom, new_geom):
        geom.points = new_geom.points
        geom.lines  = new_geom.lines
        geom.colors = new_geom.colors
        vis.update_geometry(geom)

    first_update   = True
    slam_done      = False

    print("\n[viewer] open")
    print("  plasma   = line landmarks (bright = many observations)")
    print("  blue     = factor graph (spanning tree)")
    print("  orange   = loop-closure edges")
    print("  green    = current camera position")
    print("  OpenCV   = live RGB feed\n")

    while True:
        if _new_data.is_set():
            _new_data.clear()
            with _lock:
                snap = dict(_payload)

            lines     = snap.get("lines",     [])
            keyframes = snap.get("keyframes", [])
            edges     = snap.get("edges",     [])
            loops     = snap.get("loops",     [])
            cam_pos   = snap.get("cam_pos",   None)

            # Update line map
            _update_geom(ls_lines, _build_lineset(lines))

            # Update factor graph
            new_graph, new_loops = _build_factor_graph(keyframes, edges, loops)
            _update_geom(ls_graph, new_graph)
            _update_geom(ls_loops, new_loops)

            # Update camera sphere
            if cam_pos is not None:
                new_sphere = _cam_sphere(np.array(cam_pos, dtype=float))
                if cam_sphere_geom[0] is not None:
                    vis.remove_geometry(cam_sphere_geom[0], reset_bounding_box=False)
                cam_sphere_geom[0] = new_sphere
                vis.add_geometry(new_sphere, reset_bounding_box=False)

            if first_update and lines:
                vis.reset_view_point(True)
                first_update = False

            print(f"[viewer] {len(lines)} lines  {len(keyframes)} KFs  "
                  f"{len(edges)} edges  {len(loops)} loops")

        if not vis.poll_events():
            print("[viewer] window closed")
            break
        vis.update_renderer()

        if not slam_done and slam_proc.poll() is not None:
            slam_done = True
            for line in slam_proc.stdout:
                if any(k in line for k in ["median", "mean", "keyframe", "landmark"]):
                    print("[slam]", line.rstrip())
            print("[slam] finished — keeping viewer open (Q to quit)")

        time.sleep(1 / 30)

    _stop.set()
    if slam_proc.poll() is None:
        slam_proc.terminate()

    # Let the RGB thread finish before we destroy OpenCV/Open3D contexts
    rgb_thread.join(timeout=2.0)

    # Save final line map
    with _lock:
        snap = dict(_payload)
    final_lines = snap.get("lines", [])
    if final_lines:
        sp = np.array([s["sp"] for s in final_lines], dtype=np.float32)
        ep = np.array([s["ep"] for s in final_lines], dtype=np.float32)
        out = f"slam_lines_{TUM_DIR.stem}.npy"
        np.save(out, {"sp": sp, "ep": ep}, allow_pickle=True)
        print(f"[save] {len(final_lines)} lines → {out}")
    else:
        print("[warn] no SLAM lines received")

    cv2.destroyAllWindows()
    vis.destroy_window()


if __name__ == "__main__":
    main()
