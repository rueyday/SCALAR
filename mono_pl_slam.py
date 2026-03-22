import sys, os, glob, time
import cv2
import numpy as np
import torch
import open3d as o3d
from pathlib import Path
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parent
sys.path.append(str(ROOT / "GlueStick"))
from gluestick.models.two_view_pipeline import TwoViewPipeline

DATA_PATH  = Path("/home/rueyday/Downloads/chess/seq-01")
OUT_DIR    = Path("./mono_pl_slam_results")
WEIGHTS    = ROOT / "GlueStick/resources/weights/checkpoint_GlueStick_MD.tar"

FX, FY, CX, CY = 585.0, 585.0, 320.0, 240.0
K = np.array([[FX, 0, CX], [0, FY, CY], [0, 0, 1]], dtype=np.float64)

# Pose-estimation thresholds
ESSENTIAL_THRESHOLD = 1.5   # pixels (RANSAC inlier threshold)
MIN_INLIERS         = 30    # reject frame if fewer inliers

# Triangulation: discard points too close / too far
TRI_NEAR = 0.05   # m (relative scale)
TRI_FAR  = 50.0   # m (relative scale)
MAX_FRAMES = 200

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# ─────────────────────────────────────────────────────────────────────────────

OUT_DIR.mkdir(parents=True, exist_ok=True)
print(f"Device: {DEVICE.upper()}")

# ── Load GlueStick pipeline ───────────────────────────────────────────────────
gs_conf = {
    'name': 'two_view_pipeline',
    'use_lines': True,
    'extractor': {'name': 'wireframe'},
    'matcher': {
        'name': 'gluestick',
        'weights': str(WEIGHTS),
    },
}
pipeline = TwoViewPipeline(gs_conf).to(DEVICE).eval()
print("GlueStick loaded.")

# ── Dataset ───────────────────────────────────────────────────────────────────
image_paths = sorted(DATA_PATH.glob("frame-*.color.png"))
image_paths = image_paths[:MAX_FRAMES]
N = len(image_paths)
print(f"Found {N} frames to process.")

# ── Helper: load a frame as (BGR, gray, normalised tensor) ───────────────────
def load_frame(path):
    bgr  = cv2.imread(str(path), cv2.IMREAD_COLOR)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    t    = torch.from_numpy(gray).float()[None, None].to(DEVICE) / 255.0
    return bgr, gray, t

# ── Helper: rotation matrix → quaternion (xyzw) ──────────────────────────────
def rot_to_quat(R):
    r = Rotation.from_matrix(R)
    q = r.as_quat()  # (x, y, z, w)
    return q

# ── Helper: DLT triangulation of a single 3-D point ─────────────────────────
def triangulate_point(u0, u1, P0, P1):
    """DLT: u0=(x,y) in image0, u1=(x,y) in image1. P0/P1 are (3,4)."""
    A = np.array([
        u0[0] * P0[2] - P0[0],
        u0[1] * P0[2] - P0[1],
        u1[0] * P1[2] - P1[0],
        u1[1] * P1[2] - P1[1],
    ])
    _, _, Vt = np.linalg.svd(A)
    X = Vt[-1]
    if abs(X[3]) < 1e-10:
        return None
    return X[:3] / X[3]

# ── Helper: cheirality — point in front of camera? ──────────────────────────
def in_front(pt3d, T_cw):
    """T_cw is (4,4) camera-to-world; returns True if pt3d is in front."""
    T_wc  = np.linalg.inv(T_cw)          # world-to-camera
    pc    = T_wc[:3, :3] @ pt3d + T_wc[:3, 3]
    return pc[2] > 0.0

# ── Main SLAM loop ────────────────────────────────────────────────────────────
# poses[i] = (4,4) camera-to-world for frame i; None if tracking failed
poses       = [np.eye(4)]               # frame 0 = world origin
world_lines = []                        # list of (p1_3d, p2_3d) float32
_, _, prev_t = load_frame(image_paths[0])
T_global      = np.eye(4, dtype=np.float64)  # accumulated camera-to-world

print(f"\nRunning monocular PL-SLAM on {N} frames …")
t_start = time.time()

for idx in range(1, N):
    _, _, curr_t = load_frame(image_paths[idx])

    with torch.no_grad():
        pred = pipeline({'image0': prev_t, 'image1': curr_t})

    # ── 1. Point correspondences → Essential matrix → relative pose ───────
    kp0 = pred['keypoints0'][0].cpu().numpy()   # (M, 2)  x, y
    kp1 = pred['keypoints1'][0].cpu().numpy()
    m0  = pred['matches0'][0].cpu().numpy()     # (M,) index into kp1, -1=no match

    valid  = m0 >= 0
    pts0   = kp0[valid]
    pts1   = kp1[m0[valid]]

    pose_ok = False
    if len(pts0) >= MIN_INLIERS:
        E, mask_E = cv2.findEssentialMat(
            pts0, pts1, K,
            method=cv2.RANSAC,
            prob=0.9999,
            threshold=ESSENTIAL_THRESHOLD,
        )
        if E is not None and mask_E is not None and mask_E.sum() >= MIN_INLIERS:
            n_inliers, R, t_vec, mask_pose = cv2.recoverPose(
                E, pts0, pts1, K, mask=mask_E.copy()
            )
            if n_inliers >= MIN_INLIERS:
                # Relative transform: current frame expressed in previous frame
                T_rel = np.eye(4)
                T_rel[:3, :3] = R
                T_rel[:3,  3] = t_vec.ravel()  # unit-norm translation
                # Chain: T_global is prev camera-to-world
                # New camera-to-world = T_global @ inv(T_rel)
                T_global = T_global @ np.linalg.inv(T_rel)
                pose_ok  = True

    if not pose_ok:
        # Tracking lost: hold last pose
        T_global = poses[-1].copy()

    poses.append(T_global.copy())

    # ── 2. Line triangulation ─────────────────────────────────────────────
    lines0   = pred.get('lines0', None)
    lines1   = pred.get('lines1', None)
    lm0      = pred.get('line_matches0', None)

    if pose_ok and lines0 is not None and lines1 is not None and lm0 is not None:
        l0_np  = lines0[0].cpu().numpy()    # (L0, 2, 2)  endpoint (x,y) pairs
        l1_np  = lines1[0].cpu().numpy()    # (L1, 2, 2)
        lm_np  = lm0[0].cpu().numpy()       # (L0,)  index into l1, -1=unmatched

        T_prev = poses[-2]
        T_curr = poses[-1]

        # Projection matrices: world → image  (3×4)
        P0_mat = K @ np.linalg.inv(T_prev)[:3]
        P1_mat = K @ np.linalg.inv(T_curr)[:3]

        for li, lj in enumerate(lm_np):
            if lj < 0 or lj >= len(l1_np):
                continue

            # Triangulate both endpoints independently
            a0, b0 = l0_np[li, 0], l0_np[li, 1]   # (x,y) in image0
            a1, b1 = l1_np[lj, 0], l1_np[lj, 1]   # (x,y) in image1

            pt_a = triangulate_point(a0, a1, P0_mat, P1_mat)
            pt_b = triangulate_point(b0, b1, P0_mat, P1_mat)

            if pt_a is None or pt_b is None:
                continue

            # Depth-range filter (in relative scale)
            # Check depth in the previous camera frame
            def cam_depth(pt, T_cw):
                T_wc = np.linalg.inv(T_cw)
                return (T_wc[:3, :3] @ pt + T_wc[:3, 3])[2]

            da0 = cam_depth(pt_a, T_prev)
            db0 = cam_depth(pt_b, T_prev)
            da1 = cam_depth(pt_a, T_curr)
            db1 = cam_depth(pt_b, T_curr)

            if not (TRI_NEAR < da0 < TRI_FAR and TRI_NEAR < db0 < TRI_FAR and
                    TRI_NEAR < da1 < TRI_FAR and TRI_NEAR < db1 < TRI_FAR):
                continue

            # Segment length sanity check (avoid degenerate zero-length lines)
            if np.linalg.norm(pt_a - pt_b) < 1e-4:
                continue

            world_lines.append((pt_a.astype(np.float32),
                                pt_b.astype(np.float32)))

    prev_t = curr_t

    if idx % 50 == 0:
        elapsed = time.time() - t_start
        print(f"  Frame {idx:5d}/{N}  |  lines 3D: {len(world_lines):,}  "
              f"|  {elapsed:.1f}s elapsed")

total_time = time.time() - t_start
print(f"\nFinished {N} frames in {total_time:.1f}s  ({N/total_time:.1f} fps avg)")
print(f"3-D line segments collected: {len(world_lines):,}")

#   Each line: timestamp tx ty tz qx qy qz qw
tum_path = OUT_DIR / "trajectory_TUM.txt"
with open(tum_path, "w") as f:
    f.write("# timestamp tx ty tz qx qy qz qw\n")
    for i, T in enumerate(poses):
        ts    = i / 30.0      # synthetic 30 fps
        t_vec = T[:3, 3]
        q     = rot_to_quat(T[:3, :3])   # (x, y, z, w)
        f.write(f"{ts:.6f} "
                f"{t_vec[0]:.6f} {t_vec[1]:.6f} {t_vec[2]:.6f} "
                f"{q[0]:.6f} {q[1]:.6f} {q[2]:.6f} {q[3]:.6f}\n")
print(f"✓ Trajectory saved  → {tum_path}  ({len(poses)} poses)")

if world_lines:
    print("\nPreparing Open3D Visualization...")
    pts_l = []
    edges_l = []
    
    for j, (p1, p2) in enumerate(world_lines):
        pts_l.extend([p1.astype(np.float64), p2.astype(np.float64)])
        edges_l.append([2 * j, 2 * j + 1])

    # Create LineSet object
    line_set = o3d.geometry.LineSet()
    line_set.points = o3d.utility.Vector3dVector(np.array(pts_l))
    line_set.lines = o3d.utility.Vector2iVector(np.array(edges_l))
    
    # Paint it bright green as requested
    line_set.paint_uniform_color([0.0, 1.0, 0.0])

    # Add a coordinate frame so you can see the world origin
    coord_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.5, origin=[0, 0, 0])

    print("Launching Visualizer...")
    o3d.visualization.draw_geometries(
        [line_set, coord_frame],
        window_name="GlueStick — Monocular World-Space Line Set",
        width=1280,
        height=720,
    )
else:
    print("⚠ No lines were triangulated. Visualization skipped.")
