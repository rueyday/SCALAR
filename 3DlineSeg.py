import sys
import os
import cv2
import torch
import numpy as np
import open3d as o3d
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.append(str(ROOT / "GlueStick"))
from gluestick.models.two_view_pipeline import TwoViewPipeline
from depth_anything_3.api import DepthAnything3

DATA_PATH      = Path("/home/rueyday/Downloads/chess/seq-01")
EXPORT_PATH    = Path("./da3_gluestick_results")
FRAMES_TO_USE  = 50
VOXEL_SIZE     = 0.01       # metres — point cloud downsample
DEPTH_NEAR     = 0.05       # metres
DA3_MODEL_NAME = "depth-anything/DA3NESTED-GIANT-LARGE"
GLUESTICK_WEIGHTS = ROOT / "GlueStick/resources/weights/checkpoint_GlueStick_MD.tar"

EXPORT_PATH.mkdir(parents=True, exist_ok=True)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE.upper()}")

image_paths = sorted(
    str(DATA_PATH / f) for f in os.listdir(DATA_PATH) if f.endswith(".color.png")
)[:FRAMES_TO_USE]

assert len(image_paths) > 0, f"No .color.png files found in {DATA_PATH}"
print(f"Found {len(image_paths)} RGB frames.")
print(f"\nLoading DA3 model: {DA3_MODEL_NAME}")
da3 = DepthAnything3.from_pretrained(DA3_MODEL_NAME).to(DEVICE)

print("Running DA3 inference on RGB frames…")
prediction = da3.inference(
    image=image_paths,
    use_ray_pose=True   # globally-aligned metric output
)

def to_np(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.array(x)

all_depths      = to_np(prediction.depth)            # (N, H, W)
_extrinsics_raw = to_np(prediction.extrinsics)       # (N, 3|4, 4)
K_raw           = to_np(prediction.intrinsics)       # (3,3) or (N,3,3)
raw_colors      = to_np(prediction.processed_images) # (N, 3, H, W)

N, H, W = all_depths.shape
print(f"DA3 output — {N} frames, {H}×{W} px")

# ── Normalise extrinsics → (N, 4, 4) ──────────────────────────────────────────
if _extrinsics_raw.ndim == 2:
    _extrinsics_raw = np.tile(_extrinsics_raw[None], (N, 1, 1))

if _extrinsics_raw.shape[-2:] == (3, 4):
    bottom = np.zeros((N, 1, 4), dtype=_extrinsics_raw.dtype)
    bottom[:, 0, 3] = 1.0
    all_extrinsics = np.concatenate([_extrinsics_raw, bottom], axis=1)
    print("Padded extrinsics (3×4) → (4×4)")
elif _extrinsics_raw.shape[-2:] == (4, 4):
    all_extrinsics = _extrinsics_raw
    print("Extrinsics already (4×4)")
else:
    raise ValueError(f"Unexpected extrinsics shape: {_extrinsics_raw.shape}")

# ── Intrinsics → (N, 3, 3) ────────────────────────────────────────────────────
K_np = K_raw if K_raw.ndim == 3 else np.tile(K_raw[None], (N, 1, 1))   # (N,3,3)

# ── Detect extrinsic convention (camera-to-world vs world-to-camera) ──────────
ratios = []
for i in range(min(5, N)):
    t_norm = np.linalg.norm(all_extrinsics[i, :3, 3])
    if t_norm > 1e-6:
        ratios.append(t_norm)

USE_INVERSE = False   # default: camera-to-world
if len(ratios) >= 2:
    # DA3 typically outputs c2w; if the first frame is the identity origin
    # (norm ≈ 0) that is fine — we don't invert.
    # A heuristic: if ALL norms are tiny the output is w2c.
    if np.median(ratios) < 0.01:
        USE_INVERSE = True
        print("⚠  Detected world-to-camera convention — will invert extrinsics.")
    else:
        print(f"✓  Camera-to-world convention (median |t| = {np.median(ratios):.4f} m).")

def cam_to_world(idx: int) -> np.ndarray:
    """Return (4,4) camera-to-world matrix for frame idx."""
    T = all_extrinsics[idx]
    return np.linalg.inv(T) if USE_INVERSE else T

# ═══════════════════════════════════════════════════════════════════════════════
# 3. GlueStick — Line Detection
# ═══════════════════════════════════════════════════════════════════════════════
print(f"\nLoading GlueStick…")
gs_conf = {
    'name': 'two_view_pipeline',
    'use_lines': True,
    'extractor': {'name': 'wireframe'},
    'matcher': {
        'name': 'gluestick',
        'weights': str(GLUESTICK_WEIGHTS),
    },
}
pipeline = TwoViewPipeline(gs_conf).to(DEVICE).eval()

# ── Adaptive depth far-clip from DA3 data ─────────────────────────────────────
valid_d = all_depths[all_depths > 0]
DEPTH_FAR = float(np.quantile(valid_d, 0.990))
print(f"Depth clip: {DEPTH_NEAR:.3f} – {DEPTH_FAR:.3f} m")

# ── Per-frame line lifting ─────────────────────────────────────────────────────
all_world_lines  = []   # list of (p1_world, p2_world)  — float32 (3,) each
all_line_colors  = []   # RGB colour sampled at midpoint  — float32 (3,) each

print(f"\nLifting lines from {N} frames…")
for i in range(N):
    depth_m = all_depths[i]          # (H, W)  metres
    K_i     = K_np[i]                # (3, 3)
    T_cw    = cam_to_world(i)        # (4, 4)  camera-to-world

    fx, fy = K_i[0, 0], K_i[1, 1]
    cx, cy = K_i[0, 2], K_i[1, 2]

    # ── Read and pre-process the DA3-resized colour frame ──────────────────
    # DA3 may return (N, 3, H, W) or (N, H, W, 3) — handle both
    frame = raw_colors[i]
    if frame.ndim == 3 and frame.shape[0] == 3:   # (3, H, W) → (H, W, 3)
        frame = frame.transpose(1, 2, 0)
    rgb_hwc = (frame * 255).clip(0, 255).astype(np.uint8)
    gray    = cv2.cvtColor(rgb_hwc, cv2.COLOR_RGB2GRAY)
    img_t   = torch.from_numpy(gray).float()[None, None].to(DEVICE) / 255.0

    with torch.no_grad():
        pred = pipeline({'image0': img_t, 'image1': img_t})

    lines_2d = pred['lines0'][0].cpu().numpy()   # (L, 2, 2)  [pt1, pt2] in (x,y)

    for line in lines_2d:
        p1_2d, p2_2d = line[0], line[1]

        u1 = int(np.clip(round(p1_2d[0]), 0, W - 1))
        v1 = int(np.clip(round(p1_2d[1]), 0, H - 1))
        u2 = int(np.clip(round(p2_2d[0]), 0, W - 1))
        v2 = int(np.clip(round(p2_2d[1]), 0, H - 1))

        d1 = depth_m[v1, u1]
        d2 = depth_m[v2, u2]

        if not (DEPTH_NEAR < d1 < DEPTH_FAR and DEPTH_NEAR < d2 < DEPTH_FAR):
            continue

        def back_project(u, v, d):
            xc = (u - cx) * d / fx
            yc = (v - cy) * d / fy
            return T_cw @ np.array([xc, yc, d, 1.0])

        p1w = back_project(u1, v1, d1)[:3]
        p2w = back_project(u2, v2, d2)[:3]
        all_world_lines.append((p1w.astype(np.float32),
                                p2w.astype(np.float32)))

        # Colour from midpoint pixel
        um = int(np.clip(round((u1 + u2) / 2), 0, W - 1))
        vm = int(np.clip(round((v1 + v2) / 2), 0, H - 1))
        f = raw_colors[i]; color = (f[:, vm, um] if f.shape[0] == 3 else f[vm, um]).clip(0, 1)  # (3,)
        all_line_colors.append(color.astype(np.float32))

print(f"Lifted {len(all_world_lines):,} line segments.")

# ═══════════════════════════════════════════════════════════════════════════════
# 4. Build Open3D LineSet and save
# ═══════════════════════════════════════════════════════════════════════════════
if all_world_lines:
    pts_l, edges_l, colors_l = [], [], []
    for j, ((p1, p2), col) in enumerate(zip(all_world_lines, all_line_colors)):
        pts_l.extend([p1, p2])
        edges_l.append([2 * j, 2 * j + 1])
        colors_l.append(col)   # one colour per edge

    line_set = o3d.geometry.LineSet()
    line_set.points = o3d.utility.Vector3dVector(np.array(pts_l, dtype=np.float64))
    line_set.lines  = o3d.utility.Vector2iVector(np.array(edges_l))
    line_set.colors = o3d.utility.Vector3dVector(np.array(colors_l, dtype=np.float64))

    line_ply = str(EXPORT_PATH / "lines_metric.ply")
    o3d.io.write_line_set(line_ply, line_set)
    print(f"✓ Line set saved  → {line_ply}")
else:
    line_set = None
    print("⚠  No valid lines — line set skipped.")

# ═══════════════════════════════════════════════════════════════════════════════
# 5. Point Cloud — vectorised GPU back-projection (from DA3 depth)
# ═══════════════════════════════════════════════════════════════════════════════
print(f"\nLifting {N} frames to metric 3D point cloud on {DEVICE.upper()}…")

# Per-frame colour normalisation — handle (N,3,H,W) or (N,H,W,3)
_rc = torch.from_numpy(raw_colors).to(DEVICE).float()
colors_t = _rc.permute(0, 2, 3, 1) if _rc.shape[1] == 3 else _rc  # -> (N,H,W,3)
c_min = colors_t.flatten(1).min(dim=1).values[:, None, None, None]
c_max = colors_t.flatten(1).max(dim=1).values[:, None, None, None]
colors_t = ((colors_t - c_min) / (c_max - c_min + 1e-8)).clamp(0, 1)

depth_t = torch.from_numpy(all_depths).to(DEVICE)   # (N, H, W)

# Build (N, 4, 4) camera-to-world tensors
if USE_INVERSE:
    T_all = torch.linalg.inv(
        torch.from_numpy(all_extrinsics).float().to(DEVICE))
else:
    T_all = torch.from_numpy(all_extrinsics).float().to(DEVICE)

K_t  = torch.from_numpy(K_np).float().to(DEVICE)   # (N, 3, 3)
fx_t, fy_t = K_t[:, 0, 0], K_t[:, 1, 1]
cx_t, cy_t = K_t[:, 0, 2], K_t[:, 1, 2]

v_g, u_g = torch.meshgrid(
    torch.arange(H, device=DEVICE, dtype=torch.float32),
    torch.arange(W, device=DEVICE, dtype=torch.float32),
    indexing='ij',
)
u_f = u_g.flatten()   # (H*W,)
v_f = v_g.flatten()

M           = H * W
depth_flat  = depth_t.reshape(N, M)
mask_t      = (depth_flat > DEPTH_NEAR) & (depth_flat < DEPTH_FAR)

z_c   = depth_flat
x_c   = (u_f[None] - cx_t[:, None]) * z_c / fx_t[:, None]
y_c   = (v_f[None] - cy_t[:, None]) * z_c / fy_t[:, None]
ones  = torch.ones_like(z_c)

pts_cam   = torch.stack([x_c, y_c, z_c, ones], dim=1)        # (N, 4, M)
pts_world = torch.bmm(T_all, pts_cam)[:, :3, :].permute(0, 2, 1)  # (N, M, 3)

mask_flat  = mask_t.reshape(-1)
pts_final  = pts_world.reshape(-1, 3)[mask_flat].cpu().numpy().astype(np.float32)
clrs_final = colors_t.reshape(-1, 3)[mask_flat].cpu().numpy().astype(np.float32)

del pts_world, pts_cam, depth_flat, mask_flat, colors_t, depth_t, T_all
torch.cuda.empty_cache()

print(f"Raw points: {len(pts_final):,}")

pcd = o3d.geometry.PointCloud()
pcd.points = o3d.utility.Vector3dVector(pts_final)
pcd.colors = o3d.utility.Vector3dVector(clrs_final)

print("Voxel downsampling…")
pcd = pcd.voxel_down_sample(voxel_size=VOXEL_SIZE)
print(f"After voxel downsample: {len(pcd.points):,}")

print("Removing statistical outliers…")
pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
print(f"After outlier removal: {len(pcd.points):,}")

pcd.estimate_normals(
    search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.05, max_nn=30)
)

pcd_ply = str(EXPORT_PATH / "pointcloud_metric.ply")
o3d.io.write_point_cloud(pcd_ply, pcd)
print(f"✓ Point cloud saved → {pcd_ply}")

print("\n── Window 1 / 2 : RGB Point Cloud ──────────────────────────────────────────")
o3d.visualization.draw_geometries(
    [pcd],
    window_name="DA3 — Metric RGB Point Cloud",
    width=1280,
    height=720,
    point_show_normal=False,
)

if line_set is not None:
    print("── Window 2 / 2 : GlueStick 3-D Line Set ───────────────────────────────────")
    line_set.paint_uniform_color([0.0, 1.0, 0.0])
    o3d.visualization.draw_geometries(
        [line_set],
        window_name="GlueStick — World-Space Line Set",
        width=1280,
        height=720,
    )
else:
    print("⚠  No line set to display.")