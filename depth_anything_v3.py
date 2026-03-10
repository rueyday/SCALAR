import os
import torch
import numpy as np
import open3d as o3d
from depth_anything_3.api import DepthAnything3

# ─────────────────────────────────────────────
# 1. Setup Paths
# ─────────────────────────────────────────────
data_path    = "/home/rueyday/Downloads/chess/seq-01"
export_path  = "./da3_results_chess"
os.makedirs(export_path, exist_ok=True)

FRAMES_TO_TEST = 75
DEVICE         = "cuda" if torch.cuda.is_available() else "cpu"

# ─────────────────────────────────────────────
# 2. Load Model
# ─────────────────────────────────────────────
print("Loading DA3 Nested-Giant model...")
model = DepthAnything3.from_pretrained("depth-anything/DA3NESTED-GIANT-LARGE").to(DEVICE)

# ─────────────────────────────────────────────
# 3. Gather Images + GT Poses
# ─────────────────────────────────────────────
image_paths = sorted([
    os.path.join(data_path, f) for f in os.listdir(data_path)
    if f.endswith('.color.png')
])[:FRAMES_TO_TEST]

gt_pose_paths = sorted([
    os.path.join(data_path, f) for f in os.listdir(data_path)
    if f.endswith('.pose.txt')
])[:FRAMES_TO_TEST]

assert len(image_paths) == len(gt_pose_paths), \
    f"Mismatch: {len(image_paths)} images vs {len(gt_pose_paths)} poses"
print(f"Found {len(image_paths)} frames.")

# ─────────────────────────────────────────────
# 4. Run Inference
# ─────────────────────────────────────────────
print("Running inference...")
prediction = model.inference(
    image=image_paths,
    use_ray_pose=True   # Required for globally-aligned metric 3D points
)

# ─────────────────────────────────────────────
# 5. Helper: safe tensor → numpy
# ─────────────────────────────────────────────
def to_np(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.array(x)

# ─────────────────────────────────────────────
# 6. Extract Prediction Data
# ─────────────────────────────────────────────
all_depths     = to_np(prediction.depth)            # (N, H, W)
_extrinsics_raw = to_np(prediction.extrinsics)     # (N, 3, 4) or (N, 4, 4)
K_raw          = to_np(prediction.intrinsics)      # (3,3) or (N,3,3)
raw_colors     = to_np(prediction.processed_images) # (N, 3, H, W)

N, H, W = all_depths.shape

# ── Normalise extrinsics to (N, 4, 4) regardless of what the API returns ──
print(f"Raw extrinsics shape: {_extrinsics_raw.shape}")
if _extrinsics_raw.ndim == 2:
    # Single matrix — replicate for all frames
    _extrinsics_raw = np.tile(_extrinsics_raw[None], (N, 1, 1))

if _extrinsics_raw.shape[-2:] == (3, 4):
    # Pad bottom row [0,0,0,1] to make it (N, 4, 4)
    bottom = np.zeros((N, 1, 4), dtype=_extrinsics_raw.dtype)
    bottom[:, 0, 3] = 1.0
    all_extrinsics = np.concatenate([_extrinsics_raw, bottom], axis=1)
    print("Padded extrinsics (3×4) → (4×4)")
elif _extrinsics_raw.shape[-2:] == (4, 4):
    all_extrinsics = _extrinsics_raw
    print("Extrinsics already (4×4)")
else:
    raise ValueError(f"Unexpected extrinsics shape: {_extrinsics_raw.shape}")

# ─────────────────────────────────────────────
# 7. Diagnostics – print before touching anything
# ─────────────────────────────────────────────
gt_pose_0 = np.loadtxt(gt_pose_paths[0])
print("\n── Diagnostics ──────────────────────────────")
print(f"Depth  range : {all_depths.min():.4f} – {all_depths.max():.4f} m")
print(f"Pred   T[0]  : {all_extrinsics[0, :3, 3]}")
print(f"GT     T[0]  : {gt_pose_0[:3, 3]}")
print(f"K shape      : {K_raw.shape}")
print("─────────────────────────────────────────────\n")

# ─────────────────────────────────────────────
# 8. Determine Extrinsic Convention
#    Compare predicted vs GT translation norms.
#    If they match → camera-to-world (use directly).
#    If they don't → world-to-camera (invert).
# ─────────────────────────────────────────────
pred_t_norm = np.linalg.norm(all_extrinsics[0, :3, 3])
gt_t_norm   = np.linalg.norm(gt_pose_0[:3, 3])

# If the ratio is close to 1 for multiple frames, convention is correct.
convention_ratios = []
for i in range(min(5, N)):
    gt_t = np.linalg.norm(np.loadtxt(gt_pose_paths[i])[:3, 3])
    pd_t = np.linalg.norm(all_extrinsics[i, :3, 3])
    if gt_t > 1e-6 and pd_t > 1e-6:
        convention_ratios.append(gt_t / pd_t)

mean_ratio = np.mean(convention_ratios) if convention_ratios else 1.0
USE_INVERSE = mean_ratio < 0.5 or mean_ratio > 2.0  # heuristic threshold

if USE_INVERSE:
    print(f"⚠  Extrinsic ratio = {mean_ratio:.3f} → assuming world-to-camera; inverting.")
else:
    print(f"✓  Extrinsic ratio = {mean_ratio:.3f} → camera-to-world convention confirmed.")

# ─────────────────────────────────────────────
# 9. Per-frame color normalisation on GPU (NOT global)
# ─────────────────────────────────────────────
# raw_colors: (N, 3, H, W)  →  colors_hwc: (N, H, W, 3)  on GPU
colors_t = torch.from_numpy(raw_colors).to(DEVICE)          # (N, 3, H, W)
colors_t = colors_t.permute(0, 2, 3, 1).float()            # (N, H, W, 3)

# Per-frame min/max normalisation — fully vectorised on GPU
c_min = colors_t.flatten(1).min(dim=1).values[:, None, None, None]
c_max = colors_t.flatten(1).max(dim=1).values[:, None, None, None]
colors_t = (colors_t - c_min) / (c_max - c_min + 1e-8)
colors_t = colors_t.clamp(0.0, 1.0)                        # (N, H, W, 3)

# ─────────────────────────────────────────────
# 10. Adaptive depth bounds from actual data
# ─────────────────────────────────────────────
depth_t = torch.from_numpy(all_depths).to(DEVICE)          # (N, H, W)
valid_depths = depth_t[depth_t > 0]
DEPTH_MIN = max(0.05, float(torch.quantile(valid_depths, 0.005)))
DEPTH_MAX = float(torch.quantile(valid_depths, 0.990))
print(f"Depth clip range: {DEPTH_MIN:.3f} – {DEPTH_MAX:.3f} m")

# ─────────────────────────────────────────────
# 11. Fully Vectorised GPU Back-projection
#     All N frames lifted to world space in one batched matmul
# ─────────────────────────────────────────────
print(f"Lifting {N} frames to metric 3D on {DEVICE.upper()}…")

# Build (N, 4, 4) transform tensors on GPU
if USE_INVERSE:
    T_all = torch.linalg.inv(
        torch.from_numpy(all_extrinsics).float().to(DEVICE)
    )                                                       # (N, 4, 4)
else:
    T_all = torch.from_numpy(all_extrinsics).float().to(DEVICE)

# Intrinsics: (N, 3, 3) on GPU
K_t = torch.from_numpy(K_raw).float().to(DEVICE)
if K_t.ndim == 2:
    K_t = K_t.unsqueeze(0).expand(N, -1, -1)              # (N, 3, 3)

fx_t = K_t[:, 0, 0]   # (N,)
fy_t = K_t[:, 1, 1]
cx_t = K_t[:, 0, 2]
cy_t = K_t[:, 1, 2]

# Pixel grid  (H*W,) — same for every frame
v_grid_t, u_grid_t = torch.meshgrid(
    torch.arange(H, device=DEVICE, dtype=torch.float32),
    torch.arange(W, device=DEVICE, dtype=torch.float32),
    indexing='ij'
)
u_flat_t = u_grid_t.flatten()   # (H*W,)
v_flat_t = v_grid_t.flatten()

M = H * W

# depth: (N, M)
depth_flat = depth_t.reshape(N, M)

# Valid mask: (N, M)
mask_t = (depth_flat > DEPTH_MIN) & (depth_flat < DEPTH_MAX)

# Back-project to camera space — broadcast intrinsics over pixels
# shapes: (N,1) op (N,M) → (N,M)
z_c = depth_flat                                            # (N, M)
x_c = (u_flat_t.unsqueeze(0) - cx_t.unsqueeze(1)) * z_c / fx_t.unsqueeze(1)
y_c = (v_flat_t.unsqueeze(0) - cy_t.unsqueeze(1)) * z_c / fy_t.unsqueeze(1)
ones = torch.ones_like(z_c)

# pts_cam: (N, 4, M)
pts_cam = torch.stack([x_c, y_c, z_c, ones], dim=1)

# Batched matmul: (N,4,4) @ (N,4,M) → (N,4,M)
pts_world = torch.bmm(T_all, pts_cam)                      # (N, 4, M)
pts_world = pts_world[:, :3, :].permute(0, 2, 1)           # (N, M, 3)

# Apply mask: zero out invalid, then gather valid per frame
# Flatten to (N*M, 3) and filter — avoids a slow Python loop
mask_flat   = mask_t.reshape(-1)                           # (N*M,)
pts_flat    = pts_world.reshape(-1, 3)                     # (N*M, 3)
colors_flat = colors_t.reshape(-1, 3)                      # (N*M, 3)

pts_final  = pts_flat[mask_flat].cpu().numpy().astype(np.float32)
clrs_final = colors_flat[mask_flat].cpu().numpy().astype(np.float32)

# Free GPU memory
del pts_flat, colors_flat, pts_world, pts_cam, depth_flat, mask_flat
del colors_t, depth_t, T_all
torch.cuda.empty_cache()

n_valid = len(pts_final)
if n_valid == 0:
    raise RuntimeError("No valid 3D points generated. Check depth values and mask.")
print(f"Total raw points: {n_valid:,}")

# ─────────────────────────────────────────────
# 12. Voxel Downsample → Statistical Outlier Removal
#     (orient_normals_consistent_tangent_plane removed —
#      it OOMs / crashes on large clouds; not needed for .ply export)
# ─────────────────────────────────────────────
pcd = o3d.geometry.PointCloud()
pcd.points = o3d.utility.Vector3dVector(pts_final)
pcd.colors = o3d.utility.Vector3dVector(clrs_final)

# Voxel downsample first so outlier removal runs on a smaller cloud
print("Voxel downsampling…")
pcd = pcd.voxel_down_sample(voxel_size=0.01)
print(f"After voxel downsample: {len(pcd.points):,} points")

print("Removing statistical outliers…")
pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
print(f"After outlier removal: {len(pcd.points):,} points")

# Estimate normals (fast after downsample; skip orientation — not needed for save)
print("Estimating normals…")
pcd.estimate_normals(
    search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.05, max_nn=30)
)
print("Normals estimated.")

# ─────────────────────────────────────────────
# 13. Save
# ─────────────────────────────────────────────
ply_file = os.path.join(export_path, "stairs_metric_map.ply")
o3d.io.write_point_cloud(ply_file, pcd)
print(f"\n✓ Metric map saved → {ply_file}")

# ─────────────────────────────────────────────
# 14. Scale Verification (vs GT poses)
# ─────────────────────────────────────────────
print("\n── Scale Verification ───────────────────────")
scales = []
for i in range(1, N):
    gt_prev = np.loadtxt(gt_pose_paths[i - 1])
    gt_curr = np.loadtxt(gt_pose_paths[i])
    dist_gt = np.linalg.norm(gt_curr[:3, 3] - gt_prev[:3, 3])

    # Use already-converted numpy arrays
    T_prev = all_extrinsics[i - 1] if not USE_INVERSE else np.linalg.inv(all_extrinsics[i - 1])
    T_curr = all_extrinsics[i]     if not USE_INVERSE else np.linalg.inv(all_extrinsics[i])
    dist_pred = np.linalg.norm(T_curr[:3, 3] - T_prev[:3, 3])

    if dist_gt > 1e-6 and dist_pred > 1e-6:
        scales.append(dist_gt / dist_pred)

if scales:
    mean_scale   = float(np.mean(scales))
    median_scale = float(np.median(scales))
    std_scale    = float(np.std(scales))
    print(f"Scale  mean   : {mean_scale:.4f}")
    print(f"Scale  median : {median_scale:.4f}")
    print(f"Scale  std    : {std_scale:.4f}")
    if abs(median_scale - 1.0) < 0.05:
        print("✓ Scale is metric (within 5% of 1.0) — reconstruction looks correct.")
    else:
        print(f"⚠  Scale deviates from 1.0; map may need rescaling by ×{median_scale:.4f}")
else:
    print("Could not compute scale (insufficient pose pairs).")
print("─────────────────────────────────────────────\n")

# ─────────────────────────────────────────────
# 15. Visualise
# ─────────────────────────────────────────────
print("Opening 3D Visualiser…")
o3d.visualization.draw_geometries(
    [pcd],
    window_name="DA3 Metric Reconstruction – Stairs",
    width=1280,
    height=720,
    point_show_normal=False,
)