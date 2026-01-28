import os
import cv2
import numpy as np
import torch
import quaternion
from scipy.spatial.transform import Rotation as R
from scipy.optimize import minimize, differential_evolution
from omegaconf import OmegaConf

# --- 1. SETTINGS & CPU PATCHES ---
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
torch.cuda.is_available = lambda: False
from gluestick.models.two_view_pipeline import TwoViewPipeline

# --- 2. AFFINE GRASSMANNIAN CLASS ---
class AffineGrassmannian:
    @staticmethod
    def rotation_cost(r_vec, source_features, target_features):
        R_mat = R.from_rotvec(r_vec).as_matrix()
        total_cost = 0
        for src, tgt in zip(source_features, target_features):
            d_s = src['basis'].flatten()
            d_t = tgt['basis'].flatten()
            d_s_rot = R_mat @ d_s
            total_cost += np.linalg.norm(d_s_rot - d_t)**2
        return total_cost

    @staticmethod
    def translation_cost(t_vec, R_fixed, source_features, target_features):
        total_cost = 0
        t_vec = t_vec.reshape(3, 1)
        for src, tgt in zip(source_features, target_features):
            d_s = src['basis'].reshape(3, 1)
            b0_s = src['b0'].reshape(3, 1)
            b0_t = tgt['b0'].reshape(3, 1)
            proj_orth_s = np.eye(3) - d_s @ d_s.T
            M = R_fixed @ proj_orth_s @ R_fixed.T
            b0_prime = R_fixed @ b0_s + M @ t_vec
            total_cost += np.linalg.norm(b0_prime - b0_t)**2
        return total_cost

# --- 3. HELPER FUNCTIONS ---
def get_relative_gt(pose0, pose1):
    p0, q0_vec = pose0[:3], pose0[3:]
    p1, q1_vec = pose1[:3], pose1[3:]
    q0 = quaternion.from_float_array(q0_vec)
    q1 = quaternion.from_float_array(q1_vec)
    R0, R1 = quaternion.as_rotation_matrix(q0), quaternion.as_rotation_matrix(q1)
    R_rel = R1.T @ R0
    t_rel = R1.T @ (p0 - p1)
    return R_rel, t_rel

def calculate_rotation_error(R_gt, R_est):
    R_diff = R_gt.T @ R_est
    val = (np.trace(R_diff) - 1) / 2
    angle_rad = np.arccos(np.clip(val, -1.0, 1.0))
    return np.degrees(angle_rad)

def project_lines(features, R_mat, t_vec, f=320.0, cx=320.0, cy=240.0):
    projected = []
    for feat in features:
        pts_3d = [feat['p1'], feat['p2']]
        img_pts = []
        for p in pts_3d:
            p_cam = R_mat @ p + t_vec.reshape(3,1)
            z = -p_cam[2, 0] 
            if z < 0.1: z = 0.1
            ix = int((p_cam[0, 0] * f / z) + cx)
            iy = int((p_cam[1, 0] * f / z) + cy)
            img_pts.append((ix, iy))
        projected.append(img_pts)
    return projected

class RegistrationRunner:
    def __init__(self):
        conf = {
            'name': 'two_view_pipeline', 'use_lines': True, 'use_points': False,
            'extractor': {'name': 'wireframe', 'max_n_lines': 256},
            'matcher': {'name': 'gluestick', 'weights': 'glue_stick_weights.ckpt', 'trainable': False}
        }
        self.model = TwoViewPipeline(OmegaConf.create(conf)).eval()

    def lift_3d(self, line, depth, f=320.0, cx=320.0, cy=240.0):
        (x1, y1), (x2, y2) = line[0], line[1]
        z1 = depth[int(np.clip(y1, 0, 479)), int(np.clip(x1, 0, 639))]
        z2 = depth[int(np.clip(y2, 0, 479)), int(np.clip(x2, 0, 639))]
        if z1 < 0.1 or z2 < 0.1: return None
        p1 = np.array([(x1-cx)*z1/f, (y1-cy)*z1/f, -z1]).reshape(3,1)
        p2 = np.array([(x2-cx)*z2/f, (y2-cy)*z2/f, -z2]).reshape(3,1)
        d = (p2 - p1) / np.linalg.norm(p2 - p1)
        b0 = p1 - (d.T @ p1) * d
        return {'basis': d, 'b0': b0, 'p1': p1, 'p2': p2}

# --- 4. EXECUTION ---
data_dir = "collected_data"
runner = RegistrationRunner()

# Load Data
img0 = cv2.imread(f"{data_dir}/rgb_000.png")
img1 = cv2.imread(f"{data_dir}/rgb_001.png")
depth0 = np.load(f"{data_dir}/depth_000.npy")
depth1 = np.load(f"{data_dir}/depth_001.npy")
pose0 = np.loadtxt(f"{data_dir}/pose_000.txt")
pose1 = np.loadtxt(f"{data_dir}/pose_001.txt")

# Match & Lift
t0 = torch.from_numpy(cv2.cvtColor(img0, cv2.COLOR_BGR2GRAY)).float()[None, None] / 255.
t1 = torch.from_numpy(cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)).float()[None, None] / 255.
with torch.no_grad():
    pred = runner.model({"image0": t0, "image1": t1})

m0_raw = pred["lines0"][0].numpy()
m1_raw = pred["lines1"][0].numpy()
matches = pred["line_matches0"][0].numpy()

# SYNCHRONIZED VARIABLE NAMES
feat0, feat1 = [], []
for i0, i1 in enumerate(matches):
    if i1 == -1: continue

    line0 = m0_raw[i0]
    line1 = m1_raw[i1]
    
    # Calculate 2D lengths
    len0 = np.linalg.norm(line0[0] - line0[1])
    len1 = np.linalg.norm(line1[0] - line1[1])
    
    # Only keep lines longer than 30 pixels
    if len0 < 30 or len1 < 30:
        continue

    f0 = runner.lift_3d(m0_raw[i0], depth0)
    f1 = runner.lift_3d(m1_raw[i1], depth1)
    
    if f0 and f1:
        feat0.append(f0)
        feat1.append(f1)

# Optimization
print("Searching for Global Rotation Optimum...")
res_rot = differential_evolution(
    AffineGrassmannian.rotation_cost, 
    bounds=[(-np.pi, np.pi)]*3, 
    args=(feat0, feat1) # Matches name above
)
est_R = R.from_rotvec(res_rot.x).as_matrix()

print("Solving Translation...")
res_t = minimize(
    AffineGrassmannian.translation_cost, 
    x0=np.zeros(3), 
    args=(est_R, feat0, feat1) # Matches name above
)
est_t = res_t.x

# Compare & Visualize
gt_R, gt_t = get_relative_gt(pose0, pose1)
rot_err = calculate_rotation_error(gt_R, est_R)
trans_err = np.linalg.norm(gt_t - est_t)

print(f"\n--- RESULTS ---")
print(f"Rot Error: {rot_err:.4f} deg")
print(f"Trans Error: {trans_err:.4f} m")

lines_gt = project_lines(feat0, gt_R, gt_t)
lines_est = project_lines(feat0, est_R, est_t)
viz = img1.copy()
for l_gt, l_est in zip(lines_gt, lines_est):
    cv2.line(viz, l_gt[0], l_gt[1], (255, 0, 0), 2)  # BLUE = GT
    cv2.line(viz, l_est[0], l_est[1], (0, 255, 0), 1) # GREEN = EST

cv2.imshow("Result", viz)
cv2.waitKey(0)