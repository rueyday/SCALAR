import os
import cv2
import numpy as np
import torch
import quaternion
from scipy.spatial.transform import Rotation as R
from scipy.optimize import minimize, differential_evolution
from omegaconf import OmegaConf

# Use the GlueFactory internal structure
from gluefactory.models.two_view_pipeline import TwoViewPipeline

class Sim3Grassmannian:
    @staticmethod
    def rotation_cost(r_vec, feat0, feat1):
        R_mat = R.from_rotvec(r_vec).as_matrix()
        cost = 0
        for f0, f1 in zip(feat0, feat1):
            d0_rot = R_mat @ f0['basis'].flatten()
            d1 = f1['basis'].flatten()
            cost += np.linalg.norm(d0_rot - d1)**2
        return cost

    @staticmethod
    def similarity_cost(st_vec, R_fixed, feat0, feat1):
        """ st_vec: [tx, ty, tz, scale] """
        t_vec = st_vec[:3].reshape(3, 1)
        s = st_vec[3]
        cost = 0
        for f0, f1 in zip(feat0, feat1):
            d1 = f1['basis'] # Target frame direction
            proj_orth1 = np.eye(3) - d1 @ d1.T
            
            # Sim(3) Model: b0_1 = s * R * b0_0 + (I - d1*d1.T) * t
            b0_transformed = s * (R_fixed @ f0['b0']) + proj_orth1 @ t_vec
            cost += np.linalg.norm(b0_transformed - f1['b0'])**2
        return cost

class RegistrationRunner:
    def __init__(self, use_cuda=False):
        # Force CPU usage
        self.device = 'cpu'
        print(f"Using device: {self.device}")
        
        conf = {
            "name": "two_view_pipeline",
            "extractor": {
                "name": "lines.lsd",
                "max_num_keypoints": 1000,
            },
            "matcher": {
                "name": "gluestick",
                "weights": "gluestick",
            },
        }
        self.model = TwoViewPipeline(OmegaConf.create(conf)).to(self.device).eval()

    def lift_3d(self, line, depth, f=320.0, cx=320.0, cy=240.0):
        (x1, y1), (x2, y2) = line[0], line[1]
        z1 = depth[int(np.clip(y1, 0, depth.shape[0]-1)), int(np.clip(x1, 0, depth.shape[1]-1))]
        z2 = depth[int(np.clip(y2, 0, depth.shape[0]-1)), int(np.clip(x2, 0, depth.shape[1]-1))]
        
        if z1 < 0.1 or z2 < 0.1: return None
        
        p1 = np.array([(x1-cx)*z1/f, (y1-cy)*z1/f, -z1]).reshape(3,1)
        p2 = np.array([(x2-cx)*z2/f, (y2-cy)*z2/f, -z2]).reshape(3,1)
        
        vec = p2 - p1
        dist = np.linalg.norm(vec)
        if dist < 1e-6: return None
        
        d = vec / dist
        b0 = p1 - (d.T @ p1) * d
        return {'basis': d, 'b0': b0, 'p1': p1, 'p2': p2}

def get_relative_gt(pose0, pose1):
    """Helper function to compute relative ground truth transform"""
    pos0 = pose0[:3]
    pos1 = pose1[:3]
    
    q0 = np.quaternion(pose0[3], pose0[4], pose0[5], pose0[6])
    q1 = np.quaternion(pose1[3], pose1[4], pose1[5], pose1[6])
    
    R0 = quaternion.as_rotation_matrix(q0)
    R1 = quaternion.as_rotation_matrix(q1)
    
    R_rel = R1 @ R0.T
    t_rel = R0.T @ (pos1 - pos0)
    
    return R_rel, t_rel

def calculate_rotation_error(R_gt, R_est):
    """Calculate rotation error in degrees"""
    R_err = R_gt.T @ R_est
    trace = np.trace(R_err)
    angle = np.arccos(np.clip((trace - 1) / 2, -1, 1))
    return np.degrees(angle)

def run_experiment(mode="RGBD_RGBD"):
    """ 
    Modes: 
    'RGBD_RGBD': Both views use Habitat GT Depth.
    'RGBD_RGB': View 0 uses GT Depth, View 1 uses monocular depth (Scale Ambiguity).
    """
    runner = RegistrationRunner()
    data_dir = "collected_data"
    
    # Load Data
    img0 = cv2.imread(f"{data_dir}/rgb_000.png")
    img1 = cv2.imread(f"{data_dir}/rgb_001.png")
    depth0 = np.load(f"{data_dir}/depth_000.npy")
    
    if mode == "RGBD_RGBD":
        depth1 = np.load(f"{data_dir}/depth_001.npy")
    else:
        depth1 = np.load(f"{data_dir}/depth_001.npy") * 1.5 
        print("Running in RGBD/RGB Mode: View 1 depth scaled by 1.5x (Simulating Mono-Depth)")

    # Prepare images for the model
    gray0 = cv2.cvtColor(img0, cv2.COLOR_BGR2GRAY)
    gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    
    h, w = gray0.shape
    
    # Create proper input dictionary with all required keys
    data = {
        "image0": torch.from_numpy(gray0).float()[None, None].to(runner.device) / 255.,
        "image1": torch.from_numpy(gray1).float()[None, None].to(runner.device) / 255.,
        "view0": {
            "image_size": torch.tensor([[h, w]]).to(runner.device),
        },
        "view1": {
            "image_size": torch.tensor([[h, w]]).to(runner.device),
        }
    }
    
    with torch.no_grad():
        pred = runner.model(data)

    m0_raw, m1_raw = pred["lines0"][0].cpu().numpy(), pred["lines1"][0].cpu().numpy()
    matches = pred["line_matches0"][0].cpu().numpy()

    feat0, feat1 = [], []
    for i0, i1 in enumerate(matches):
        if i1 == -1: continue
        f0 = runner.lift_3d(m0_raw[i0], depth0)
        f1 = runner.lift_3d(m1_raw[i1], depth1)
        if f0 and f1:
            feat0.append(f0)
            feat1.append(f1)

    print(f"Found {len(feat0)} valid 3D line correspondences")
    
    if len(feat0) < 3:
        print("ERROR: Not enough line correspondences for registration!")
        return

    # 1. Optimize Rotation (Scale Invariant)
    print("Optimizing rotation...")
    res_rot = differential_evolution(
        Sim3Grassmannian.rotation_cost, 
        bounds=[(-np.pi, np.pi)]*3, 
        args=(feat0, feat1),
        maxiter=100,
        seed=42
    )
    est_R = R.from_rotvec(res_rot.x).as_matrix()

    # 2. Optimize Translation AND Scale together (Sim(3))
    print("Optimizing translation and scale...")
    res_sim = minimize(
        Sim3Grassmannian.similarity_cost, 
        x0=np.array([0, 0, 0, 1.0]), 
        args=(est_R, feat0, feat1),
        method='Powell'
    )
    est_t, est_s = res_sim.x[:3], res_sim.x[3]

    # Ground Truth Comparison
    pose0, pose1 = np.loadtxt(f"{data_dir}/pose_000.txt"), np.loadtxt(f"{data_dir}/pose_001.txt")
    gt_R, gt_t = get_relative_gt(pose0, pose1)
    
    print(f"\n--- {mode} RESULTS ---")
    print(f"Rot Error: {calculate_rotation_error(gt_R, est_R):.4f} deg")
    print(f"Trans Error: {np.linalg.norm(gt_t - est_t):.4f} m")
    print(f"Estimated Scale: {est_s:.4f} (Expected ~1.0 for RGBD, ~0.67 for 1.5x scaled depth)")
    print(f"\nGround Truth Translation: {gt_t}")
    print(f"Estimated Translation: {est_t}")

if __name__ == "__main__":
    run_experiment(mode="RGBD_RGB")