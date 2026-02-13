import os
import cv2
import torch
import numpy as np
import sys
from pathlib import Path
from scipy.spatial.transform import Rotation as R
import queue
import itertools

# Setup GlueStick Path
ROOT = Path(__file__).parent
sys.path.append(str(ROOT / "GlueStick"))
from gluestick.models.two_view_pipeline import TwoViewPipeline

# ==========================================
# GRASSMANNIAN REGISTRATION (EXACT PAPER METHOD)
# ==========================================

def get_grassmann_features(p1, p2):
    """Paper Eq. 3 & 4: Line direction (A) and moment vector (b0)."""
    direction = p2 - p1
    norm = np.linalg.norm(direction)
    if norm < 1e-6: return None, None
    A = direction / norm
    b0 = np.cross(p1, A) 
    return A, b0

class BnBSolver:
    """Global Rotation Search in SO(3)."""
    def __init__(self, threshold=0.05):
        self.threshold = threshold

    def rotation_cost(self, r_mat, A_src, A_tgt):
        cost = 0
        for a_src, a_tgt in zip(A_src, A_tgt):
            a_src_rot = r_mat @ a_src
            inner_sq = np.dot(a_src_rot, a_tgt)**2
            cost += (1.0 - np.clip(inner_sq, 0, 1))
        return cost

    def solve(self, A_src, A_tgt):
        tie_breaker = itertools.count()
        q = queue.PriorityQueue()
        q.put((0, next(tie_breaker), np.zeros(3), 2 * np.pi)) 
        
        best_R = np.eye(3)
        min_cost = float('inf')
        num = len(A_src)

        while not q.empty():
            lb, _, center, width = q.get()
            if lb > min_cost: continue
            if width < self.threshold: return best_R

            nw = width / 2
            for dx, dy, dz in itertools.product([-nw/2, nw/2], repeat=3):
                child = center + np.array([dx, dy, dz])
                if np.linalg.norm(child) > np.pi * 1.732: continue 
                
                r_c = R.from_rotvec(child).as_matrix()
                cost_c = self.rotation_cost(r_c, A_src, A_tgt)
                radius = 0.5 * np.sqrt(3) * nw
                l_bound = max(0, cost_c - radius * num)
                
                if l_bound < min_cost:
                    q.put((l_bound, next(tie_breaker), child, nw))
                    if cost_c < min_cost:
                        min_cost, best_R = cost_c, r_c
        return best_R

class Registration:
    def __init__(self, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.device = device
        print(f"--- Grassmannian Registration (Paper Reproduction) ---")
        
        conf = {
            "name": "two_view_pipeline",
            "use_lines": True,
            "extractor": {
                "name": "wireframe", 
                "max_n_lines": 512,
            },
            "matcher": {
                "name": "gluestick", 
                "weights": str(ROOT / 'GlueStick/resources/weights/checkpoint_GlueStick_MD.tar')
            },
        }
        self.model = TwoViewPipeline(conf).to(self.device).eval()
        self.K = np.array([[600.0, 0, 320.0], [0, 600.0, 240.0], [0, 0, 1.0]])
        self.bnb = BnBSolver(threshold=0.05)

    def lift_3d_segment(self, line, depth):
        fx, fy, cx, cy = self.K[0,0], self.K[1,1], self.K[0,2], self.K[1,2]
        (x1, y1), (x2, y2) = line[0], line[1]
        
        pts_3d = []
        for s in np.linspace(0.0, 1.0, 10):
            px, py = x1 + s*(x2-x1), y1 + s*(y2-y1)
            ix, iy = int(np.clip(px, 0, depth.shape[1]-1)), int(np.clip(py, 0, depth.shape[0]-1))
            z = depth[iy, ix]
            if 0.05 < z < 15.0:
                pts_3d.append(np.array([(px - cx) * z / fx, (py - cy) * z / fy, z]))
        
        if len(pts_3d) < 2: return None
        return pts_3d[0], pts_3d[-1]

    def run_pair(self, i0, i1, base_path):
        img0 = cv2.imread(f"{base_path}/results/frame{i0:06d}.jpg", 0)
        img1 = cv2.imread(f"{base_path}/results/frame{i1:06d}.jpg", 0)
        dep0 = cv2.imread(f"{base_path}/results/depth{i0:06d}.png", -1).astype(float) / 1000.0
        dep1 = cv2.imread(f"{base_path}/results/depth{i1:06d}.png", -1).astype(float) / 1000.0

        if img0 is None or img1 is None: return None

        t0 = torch.from_numpy(img0).float()[None, None].to(self.device)/255.
        t1 = torch.from_numpy(img1).float()[None, None].to(self.device)/255.
        
        with torch.no_grad():
            pred = self.model({"image0": t0, "image1": t1})

        matches = pred["line_matches0"][0].cpu().numpy()
        m0, m1 = pred["lines0"][0].cpu().numpy(), pred["lines1"][0].cpu().numpy()
        
        A_src, A_tgt, P_src, P_tgt = [], [], [], []
        
        for idx0, idx1 in enumerate(matches):
            if idx1 == -1: continue
            seg0 = self.lift_3d_segment(m0[idx0], dep0)
            seg1 = self.lift_3d_segment(m1[idx1], dep1)
            
            if seg0 and seg1:
                a_s, _ = get_grassmann_features(*seg0)
                a_t, _ = get_grassmann_features(*seg1)
                if a_s is not None and a_t is not None:
                    A_src.append(a_s)
                    A_tgt.append(a_t)
                    P_src.append((seg0[0] + seg0[1]) / 2)
                    P_tgt.append((seg1[0] + seg1[1]) / 2)

        if len(A_src) < 5: return None
        
        A_src = np.array(A_src)
        A_tgt = np.array(A_tgt)
        P_src = np.array(P_src)
        P_tgt = np.array(P_tgt)
        
        # Solve rotation then translation
        R_est = self.bnb.solve(A_src, A_tgt)
        t_est = np.mean(P_tgt - (R_est @ P_src.T).T, axis=0)
        
        return {"R": R_est, "t": t_est, "m": len(A_src)}

# ==========================================
# PAPER-STYLE EVALUATION
# ==========================================

if __name__ == "__main__":
    base_path = "/home/rueyday/data/Replica/office0"
    gt_path = f"{base_path}/traj.txt"
    
    if not os.path.exists(gt_path):
        print(f"Error: Could not find ground truth at {gt_path}")
        sys.exit()

    gt_all = np.loadtxt(gt_path).reshape(-1, 4, 4)
    reg = Registration()
    
    # Compute RELATIVE pose errors (paper metric)
    rel_t_errs, rel_r_errs = [], []
    
    print("\n=== Computing Per-Frame Relative Pose Errors ===\n")
    
    for i in range(min(50, len(gt_all)-1)):
        res = reg.run_pair(i, i+1, base_path)
        
        if res:
            # Ground truth relative transform
            T_gt_rel = np.linalg.inv(gt_all[i]) @ gt_all[i+1]
            
            # Estimated relative transform  
            T_est_rel = np.eye(4)
            T_est_rel[:3,:3], T_est_rel[:3,3] = res['R'], res['t']
            
            # Compute relative errors
            t_err = np.linalg.norm(T_gt_rel[:3,3] - T_est_rel[:3,3])
            R_error = T_gt_rel[:3,:3].T @ T_est_rel[:3,:3]
            r_err = np.arccos(np.clip((np.trace(R_error) - 1) / 2, -1, 1)) * 180 / np.pi
            
            rel_t_errs.append(t_err)
            rel_r_errs.append(r_err)
            
            print(f"Frame {i:02d}->{i+1:02d} | Matches: {res['m']:3d} | t_err: {t_err:.6f}m | r_err: {r_err:.2f}°")
        else:
            print(f"Frame {i:02d}->{i+1:02d} | Tracking Lost")

    print("\n=== PAPER-STYLE METRICS (Relative Pose Error) ===")
    print(f"Translation RPE RMSE: {np.sqrt(np.mean(np.square(rel_t_errs))):.6f} m")
    print(f"Rotation RPE RMSE: {np.sqrt(np.mean(np.square(rel_r_errs))):.6f} degrees")
    print(f"Translation RPE Mean: {np.mean(rel_t_errs):.6f} m")
    print(f"Rotation RPE Mean: {np.mean(rel_r_errs):.6f} degrees")
    
    # Also compute trajectory (APE) for comparison
    print("\n=== TRAJECTORY METRICS (Absolute Pose Error) ===")
    cur_pose = gt_all[0].copy()
    est_poses = [cur_pose.copy()]
    
    for i in range(min(50, len(gt_all)-1)):
        res = reg.run_pair(i, i+1, base_path)
        if res:
            T_rel = np.eye(4)
            T_rel[:3,:3], T_rel[:3,3] = res['R'], res['t']
            cur_pose = cur_pose @ T_rel
            est_poses.append(cur_pose.copy())

    t_ape = [np.linalg.norm(est_poses[j][:3,3] - gt_all[j][:3,3]) for j in range(len(est_poses))]
    r_ape = []
    for j in range(len(est_poses)):
        R_error = gt_all[j][:3,:3].T @ est_poses[j][:3,:3]
        r_ape.append(np.arccos(np.clip((np.trace(R_error) - 1) / 2, -1, 1)) * 180 / np.pi)
    
    print(f"Translation APE RMSE: {np.sqrt(np.mean(np.square(t_ape))):.6f} m")
    print(f"Rotation APE RMSE: {np.sqrt(np.mean(np.square(r_ape))):.6f} degrees")