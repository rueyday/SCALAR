import os
import cv2
import torch
import numpy as np
from pathlib import Path
from omegaconf import OmegaConf
from scipy.spatial.transform import Rotation as R
from scipy.optimize import minimize, differential_evolution

# Import the GlueStick pipeline directly from your path
import sys
ROOT = Path(__file__).parent
sys.path.append(str(ROOT / "GlueStick"))
from gluestick.models.two_view_pipeline import TwoViewPipeline

class NiceSlamRegistration:
    def __init__(self, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.device = device
        print(f"Initializing Registration on {self.device}...")
        
        # Updated config to match your working GlueStick setup
        conf = {
            "name": "two_view_pipeline",
            "use_lines": True,
            "extractor": {
                "name": "wireframe",
            },
            "matcher": {
                "name": "gluestick",
                "weights": str(ROOT / 'GlueStick/resources/weights/checkpoint_GlueStick_MD.tar')
            },
        }
        self.model = TwoViewPipeline(conf).to(self.device).eval()
        
        # Replica Office0 Intrinsics (Standard Habitat 640x480)
        self.K = np.array([
            [600.0, 0, 320.0],
            [0, 600.0, 240.0],
            [0, 0, 1.0]
        ])

    def lift_3d(self, line, depth, K):
        fx, fy, cx, cy = K[0,0], K[1,1], K[0,2], K[1,2]
        (x1, y1), (x2, y2) = line[0], line[1]
        
        def get_pt(px, py):
            ix, iy = int(np.clip(px, 0, depth.shape[1]-1)), int(np.clip(py, 0, depth.shape[0]-1))
            z = depth[iy, ix]
            if z <= 0.1 or z > 15.0: return None
            return np.array([(px - cx) * z / fx, (py - cy) * z / fy, z])

        p1, p2 = get_pt(x1, y1), get_pt(x2, y2)
        if p1 is None or p2 is None: return None
        
        vec = p2 - p1
        dist = np.linalg.norm(vec)
        return {'dir': vec / dist, 'mid': (p1 + p2) / 2, 'p1': p1, 'p2': p2} if dist > 1e-4 else None

    def solve_registration(self, feat0, feat1):
        # 1. Solve Rotation
        def rot_cost(rv, f0, f1):
            mat = R.from_rotvec(rv).as_matrix()
            dots = [np.abs(np.dot(mat @ a['dir'], b['dir'])) for a, b in zip(f0, f1)]
            return 1.0 - np.mean(dots)

        res_r = differential_evolution(rot_cost, [(-np.pi, np.pi)]*3, args=(feat0, feat1), maxiter=20, tol=0.05)
        est_R = R.from_rotvec(res_r.x).as_matrix()

        # 2. Solve Translation
        def trans_cost(tv, rot_m, f0, f1):
            errs = [np.linalg.norm((rot_m @ a['mid'] + tv) - b['mid']) for a, b in zip(f0, f1)]
            return np.median(errs)

        res_t = minimize(trans_cost, np.zeros(3), args=(est_R, feat0, feat1), method='Powell')
        return est_R, res_t.x

    def run_pair(self, i0, i1, base_path):
        # Construct Paths
        paths = {
            'img0': f"{base_path}/results/frame{i0:06d}.jpg",
            'img1': f"{base_path}/results/frame{i1:06d}.jpg",
            'dep0': f"{base_path}/results/depth{i0:06d}.png",
            'dep1': f"{base_path}/results/depth{i1:06d}.png",
            'pos0': f"{base_path}/results/pose{i0:06d}.txt",
            'pos1': f"{base_path}/results/pose{i1:06d}.txt"
        }

        # Check if all files exist
        if not all(os.path.exists(p) for p in paths.values()):
            return None

        g0 = cv2.imread(paths['img0'], cv2.IMREAD_GRAYSCALE)
        g1 = cv2.imread(paths['img1'], cv2.IMREAD_GRAYSCALE)
        depth0 = cv2.imread(paths['dep0'], cv2.IMREAD_UNCHANGED).astype(float) / 1000.0
        depth1 = cv2.imread(paths['dep1'], cv2.IMREAD_UNCHANGED).astype(float) / 1000.0

        # Run GlueStick
        t0 = torch.from_numpy(g0).float()[None, None].to(self.device)/255.
        t1 = torch.from_numpy(g1).float()[None, None].to(self.device)/255.
        
        with torch.no_grad():
            pred = self.model({"image0": t0, "image1": t1})

        # Process Matches
        m0_raw = pred["lines0"][0].cpu().numpy()
        m1_raw = pred["lines1"][0].cpu().numpy()
        matches = pred["line_matches0"][0].cpu().numpy()
        
        f0_list, f1_list = [], []
        for idx0, idx1 in enumerate(matches):
            if idx1 == -1: continue
            l0 = self.lift_3d(m0_raw[idx0], depth0, self.K)
            l1 = self.lift_3d(m1_raw[idx1], depth1, self.K)
            if l0 and l1:
                f0_list.append(l0); f1_list.append(l1)

        if len(f0_list) < 3: return {"error": "low_matches"}
        
        est_R, est_t = self.solve_registration(f0_list, f1_list)

        # Ground Truth Relative Pose
        T0 = np.loadtxt(paths['pos0'])
        T1 = np.loadtxt(paths['pos1'])
        T_rel_gt = np.linalg.inv(T0) @ T1
        
        gt_R, gt_t = T_rel_gt[:3, :3], T_rel_gt[:3, 3]
        r_err = np.degrees(np.arccos(np.clip((np.trace(gt_R.T @ est_R) - 1)/2, -1, 1)))
        t_err = np.linalg.norm(gt_t - est_t)

        return {"r_err": r_err, "t_err": t_err, "matches": len(f0_list)}

if __name__ == "__main__":
    base_path = "/home/rueyday/data/Replica/office0"
    reg = NiceSlamRegistration()
    
    frame_idx = 0
    print(f"{'Frame Pair':<15} | {'Matches':<8} | {'Rot Err (deg)':<15} | {'Trans Err (m)':<15}")
    print("-" * 60)

    while True:
        res = reg.run_pair(frame_idx, frame_idx + 1, base_path)
        
        if res is None:
            print(f"End of sequence reached at frame {frame_idx}.")
            break
            
        if "error" in res:
            print(f"{frame_idx:03d} -> {frame_idx+1:03d} | FAILED: {res['error']}")
        else:
            print(f"{frame_idx:03d} -> {frame_idx+1:03d} | {res['matches']:<8} | {res['r_err']:<15.6f} | {res['t_err']:<15.6f}")
        
        frame_idx += 1