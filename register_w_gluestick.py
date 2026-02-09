import os
import cv2
import torch
import numpy as np
from omegaconf import OmegaConf
from scipy.spatial.transform import Rotation as R
from scipy.optimize import minimize, differential_evolution

# Ensure gluefactory is in your python path
from gluefactory.models.two_view_pipeline import TwoViewPipeline

class NiceSlamRegistration:
    def __init__(self, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.device = 'cpu'
        
        # GlueStick requires both line and keypoint extractors
        conf = {
            "name": "two_view_pipeline",
            "extractor": {
                "name": "extractors.wireframe",  # Use wireframe extractor for lines
                "sp_params": {
                    "has_detector": True,
                    "max_num_keypoints": 1000,
                }
            },
            "matcher": {
                "name": "matchers.gluestick",
                "weights": "gluestick_outdoor",  # or "gluestick_indoor"
                "width_pooling": 4,
                "depth_pooling": 4,
            },
        }
        self.model = TwoViewPipeline(OmegaConf.create(conf)).to(self.device).eval()
        
        # NICE-SLAM Replica typical intrinsics
        # Note: Replace with your actual office0/cam_params.json values
        self.K = np.array([
            [600.0, 0, 320.0],
            [0, 600.0, 240.0],
            [0, 0, 1.0]
        ])

    def lift_3d(self, line, depth, K):
        """Projects 2D line endpoints into 3D camera space."""
        fx, fy, cx, cy = K[0,0], K[1,1], K[0,2], K[1,2]
        (x1, y1), (x2, y2) = line[0], line[1]
        
        def get_pt(px, py):
            ix, iy = int(np.clip(px, 0, depth.shape[1]-1)), int(np.clip(py, 0, depth.shape[0]-1))
            z = depth[iy, ix]
            # Replica depth check: avoid zero or extreme values
            if z <= 0.1 or z > 10.0: return None
            return np.array([(px - cx) * z / fx, (py - cy) * z / fy, z])

        p1, p2 = get_pt(x1, y1), get_pt(x2, y2)
        if p1 is None or p2 is None: return None
        
        vec = p2 - p1
        dist = np.linalg.norm(vec)
        # Return direction vector, midpoint, and original endpoints
        return {'dir': vec / dist, 'mid': (p1 + p2) / 2, 'p1': p1, 'p2': p2} if dist > 1e-4 else None

    def solve_registration(self, feat0, feat1):
        """Two-stage optimization: Rotation then Translation."""
        
        # 1. Solve Rotation (using directions)
        def rot_cost(rv, f0, f1):
            mat = R.from_rotvec(rv).as_matrix()
            # Minimize angular distance between matched line directions
            dots = [np.abs(np.dot(mat @ a['dir'], b['dir'])) for a, b in zip(f0, f1)]
            return 1.0 - np.mean(dots)

        res_r = differential_evolution(rot_cost, [(-np.pi, np.pi)]*3, args=(feat0, feat1), maxiter=50, tol=0.01)
        est_R = R.from_rotvec(res_r.x).as_matrix()

        # 2. Solve Translation (using midpoints after applying rotation)
        def trans_cost(tv, rot_m, f0, f1):
            errs = [np.linalg.norm((rot_m @ a['mid'] + tv) - b['mid']) for a, b in zip(f0, f1)]
            return np.median(errs) # Use median for outlier robustness

        res_t = minimize(trans_cost, np.zeros(3), args=(est_R, feat0, feat1), method='Powell')
        return est_R, res_t.x

    def run(self, img0_p, img1_p, d0_p, d1_p, pose0_raw, pose1_raw):
        # Load and verify data
        g0 = cv2.imread(img0_p, cv2.IMREAD_GRAYSCALE)
        g1 = cv2.imread(img1_p, cv2.IMREAD_GRAYSCALE)
        
        # Replica depth is uint16 in mm, convert to meters
        depth0 = cv2.imread(d0_p, cv2.IMREAD_UNCHANGED).astype(float) / 1000.0
        depth1 = cv2.imread(d1_p, cv2.IMREAD_UNCHANGED).astype(float) / 1000.0

        # Prepare Tensors
        data = {
            "view0": {
                "image": torch.from_numpy(g0).float()[None, None].to(self.device)/255.,
                "image_size": torch.tensor([g0.shape[::-1]]).to(self.device)
            },
            "view1": {
                "image": torch.from_numpy(g1).float()[None, None].to(self.device)/255.,
                "image_size": torch.tensor([g1.shape[::-1]]).to(self.device)
            },
        }

        with torch.no_grad():
            pred = self.model(data)

        # Extract line matches
        m0_raw = pred["lines0"][0].cpu().numpy()
        m1_raw = pred["lines1"][0].cpu().numpy()
        matches = pred["line_matches0"][0].cpu().numpy()
        
        print(f"Detected {len(m0_raw)} lines in image0, {len(m1_raw)} lines in image1")
        print(f"Raw matches shape: {matches.shape}, unique matches: {np.sum(matches >= 0)}")
        
        f0_list, f1_list = [], []
        for i0, i1 in enumerate(matches):
            if i1 == -1: continue
            l0, l1 = self.lift_3d(m0_raw[i0], depth0, self.K), self.lift_3d(m1_raw[i1], depth1, self.K)
            if l0 and l1:
                f0_list.append(l0); f1_list.append(l1)

        if len(f0_list) < 3:
            print(f"Warning: Not enough 3D line matches found. Only {len(f0_list)} valid matches.")
            return None
        
        # Estimate Pose
        est_R, est_t = self.solve_registration(f0_list, f1_list)

        # Ground Truth: Parse 16-element NICE-SLAM format
        T0 = np.fromstring(pose0_raw, sep=' ').reshape(4,4)
        T1 = np.fromstring(pose1_raw, sep=' ').reshape(4,4)
        
        # Relative GT: T_rel = T0_inverse * T1
        T_rel = np.linalg.inv(T0) @ T1
        gt_R, gt_t = T_rel[:3, :3], T_rel[:3, 3]

        # Calculate Metrics
        r_err = np.degrees(np.arccos(np.clip((np.trace(gt_R.T @ est_R) - 1)/2, -1, 1)))
        t_err = np.linalg.norm(gt_t - est_t)

        return {"r_err": r_err, "t_err": t_err, "est_t": est_t, "gt_t": gt_t, "matches": len(f0_list)}

if __name__ == "__main__":
    base_path = "/home/rueyday/data/Replica/office0"
    
    # Ground truth poses provided in your snippet
    odom_lines = [
        "9.062491181555123454e-01 -2.954311239679592860e-01 3.023788796086531172e-01 -3.569159214564542326e-01 -4.227440547687880690e-01 -6.333245673155291078e-01 6.482186796076164770e-01 -6.602722315763628336e-01 8.759610522377010340e-17 -7.152764804085384176e-01 -6.988415818870352680e-01 8.192365926179191460e-01 0.000000000000000000e+00 0.000000000000000000e+00 0.000000000000000000e+00 1.000000000000000000e+00",
        "9.117974242635417115e-01 -2.821317573836910064e-01 2.983741419459151611e-01 -3.392391072404580266e-01 -4.106403013665013702e-01 -6.264533920059638383e-01 6.625184454321639826e-01 -6.529105261083280043e-01 8.898370098269448719e-17 -7.266070596407748772e-01 -6.870532591292960456e-01 8.089290835703050186e-01 0.000000000000000000e+00 0.000000000000000000e+00 0.000000000000000000e+00 1.000000000000000000e+00"
    ]

    reg = NiceSlamRegistration()
    res = reg.run(
        f"{base_path}/results/frame000000.jpg", f"{base_path}/results/frame000001.jpg",
        f"{base_path}/results/depth000000.png", f"{base_path}/results/depth000001.png",
        odom_lines[0], odom_lines[1]
    )

    if res:
        print(f"\n--- Registration for office0 ---")
        print(f"Valid Matches: {res['matches']}")
        print(f"Rot Error:     {res['r_err']:.6f} deg")
        print(f"Trans Error:   {res['t_err']:.6f} m")
        print(f"Estimated t:   {res['est_t']}")
        print(f"Ground Truth t: {res['gt_t']}")