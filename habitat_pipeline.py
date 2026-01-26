import numpy as np
import cv2
import habitat_sim
from scipy.spatial.transform import Rotation as R
from grassmann_reg import get_orthonormal_basis, grassmann_cost
# from scipy.optimize import minimize
from bnb_solver import bnb_solve

def extract_3d_lines(obs, sensor_spec):
    """Detects 2D lines and lifts them to 3D Camera Space."""
    rgb = obs["color_sensor"][:, :, :3]
    depth = obs["depth_sensor"]
    
    # 1. 2D Line Detection
    fld = cv2.ximgproc.createFastLineDetector()
    lines_2d = fld.detect(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
    
    # 2. Setup Intrinsics
    width, height = sensor_spec.resolution[1], sensor_spec.resolution[0]
    hfov = float(sensor_spec.hfov)
    f = width / (2 * np.tan(np.deg2rad(hfov) / 2))
    cx, cy = width / 2, height / 2

    lines_3d = []
    if lines_2d is None: return []

    for line in lines_2d:
        x1, y1, x2, y2 = line[0].astype(int)
        # Boundary check
        if not (0 <= x1 < width and 0 <= y1 < height and 0 <= x2 < width and 0 <= y2 < height):
            continue
        
        z1, z2 = depth[y1, x1], depth[y2, x2]
        if z1 <= 0.1 or z2 <= 0.1: continue # Filter invalid depth

        # 3. Project to 3D Camera Space
        p1 = np.array([(x1 - cx) * z1 / f, -(y1 - cy) * z1 / f, -z1])
        p2 = np.array([(x2 - cx) * z2 / f, -(y2 - cy) * z2 / f, -z2])
        
        direction = p2 - p1
        length = np.linalg.norm(direction)
        
        if length < 0.2: continue # Filter out tiny noisy segments
        
        lines_3d.append({
            "dir": direction / length,
            "pos": (p1 + p2) / 2, # Midpoint
            "2d": [x1, y1, x2, y2]
        })
    return lines_3d

def find_matches(lines_ref, lines_src, dist_thresh=0.5):
    """Simple greedy matcher between two sets of 3D lines."""
    matched_ref = []
    matched_src = []
    
    for l_s in lines_src:
        best_dist = float('inf')
        best_match = None
        for l_r in lines_ref:
            # Distance = (Angular discrepancy) + (Position discrepancy)
            # Use absolute dot product because direction can be flipped
            angle_dist = 1 - np.abs(np.dot(l_s["dir"], l_r["dir"]))
            pos_dist = np.linalg.norm(l_s["pos"] - l_r["pos"])
            
            # Weighted total distance
            total = angle_dist + pos_dist * 0.2
            if total < best_dist:
                best_dist = total
                best_match = l_r
        
        if best_dist < dist_thresh:
            matched_ref.append(best_match)
            matched_src.append(l_s)
            
    return matched_ref, matched_src

def run_registration(lines_ref, lines_src):
    """Converts matched lines to Grassmannian and optimizes."""
    m_ref, m_src = find_matches(lines_ref, lines_src)
    print(f"Matched {len(m_ref)} line pairs.")
    
    if len(m_ref) < 3:
        print("Error: Not enough matches to register.")
        return None, None

    # Prepare Grassmannian structures
    target_projections = []
    source_bases = []
    
    for lr, ls in zip(m_ref, m_src):
        # Target (Reference Frame)
        Y_t = get_orthonormal_basis(lr["dir"], lr["pos"])
        target_projections.append(Y_t @ Y_t.T)
        # Source (Moving Frame)
        source_bases.append(get_orthonormal_basis(ls["dir"], ls["pos"]))

    # Solve
    # res = minimize(grassmann_cost, np.zeros(6), args=(source_bases, target_projections), method='L-BFGS-B')
    
    # est_rot = R.from_euler('zyx', res.x[:3]).as_matrix()
    # est_t = res.x[3:]
    best_params_q = bnb_solve(grassmann_cost, source_bases, target_projections, rot_range=np.pi)

    est_q = best_params_q[:4]
    est_t = best_params_q[4:]
    est_rot = R.from_quat(est_q).as_matrix()
    return est_rot, est_t

def visualize_matches(obs1, obs2, lines1, lines2):
    """Stitches two frames and draws detection results."""
    img1 = obs1["color_sensor"][:, :, :3].copy()
    img2 = obs2["color_sensor"][:, :, :3].copy()
    
    for l in lines1:
        x1, y1, x2, y2 = l["2d"]
        cv2.line(img1, (x1, y1), (x2, y2), (0, 255, 0), 2)
    for l in lines2:
        x1, y1, x2, y2 = l["2d"]
        cv2.line(img2, (x1, y1), (x2, y2), (255, 0, 0), 2)
        
    combined = np.hstack((img1, img2))
    cv2.imshow("Line Detections (Green=Ref, Blue=Src)", combined)
    cv2.waitKey(1)