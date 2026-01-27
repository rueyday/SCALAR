import numpy as np
import cv2
import habitat_sim
from scipy.spatial.transform import Rotation as R
from bnb_solver import BnBSolver
from grassmannian_affine import geodesic_cost 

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
        if not (0 <= x1 < width and 0 <= y1 < height and 0 <= x2 < width and 0 <= y2 < height):
            continue
        
        z1, z2 = depth[y1, x1], depth[y2, x2]
        if z1 <= 0.1 or z2 <= 0.1: continue 

        # 3. Project to 3D Camera Space
        p1 = np.array([(x1 - cx) * z1 / f, -(y1 - cy) * z1 / f, -z1])
        p2 = np.array([(x2 - cx) * z2 / f, -(y2 - cy) * z2 / f, -z2])
        
        direction = p2 - p1
        length = np.linalg.norm(direction)
        
        if length < 0.2: continue 
        
        lines_3d.append({
            "dir": direction / length,
            "pos": (p1 + p2) / 2,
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
            # Distance = Angular discrepancy + Position discrepancy
            angle_dist = 1 - np.abs(np.dot(l_s["dir"], l_r["dir"]))
            pos_dist = np.linalg.norm(l_s["pos"] - l_r["pos"])
            
            total = angle_dist + pos_dist * 0.2
            if total < best_dist:
                best_dist = total
                best_match = l_r
        
        if best_dist < dist_thresh:
            matched_ref.append(best_match)
            matched_src.append(l_s)
            
    return matched_ref, matched_src

def run_registration(lines_ref, lines_src):
    """
    Registers two Replica frames using the Affine Grassmannian BnB solver.
    """
    m_ref, m_src = find_matches(lines_ref, lines_src, dist_thresh=0.5)
    print(f"--- Registration: Found {len(m_ref)} matches ---")
    
    if len(m_ref) < 4: # Research paper suggests at least 4 for stability
        print("Warning: Insufficient matches for global registration.")
        return None, None

    source_features = []
    target_features = []
    
    for lr, ls in zip(m_ref, m_src):
        # Format Source (Moving Frame)
        d_s = ls["dir"].reshape(3, 1)
        p_s = ls["pos"].reshape(3, 1)
        # Calculate b0: point on line closest to origin
        b0_s = p_s - (d_s.T @ p_s) * d_s
        source_features.append({'basis': d_s, 'b0': b0_s})

        # Format Target (Reference Frame)
        d_t = lr["dir"].reshape(3, 1)
        p_t = lr["pos"].reshape(3, 1)
        b0_t = p_t - (d_t.T @ p_t) * d_t
        target_features.append({'basis': d_t, 'b0': b0_t})

    # Initialize the BnB Solver with extracted features
    print("Running Global BnB Optimization on Affine Grassmannian...")
    solver = BnBSolver(source_features, target_features)
    
    # Solve for R and t
    est_R, est_t = solver.branch_and_bound()

    print(f"Registration Complete.")
    print(f"Est Translation: {est_t}")
    print(f"Est Rotation (Euler): {R.from_matrix(est_R).as_euler('zyx', degrees=True)}")
    
    return est_R, est_t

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
    cv2.imshow("Habitat Simulation Line Registration (Green=Ref, Blue=Src)", combined)
    cv2.waitKey(1)