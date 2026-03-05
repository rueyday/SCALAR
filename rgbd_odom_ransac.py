import numpy as np
import time
from scipy.spatial.transform import Rotation as R_tool
from src.ransac_optimizer import run_rotation_ransac, refine_translation_convex

def load_lines(file_path):
    raw = np.loadtxt(file_path, skiprows=1)
    sp, ep = raw[:, :3], raw[:, 3:6]
    
    d = (ep - sp) / (np.linalg.norm(ep - sp, axis=1, keepdims=True) + 1e-12)
    m = np.cross(sp, d) # Moment m = p x d
    
    return np.hstack([m, d]).T

DATA_PATH = '/home/rueyday/data/office0/'
OUTPUT_FILE = 'odom_ransac.txt'
NUM_FRAMES = 399
T_abs = np.eye(4)
Last_scale = -1.0
Execution_time = [0.0 for x in range(NUM_FRAMES)]

with open(OUTPUT_FILE, 'w') as f: pass
for frame_idx in range(NUM_FRAMES):

    start_time = time.perf_counter()
    p_model = load_lines(f'{DATA_PATH}model_{frame_idx}.txt')
    p_data  = load_lines(f'{DATA_PATH}data_{frame_idx}.txt')
    
    R_rel, inlier_mask = run_rotation_ransac(p_data, p_model, max_iterations=600, angle_threshold_deg=0.5)

    if inlier_mask is not None and np.sum(inlier_mask) >= 2:
        p1_inliers = p_data[:, inlier_mask].copy()
        p2_inliers = p_model[:, inlier_mask]
        for i in range(p1_inliers.shape[1]):
            if np.dot(R_rel @ p1_inliers[3:, i], p2_inliers[3:, i]) < 0:
                p1_inliers[:, i] *= -1
        
        t_rel, s_rel = refine_translation_convex(p1_inliers, p2_inliers, R_rel, Last_scale)
        Last_scale = s_rel
        inliers = np.sum(inlier_mask)
    else:
        R_rel, t_rel, inliers = np.eye(3), np.zeros((3,1)), 0
    
    T_rel = np.eye(4)
    if R_rel is not None:
        T_rel[:3, :3] = R_rel
        T_rel[:3, 3] = t_rel.flatten()
    
    T_abs = T_abs @ T_rel
    dt = time.perf_counter() - start_time
    
    t_vec = T_abs[:3, 3]
    q_vec = R_tool.from_matrix(T_abs[:3, :3]).as_quat()
    Execution_time[frame_idx] = dt

    print(f"Frame {frame_idx:03d} | Inliers: {inliers:03d} | Time: {dt:.4f}s | s: {s_rel:.4f}")
    with open(OUTPUT_FILE, 'a') as f:
        f.write(f"{frame_idx*0.5:.2f} {t_vec[0]:.7f} {t_vec[1]:.7f} {t_vec[2]:.7f} "
                f"{q_vec[0]:.7f} {q_vec[1]:.7f} {q_vec[2]:.7f} {q_vec[3]:.7f}\n")

avg_time = sum(Execution_time) / NUM_FRAMES
print(f"Average execution time per frame: {avg_time:.4f}s")