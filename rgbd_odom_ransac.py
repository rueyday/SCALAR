import numpy as np
import time
from scipy.spatial.transform import Rotation as R_tool
from src.ransac_optimizer import run_ransac  # Import functions from script above

def load_lines_as_plucker(file_path):
    """Loads lines and converts directly to Plucker (6, N) format."""
    raw = np.loadtxt(file_path, skiprows=1)
    sp, ep = raw[:, :3], raw[:, 3:6]
    
    # Direction d
    d = (ep - sp) / (np.linalg.norm(ep - sp, axis=1, keepdims=True) + 1e-12)
    # Moment m = p x d (using start point as p)
    m = np.cross(sp, d)
    
    # RANSAC code expects [moments; directions] based on your provided logic
    return np.hstack([m, d]).T

# --- Parameters ---
DATA_PATH = '/home/rueyday/data/office0/'
OUTPUT_FILE = 'odom_ransac.txt'
NUM_FRAMES = 399
T_abs = np.eye(4)
Exexution_time = [0.0 for x in range(NUM_FRAMES)]

with open(OUTPUT_FILE, 'w') as f: pass

for frame_idx in range(NUM_FRAMES):
    # Load consecutive frames
    p_model = load_lines_as_plucker(f'{DATA_PATH}model_{frame_idx}.txt')
    p_data  = load_lines_as_plucker(f'{DATA_PATH}data_{frame_idx}.txt')
    
    start_time = time.perf_counter()
    
    # Perform Registration mapping Data -> Model (Current -> Previous)
    R_rel, t_rel, inliers, mask = run_ransac(p_data, p_model, max_iterations=500, threshold=0.02)
    
    # Compose Absolute Transformation
    T_rel = np.eye(4)
    if R_rel is not None:
        T_rel[:3, :3] = R_rel
        T_rel[:3, 3] = t_rel.flatten()
    
    T_abs = T_abs @ T_rel
    dt = time.perf_counter() - start_time
    
    # Extract for logging
    t_vec = T_abs[:3, 3]
    q_vec = R_tool.from_matrix(T_abs[:3, :3]).as_quat()

    print(f"Frame {frame_idx:03d} | Inliers: {inliers:03d} | Time: {dt:.4f}s")
    Exexution_time[frame_idx] = dt

    with open(OUTPUT_FILE, 'a') as f:
        f.write(f"{frame_idx*0.5:.2f} {t_vec[0]:.7f} {t_vec[1]:.7f} {t_vec[2]:.7f} "
                f"{q_vec[0]:.7f} {q_vec[1]:.7f} {q_vec[2]:.7f} {q_vec[3]:.7f}\n")

avg_time = sum(Exexution_time) / NUM_FRAMES
print(f"Average execution time per frame: {avg_time:.4f}s")