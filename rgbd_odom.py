import numpy as np
import os
import time
from src.refined_optimizer import GrassmannianRefine
from scipy.spatial.transform import Rotation as R_tool

def load_lines(file_path):
    raw = np.loadtxt(file_path, skiprows=1)
    sp, ep = raw[:, :3], raw[:, 3:6]
    d_ = (ep - sp) / (np.linalg.norm(ep - sp, axis=1, keepdims=True) + 1e-12)
    b_ = sp - np.einsum('ij,ij->i', sp, d_)[:, None] * d_
    return np.hstack([sp, ep, d_]), b_

OUTPUT_FILE = 'odom.txt'
NUM_FRAMES = 399
Exexution_time = [0.0 for x in range(NUM_FRAMES)]
T_abs = np.eye(4)
optimizer = GrassmannianRefine({'transWidth': 1.0, 'transThresh': 0.003, 'pairThresh': 0.03})

with open(OUTPUT_FILE, 'w') as f: pass

for frame_idx in range(NUM_FRAMES):
    print(f"Frame {frame_idx} ")
    
    model_data, model_b = load_lines(f'/home/rueyday/data/office0/model_{frame_idx}.txt')
    data_data,  data_b  = load_lines(f'/home/rueyday/data/office0/data_{frame_idx}.txt')
    
    start_time = time.perf_counter()
    R_rel = optimizer.solve_rotation(model_data[:, 6:9], data_data[:, 6:9])
    pairs = optimizer.get_potential_pairs(model_data[:, 6:9], data_data[:, 6:9], R_rel)
    t_int, s_int = optimizer.solve_sim3(pairs, data_b, data_data[:, 6:9], model_b, iterations=12)
    
    T_rel = np.eye(4)
    T_rel[:3, :3] = s_int * R_rel
    T_rel[:3, 3] = -t_int
    T_abs = T_abs @ T_rel

    dt = time.perf_counter() - start_time
    t_abs = T_abs[:3, 3]
    q_abs = R_tool.from_matrix(T_abs[:3, :3]).as_quat()

    print(f"Time: {dt:.4f}s | Pos: {t_abs.round(3)} | Scale: {s_int:.3f}")
    Exexution_time[frame_idx] = dt

    with open(OUTPUT_FILE, 'a') as f:
        f.write(f"{frame_idx*0.5:.2f} {t_abs[0]:.7f} {t_abs[1]:.7f} {t_abs[2]:.7f} "
                f"{q_abs[0]:.7f} {q_abs[1]:.7f} {q_abs[2]:.7f} {q_abs[3]:.7f}\n")

avg_time = sum(Exexution_time) / NUM_FRAMES
print(f"Average execution time per frame: {avg_time:.4f}s")