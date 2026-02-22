import numpy as np
import os
import time
import networkx as nx
from src.optimizer import GrassmannianBnB, load_lines, compute_b_at_t, disp_dist_batch
from scipy.spatial.transform import Rotation as R_tool

def parse_config(path):
    conf = {}
    if not os.path.exists(path):
        return conf
    with open(path, 'r') as f:
        for line in f:
            if '->' in line:
                parts = line.split(')->(')
                key = parts[0].strip('(').strip()
                val = float(parts[1].strip(')\n').strip())
                conf[key] = val
    return conf

def exact_max_clique(adj: np.ndarray) -> list:
    """
    Exact maximum clique via networkx Bron-Kerbosch.
    Fast enough for |V| <= ~150 (typical clique candidate set size here).
    Falls back to approximation for larger graphs.
    """
    G = nx.from_numpy_array(adj)
    if len(G) <= 200:
        # Exact: returns all maximal cliques, pick largest
        clique = max(nx.find_cliques(G), key=len)
    else:
        # Approximation for large graphs
        clique = nx.approximation.clique.large_clique_size(G)
    return [int(v) for v in clique]

def make_T(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """4×4 SE(3) matrix: p_out = R * p_in + t."""
    T = np.eye(4)
    T[:3, :3] = R
    T[:3,  3] = t
    return T


def verify_translation_sign(b_data, d_data, b_model, R, t_int,
                              trans_thresh: float = 0.007) -> np.ndarray:
    """
    The Grassmannian displacement cost can converge to +t or -t with similar
    cost values near zero.  After BnB, pick the sign that gives more inliers
    against the true displacement metric.
    Returns t_int with the correct sign.
    """
    def count_inliers(t):
        bdt  = compute_b_at_t(b_data, d_data, t)
        bRt  = (R @ bdt.T).T
        psi  = disp_dist_batch(bRt, b_model)
        return int(np.sum(psi < trans_thresh))

    n_pos = count_inliers( t_int)
    n_neg = count_inliers(-t_int)

    if n_neg > n_pos:
        print(f"  [sign flip] +t inliers={n_pos}, -t inliers={n_neg} → flipping t")
        return -t_int
    return t_int

OUTPUT_FILE = 'odom.txt'
NUM_FRAMES = 399

config = parse_config('./config_line.txt')
T_abs = np.eye(4)
avg_time = 0

with open(OUTPUT_FILE, 'w') as f:
    pass

for frame_idx in range(NUM_FRAMES):
    print(f"\n{'='*60}")
    print(f"Frame {frame_idx}")
    print(f"{'='*60}")
    
    model_data, model_b = load_lines(f'/home/rueyday/data/office0/model_{frame_idx}.txt')
    data_data,  data_b  = load_lines(f'/home/rueyday/data/office0/data_{frame_idx}.txt')
    m_dirs = model_data[:, 6:9]
    d_dirs = data_data[:,  6:9]

    start_time = time.perf_counter()
    # 2. Rotation BnB
    optimizer = GrassmannianBnB(config)
    R_rel = optimizer.solve_rotation(m_dirs, d_dirs)
    print(f"\nR_rel:\n{R_rel}")

    # 3. Correspondence pairs (hard-coded 0.03 threshold)
    pairs = optimizer.get_potential_pairs(m_dirs, d_dirs, R_rel)
    print(f"Pair num: {len(pairs)}")

    # 4. Consistency graph (hard-coded 0.3 threshold)
    adj = optimizer.build_consistency_graph(model_data, data_data, pairs)
    print(f"Graph: |V|={len(pairs)}, |E|={np.sum(adj)//2}")

    # 5. Exact max clique via networkx Bron-Kerbosch
    clique = exact_max_clique(adj)
    print(f"Max clique (exact): {len(clique)}")

    # 6. Translation BnB on max-clique lines
    mc_b_data  = data_b[  [pairs[ci][1] for ci in clique]]
    mc_d_data  = d_dirs[  [pairs[ci][1] for ci in clique]]
    mc_b_model = model_b[ [pairs[ci][0] for ci in clique]]

    t_int = optimizer.solve_translation(mc_b_data, mc_d_data, mc_b_model)

    # 7. Sign disambiguation: Grassmannian cost is nearly symmetric around 0,
    #    so the BnB can converge to +t or -t with similar cost.
    #    Pick the sign that gives more displacement inliers.
    # t_int = verify_translation_sign(
    #     mc_b_data, mc_d_data, mc_b_model, R_rel, t_int,
    #     config.get('TranslationMSEThresh', 0.007))

    # 8. Build relative SE(3) in TUM camera-to-world convention
    # The translation of the camera center in the previous frame's 
    # coordinates is -R_rel^T @ t_int.
    T_rel = np.eye(4)
    T_rel[:3, :3] = R_rel
    T_rel[:3, 3]  =  - R_rel @ t_int

    # 9. Accumulate: T_abs_i = T_abs_{i-1} @ T_rel_i
    #    (T_rel maps camera_i coords → camera_{i-1} coords in world frame)
    T_abs = T_abs @ T_rel

    end_time = time.perf_counter()
    avg_time = (end_time - start_time)/NUM_FRAMES

    print(f"Cumulated Execute time:  {avg_time}")

    # Extract absolute pose and write TUM format
    R_abs = T_abs[:3, :3]
    t_abs = T_abs[:3,  3]
    q_abs = R_tool.from_matrix(R_abs)
    qx, qy, qz, qw = q_abs.as_quat()

    print(f"Abs t: {t_abs.round(4)}")
    print(f"Abs q: [{qx:.5f} {qy:.5f} {qz:.5f} {qw:.5f}]")

    timestamp = frame_idx * 0.5
    with open(OUTPUT_FILE, 'a') as f:
        f.write(f"{timestamp:.2f} "
                f"{t_abs[0]:.7f} {t_abs[1]:.7f} {t_abs[2]:.7f} "
                f"{qx:.7f} {qy:.7f} {qz:.7f} {qw:.7f}\n")

print(f"\nTrajectory written to {OUTPUT_FILE}")
