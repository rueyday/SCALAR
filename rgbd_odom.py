import numpy as np
import os
from src.optimizer import GrassmannianBnB, load_lines_full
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


# ── 1. Load data ──────────────────────────────────────────────────────────────
config = parse_config('./config_line.txt')

for i in range(5):
    # Returns (N,9) array [sp|ep|d_] and (N,3) b_ array
    model_data, model_b = load_lines_full(f'/home/rueyday/data/office0/model_{i}.txt')
    data_data,  data_b  = load_lines_full(f'/home/rueyday/data/office0/data_{i}.txt')

    m_dirs = model_data[:, 6:9]   # unit directions
    d_dirs = data_data[:,  6:9]

    # ── 2. Rotation BnB ───────────────────────────────────────────────────────────
    optimizer = GrassmannianBnB(config)
    R_opt = optimizer.solve_rotation(m_dirs, d_dirs)

    print("\nOptimal Rotation Matrix:")
    print(R_opt)

    # ── 3. Correspondence pairs (threshold 0.03, hard-coded) ─────────────────────
    pairs = optimizer.get_potential_pairs(m_dirs, d_dirs, R_opt)
    print(f"Pair num: {len(pairs)}")

    # ── 4. Consistency graph (threshold 0.3, hard-coded) ─────────────────────────
    adj = optimizer.build_consistency_graph(model_data, data_data, pairs)
    print(f"Graph stats: |V| = {len(pairs)}, |E| = {np.sum(adj) // 2}")

    # ── 5. Max clique (greedy – replace with PMC for exact result) ────────────────
    #   Here we use a simple greedy clique as a stand-in for the C++ PMC library.
    #   For production use, call out to the pmc binary or use networkx maximum_clique.
    def greedy_max_clique(adj):
        """Greedy approximation: start from highest-degree node, keep compatible."""
        n = len(adj)
        deg = adj.sum(axis=1)
        order = np.argsort(-deg)
        clique = []
        for v in order:
            if all(adj[v, u] for u in clique):
                clique.append(int(v))
        return clique

    max_clique = greedy_max_clique(adj)
    print(f"Max clique size (greedy): {len(max_clique)}")

    # ── 6. Translation BnB using max-clique lines ─────────────────────────────────
    mc_b_data  = data_b[  [pairs[i][1] for i in max_clique]]   # (MC, 3)
    mc_d_data  = d_dirs[  [pairs[i][1] for i in max_clique]]
    mc_b_model = model_b[ [pairs[i][0] for i in max_clique]]

    t_internal = optimizer.solve_translation(mc_b_data, mc_d_data, mc_b_model)

    # ── 7. Convert to world-frame translation ────────────────────────────────────
    # C++ convention:  x_model = R * (x_data + t_internal)
    # World translation: t_world = R * t_internal   (used in output file as -R*t)
    t_world = R_opt @ t_internal

    print("\nOptimal Rotation Matrix:")
    print(R_opt)
    print("\nOptimal Translation Vector (internal t):")
    print(t_internal)
    print("\nWorld Translation -R*t (as written to output file by C++):")
    print(-t_world)

    # ── 8. (Optional) write output in C++ format: tx ty tz qx qy qz qw ──────────
    q = R_tool.from_matrix(R_opt)
    t_out = -t_world
    print(f"\nOutput line: {t_out[0]:.7f} {t_out[1]:.7f} {t_out[2]:.7f} "
        f"{q.as_quat()[0]:.7f} {q.as_quat()[1]:.7f} "
        f"{q.as_quat()[2]:.7f} {q.as_quat()[3]:.7f}")

    with open('odom.txt', 'a') as f:
        f.write(f"{i*0.5:.2f} " 
                f"{t_out[0]:.7f} {t_out[1]:.7f} {t_out[2]:.7f} "
                f"{q.as_quat()[0]:.7f} {q.as_quat()[1]:.7f} "
                f"{q.as_quat()[2]:.7f} {q.as_quat()[3]:.7f}\n")