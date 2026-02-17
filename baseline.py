import numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.linalg import svd

def load_pc_from_txt(filename):
    """Load point cloud from txt file"""
    try:
        data = np.loadtxt(filename, skiprows=1, usecols=(0, 1, 2), dtype=np.float64)
        return data
    except Exception:
        return None

def register_grassmann(model, data):
    """Returns R, T such that: data ≈ R @ model + T"""
    mu_m = np.mean(model, axis=0)
    mu_d = np.mean(data, axis=0)
    
    M = model - mu_m
    D = data - mu_d
    
    H = M.T @ D 
    U, S, Vt = svd(H)
    
    Rot = Vt.T @ U.T
    
    if np.linalg.det(Rot) < 0:
        Vt[-1, :] *= -1
        Rot = Vt.T @ U.T
    
    t = mu_d - Rot @ mu_m
    
    return Rot, t

def compute_delta_poses_cpp_style(start_idx, end_idx, data_dir, output_file):
    """
    Compute delta poses EXACTLY as C++ does: t = -R @ T
    This creates INVERSE transformations!
    """
    delta_poses = []
    
    for i in range(start_idx, end_idx):
        model_path = f"{data_dir}/model_{i}.txt"
        data_path = f"{data_dir}/data_{i}.txt"
        
        pc_m = load_pc_from_txt(model_path)
        pc_d = load_pc_from_txt(data_path)
        
        if pc_m is not None and pc_d is not None:
            # Register: data ≈ R @ model + T
            Rot, T = register_grassmann(pc_m, pc_d)
            
            # C++ line 67: t = -R * T (creates INVERSE transform!)
            t = -Rot @ T
            
            # Convert to quaternion
            q = R.from_matrix(Rot).as_quat()  # [x, y, z, w]
            
            # Output: t_x t_y t_z q_x q_y q_z q_w
            line = f"{t[0]:.6f} {t[1]:.6f} {t[2]:.6f} {q[0]:.6f} {q[1]:.6f} {q[2]:.6f} {q[3]:.6f}"
            delta_poses.append(line)
    
    with open(output_file, "w") as f:
        f.write("\n".join(delta_poses))
    
    print(f"Generated {len(delta_poses)} delta poses (C++ style)")
    return len(delta_poses)

def stack_delta_poses_CORRECTED(delta_file, output_file):
    """
    CORRECTED stacking: The C++ output contains INVERSE transforms!
    We need to invert them before accumulating.
    
    C++ outputs: [R, t] where t = -R @ T
    This SE(3) = T_data_to_model (INVERSE of what we want!)
    
    We need to INVERT each delta before accumulating.
    """
    print(f"Loading delta poses from: {delta_file}")
    odometry_data = np.loadtxt(delta_file)
    
    if odometry_data.ndim == 1:
        odometry_data = odometry_data.reshape(1, -1)
    
    print(f"Loaded {len(odometry_data)} delta poses")
    
    poses = []
    pose = np.eye(4)
    
    for i in range(len(odometry_data)):
        delta = odometry_data[i]
        
        # Build SE(3) from C++ output
        rotation = R.from_quat([delta[3], delta[4], delta[5], delta[6]]).as_matrix()
        se3_inverse = np.eye(4)
        se3_inverse[:3, :3] = rotation
        se3_inverse[:3, 3] = [delta[0], delta[1], delta[2]]
        
        # CRITICAL: This is the INVERSE transform, so invert it!
        se3_forward = np.linalg.inv(se3_inverse)
        
        # Now accumulate the FORWARD transform
        pose = pose @ se3_forward
        poses.append((0.5 * i, pose))
    
    # Write trajectory
    with open(output_file, 'w') as file:
        for timestamp, pose_mat in poses:
            rotation = R.from_matrix(pose_mat[:3, :3])
            q = rotation.as_quat()
            translation = pose_mat[:3, 3]
            file.write(f"{timestamp} {translation[0]} {translation[1]} {translation[2]} {q[0]} {q[1]} {q[2]} {q[3]}\n")
    
    print(f"Wrote {len(poses)} poses to {output_file}")
    
    # Compute path length
    path_length = 0
    for i in range(1, len(poses)):
        pos_prev = poses[i-1][1][:3, 3]
        pos_curr = poses[i][1][:3, 3]
        path_length += np.linalg.norm(pos_curr - pos_prev)
    print(f"Path length: {path_length:.3f} m")
    
    return path_length

if __name__ == "__main__":
    DATA_DIR = "/home/rueyday/data/office0"
    DELTA_FILE = "office0_delta.txt"
    
    print("="*60)
    print("STEP 1: Generate delta poses (C++ style)")
    print("="*60)
    n_poses = compute_delta_poses_cpp_style(0, 399, DATA_DIR, DELTA_FILE)
    
    print("\n" + "="*60)
    print("STEP 2: Stack WITH INVERSION (CORRECTED)")
    print("="*60)
    path_corrected = stack_delta_poses_CORRECTED(DELTA_FILE, "office0_corrected.txt")
    
    print("\n" + "="*60)
    print("STEP 3: Stack WITHOUT INVERSION (notebook style)")
    print("="*60)
    # Also try without inversion to compare
    from stack import stack_delta_poses_exact_notebook
    stack_delta_poses_exact_notebook(DELTA_FILE, "office0_notebook.txt")
    
    print("\n" + "="*60)
    print("COMPARISON:")
    print("="*60)
    print("Test CORRECTED (with inversion):")
    print("  evo_ape tum office0_corrected.txt /home/rueyday/office0_gt.txt -pa --plot_mode xyz")
    print("\nTest NOTEBOOK (without inversion):")
    print("  evo_ape tum office0_notebook.txt /home/rueyday/office0_gt.txt -pa --plot_mode xyz")
    print("\nWhichever has LOWER error is correct!")