import numpy as np
from scipy.spatial.transform import Rotation as R

def stack_delta_poses_exact_notebook(delta_file, output_file):
    """
    Exact replication of the toy_example.ipynb stacking code.
    """
    print("Loading delta poses from:", delta_file)
    odometry_data = np.loadtxt(delta_file)
    
    if odometry_data.ndim == 1:
        odometry_data = odometry_data.reshape(1, -1)
    
    print(f"Loaded {len(odometry_data)} delta poses")
    print(f"First delta pose: {odometry_data[0]}")
    
    poses = []
    pose = np.eye(4)
    
    for i in range(len(odometry_data)):
        odometry_result = np.eye(4)
        delta_pose = odometry_data[i]
        
        # Exact notebook code
        rotation = R.from_quat([delta_pose[3], delta_pose[4], delta_pose[5], delta_pose[6]]).as_matrix()
        se3 = np.eye(4)
        se3[:3, :3] = rotation
        se3[:3, 3] = [delta_pose[0], delta_pose[1], delta_pose[2]]
        
        odometry_result[:3, :3] = rotation
        odometry_result[:3, 3] = se3[:3, 3]
        
        pose = np.dot(pose, odometry_result)
        poses.append((0.5 * i, pose))
    
    # Write trajectory (exact notebook format)
    with open(output_file, 'w') as file:
        for timestamp, pose_mat in poses:
            rotation = R.from_matrix(pose_mat[:3, :3])
            q = rotation.as_quat()  # Returns (x, y, z, w)
            translation = pose_mat[:3, 3]
            file.write(f"{timestamp} {translation[0]} {translation[1]} {translation[2]} {q[0]} {q[1]} {q[2]} {q[3]}\n")
    
    print(f"Wrote {len(poses)} poses to {output_file}")
    print(f"Timestamp range: {poses[0][0]} to {poses[-1][0]}")
    
    # Compute path length for debugging
    path_length = 0
    for i in range(1, len(poses)):
        pos_prev = poses[i-1][1][:3, 3]
        pos_curr = poses[i][1][:3, 3]
        path_length += np.linalg.norm(pos_curr - pos_prev)
    print(f"Path length: {path_length:.3f} m")

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        delta_file = sys.argv[1]
    else:
        delta_file = "office0_delta.txt"
    
    if len(sys.argv) > 2:
        output_file = sys.argv[2]
    else:
        output_file = "office0_notebook_exact.txt"
    
    print("="*60)
    print("EXACT NOTEBOOK REPLICATION")
    print("="*60)
    stack_delta_poses_exact_notebook(delta_file, output_file)
    
    print("\n" + "="*60)
    print("TEST:")
    print(f"  evo_ape tum {output_file} /home/rueyday/office0_gt.txt -pa --plot_mode xyz")
    print(f"  evo_traj tum {output_file} --ref /home/rueyday/office0_gt.txt -pa --plot_mode xyz")