import numpy as np
from scipy.spatial.transform import Rotation as R
from bnb_solver import BnBSolver

def generate_noisy_replica_data(num_features=15, noise_std=0.02):
    """
    Generates synthetic affine lines with noise to test robustness.
    """
    # 1. Ground Truth Transformation
    true_R = R.from_euler('zyx', [0.4, -0.1, 0.2]).as_matrix()
    true_t = np.array([0.5, 0.8, -0.2])

    source_features = []
    target_features = []

    for _ in range(num_features):
        # Create a line: direction d and anchor point p
        d = np.random.randn(3, 1)
        d /= np.linalg.norm(d)
        p = np.random.uniform(-2, 2, (3, 1))
        
        # Calculate b0 (the point on the line closest to the origin)
        b0 = p - (d.T @ p) * d
        source_features.append({'basis': d, 'b0': b0})

        # --- APPLY TRANSFORMATION ---
        d_t_clean = true_R @ d
        proj_orth = np.eye(3) - d @ d.T

        # Eq (3) from paper for clean transformation
        b0_t_clean = true_R @ b0 + (true_R @ proj_orth @ true_R.T) @ true_t.reshape(3,1)
        
        # Direction Noise
        noise_rot = R.from_rotvec(np.random.normal(0, noise_std, 3)).as_matrix()
        d_t_noisy = noise_rot @ d_t_clean
        
        # Position Noise
        b0_t_noisy = b0_t_clean + np.random.normal(0, noise_std, (3, 1))
        
        # Ensure b0 remains orthogonal to d (required by Affine Grassmannian theory)
        b0_t_noisy = b0_t_noisy - (d_t_noisy.T @ b0_t_noisy) * d_t_noisy

        target_features.append({'basis': d_t_noisy, 'b0': b0_t_noisy})

    return source_features, target_features, true_R, true_t

if __name__ == "__main__":
    src, tgt, gt_R, gt_t = generate_noisy_replica_data(num_features=80, noise_std=0.05)
    
    print("Initializing BnB Solver with Noisy Data...")
    solver = BnBSolver(src, tgt)
    est_R, est_t = solver.branch_and_bound()
    
    rot_error = np.linalg.norm(R.from_matrix(gt_R.T @ est_R).as_rotvec(), ord=2)
    t_error = np.linalg.norm(gt_t - est_t)

    print("\nRESULTS WITH NOISE")
    print("="*40)
    print(f"Rotation Error (deg):    {np.degrees(rot_error):.4f}")
    print(f"Translation Error (m):  {t_error:.4f}")