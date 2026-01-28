import numpy as np
from scipy.spatial.transform import Rotation as R
from grassmannian_affine import AffineGrassmannian
from scipy.optimize import minimize, differential_evolution

def generate_noisy_replica_data(num_features=15, noise_std=0.02):
    true_R = R.from_euler('zyx', [0.4, -0.1, 0.2]).as_matrix()
    true_t = np.array([0.5, 0.8, -0.2])

    source_features = []
    target_features = []

    for _ in range(num_features):
        d = np.random.randn(3, 1)
        d /= np.linalg.norm(d)
        p = np.random.uniform(-2, 2, (3, 1))
        
        # Calculate b0 (the point on the line closest to the origin)
        b0 = p - (d.T @ p) * d
        source_features.append({'basis': d, 'b0': b0})

        # --- APPLY TRANSFORMATION ---
        d_t_clean = true_R @ d
        proj_orth = np.eye(3) - d @ d.T
        b0_t_clean = true_R @ b0 + (true_R @ proj_orth @ true_R.T) @ true_t.reshape(3,1)
        
        # Direction Noise
        noise_rot = R.from_rotvec(np.random.normal(0, noise_std, 3)).as_matrix()
        d_t_noisy = noise_rot @ d_t_clean
        
        # Position Noise
        b0_t_noisy = b0_t_clean + np.random.normal(0, noise_std, (3, 1))
        
        # Ensure b0 remains orthogonal to d
        b0_t_noisy = b0_t_noisy - (d_t_noisy.T @ b0_t_noisy) * d_t_noisy

        target_features.append({'basis': d_t_noisy, 'b0': b0_t_noisy})

    return source_features, target_features, true_R, true_t

if __name__ == "__main__":
    src, tgt, gt_R, gt_t = generate_noisy_replica_data(num_features=40, noise_std=0.05)
    
    result_rot = differential_evolution(
        AffineGrassmannian.rotation_cost,
        bounds=[(-np.pi, np.pi)] * 3,
        args=(src, tgt),
        tol=1e-6
    )

    est_R = R.from_rotvec(result_rot.x).as_matrix()

    result_t = minimize(
        AffineGrassmannian.translation_cost,
        x0=np.zeros(3),
        args=(est_R, src, tgt),
        method='L-BFGS-B'
    )

    est_t = result_t.x
    
    rot_error = np.linalg.norm(R.from_matrix(gt_R.T @ est_R).as_rotvec(), ord=2)
    t_error = np.linalg.norm(gt_t - est_t)

    print("\nRESULTS WITH NOISE")
    print("="*40)
    print(f"Rotation Error (deg):    {np.degrees(rot_error):.4f}")
    print(f"Translation Error (m):  {t_error:.4f}")