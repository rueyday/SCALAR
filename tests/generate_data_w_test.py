import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation as R
from grassmannian_affine import AffineGrassmannian
from scipy.optimize import minimize, differential_evolution

def generate_noisy_sim3_data(num_features=15, noise_std=0.02):
    true_R = R.from_euler('zyx', [0.4, -0.1, 0.2]).as_matrix()
    true_t = np.array([0.5, 0.8, -0.2])
    true_s = 2.5  # Scale factor

    source_features = []
    target_features = []

    for _ in range(num_features):
        d = np.random.randn(3, 1)
        d /= np.linalg.norm(d)
        p = np.random.uniform(-2, 2, (3, 1))
        b0 = p - (d.T @ p) * d
        source_features.append({'basis': d, 'b0': b0})

        # --- APPLY SIM(3) TRANSFORMATION ---
        d_t_clean = true_R @ d
        proj_orth_t = np.eye(3) - d_t_clean @ d_t_clean.T
        b0_t_clean = true_s * (true_R @ b0) + proj_orth_t @ true_t.reshape(3,1)
        
        # Noise
        d_t_noisy = R.from_rotvec(np.random.normal(0, noise_std, 3)).as_matrix() @ d_t_clean
        b0_t_noisy = b0_t_clean + np.random.normal(0, noise_std, (3, 1))
        b0_t_noisy = b0_t_noisy - (d_t_noisy.T @ b0_t_noisy) * d_t_noisy

        target_features.append({'basis': d_t_noisy, 'b0': b0_t_noisy})

    return source_features, target_features, true_R, true_t, true_s

def plot_registration(src, tgt, R_est, t_est, s_est):
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    length = 2.0 # Length of line to draw
    
    for i in range(len(src)):
        # 1. Source Lines (Blue)
        p0_s = src[i]['b0']
        d_s = src[i]['basis']
        line_s = np.hstack([p0_s - d_s * length, p0_s + d_s * length])
        ax.plot(line_s[0], line_s[1], line_s[2], color='blue', alpha=0.3, label='Source' if i==0 else "")

        # 2. Target Lines (Black Dashed)
        p0_t = tgt[i]['b0']
        d_t = tgt[i]['basis']
        line_t = np.hstack([p0_t - d_t * length, p0_t + d_t * length])
        ax.plot(line_t[0], line_t[1], line_t[2], 'k--', alpha=0.6, label='Target' if i==0 else "")

        # 3. Transformed Source (Red)
        # Apply s, R, t to the line points
        d_s_trans = R_est @ d_s
        # Transform b0 using the Sim(3) model
        proj_t = np.eye(3) - d_s_trans @ d_s_trans.T
        b0_trans = s_est * (R_est @ p0_s) + proj_t @ t_est.reshape(3,1)
        
        line_trans = np.hstack([b0_trans - d_s_trans * length, b0_trans + d_s_trans * length])
        ax.plot(line_trans[0], line_trans[1], line_trans[2], color='red', linewidth=2, label='Recovered' if i==0 else "")

    ax.set_title(f"Sim(3) Registration Result (Scale={s_est:.2f})")
    ax.legend()
    plt.show()

# --- Main Execution ---
if __name__ == "__main__":
    from __main__ import generate_noisy_sim3_data # Assumes the generator is in scope
    
    # Generate data
    src, tgt, gt_R, gt_t, gt_s = generate_noisy_sim3_data(num_features=15, noise_std=0.02)
    
    # Solve Rotation
    res_r = differential_evolution(AffineGrassmannian.rotation_cost, 
                                   bounds=[(-np.pi, np.pi)]*3, args=(src, tgt))
    est_R = R.from_rotvec(res_r.x).as_matrix()

    # Solve Scale and Translation
    res_st = minimize(AffineGrassmannian.similarity_cost, np.array([0,0,0,1.0]), args=(est_R, src, tgt))
    est_t, est_s = res_st.x[:3], res_st.x[3]
    
    rot_err = np.degrees(np.linalg.norm(R.from_matrix(gt_R.T @ est_R).as_rotvec()))
    t_err = np.linalg.norm(gt_t - est_t)
    s_err = abs(gt_s - est_s)

    print(f"Rotation Error: {rot_err:.4f} deg")
    print(f"Translation Error: {t_err:.4f}")
    print(f"Scale Error: {s_err:.4f} (Estimated: {est_s:.4f}, True: {gt_s:.4f})")
    
    # Visualize
    plot_registration(src, tgt, est_R, est_t, est_s)