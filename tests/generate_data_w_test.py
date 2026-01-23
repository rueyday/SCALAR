import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from grassmann_reg import get_orthonormal_basis, grassmann_cost
import numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.optimize import minimize
from scipy.optimize import differential_evolution

# --- CONFIGURATION ---
np.random.seed(42)
num_lines = 6 
noise_level = 0.05
true_rot = R.from_euler('zyx', [0.5, 0.3, 0.1]).as_matrix()
true_t = np.array([1.5, -0.5, 2.0])

source_data = [] # Stores (d, p)
target_data = [] # Stores (d_noisy, p_noisy)
source_bases = []
target_projections = []

# Generate Noisy Data
for _ in range(num_lines):
    # Create Source
    p = np.random.uniform(-5, 5, 3)
    d = np.random.uniform(-1, 1, 3)
    d /= np.linalg.norm(d)
    source_data.append((d, p))
    source_bases.append(get_orthonormal_basis(d, p))
    
    # Transform to create Target
    p_t = true_rot @ p + true_t
    d_t = true_rot @ d
    
    if noise_level > 0:
        # Orientation noise
        n_rot = R.from_rotvec(np.random.normal(0, noise_level, 3)).as_matrix()
        d_t = n_rot @ d_t
        d_t /= np.linalg.norm(d_t)
        # Position noise
        p_t += np.random.normal(0, noise_level, 3)
    
    target_data.append((d_t, p_t))
    Y_t = get_orthonormal_basis(d_t, p_t)
    target_projections.append(Y_t @ Y_t.T)

res = minimize(grassmann_cost, np.zeros(6), args=(source_bases, target_projections), method='L-BFGS-B')

# 1. Define Search Bounds
# Rotation (Rotvec: x, y, z components) - pi to pi covers the full sphere
# Translation - Adjust based on your expected range (e.g., -10 to 10)
# bounds = [(-np.pi, np.pi)] * 3 + [(-10, 10)] * 3

# # 2. Run Global Optimization
# res = differential_evolution(
#     grassmann_cost, 
#     bounds, 
#     args=(source_bases, target_projections),
#     strategy='best1bin',
#     popsize=15,
#     tol=1e-7,
#     mutation=(0.5, 1),
#     recombination=0.7
# )

# 3. Extract Results
est_params = res.x
# Important: Ensure your grassmann_cost uses R.from_rotvec(params[:3]) 
# or update this extraction to match your cost function's logic.
est_rot = R.from_rotvec(est_params[:3]).as_matrix()
est_t = est_params[3:]

# print(f"Global Optimizer Status: {res.message}")
# print(f"Final Rotation Error: {r_err_deg:.6f} degrees")

# Visualization
est_params = res.x
est_rot = R.from_euler('zyx', est_params[:3]).as_matrix()
est_t = est_params[3:]

fig = plt.figure(figsize=(12, 8))
ax = fig.add_subplot(111, projection='3d')

for i in range(num_lines):
    # Source (Blue Dotted)
    d_s, p_s = source_data[i]
    s_pts = np.array([p_s - d_s*2, p_s + d_s*2])
    ax.plot(s_pts[:,0], s_pts[:,1], s_pts[:,2], 'b--', alpha=0.2, label='Source' if i==0 else "")
    
    # Target (Red Solid - Noisy)
    d_t, p_t = target_data[i]
    t_pts = np.array([p_t - d_t*2, p_t + d_t*2])
    ax.plot(t_pts[:,0], t_pts[:,1], t_pts[:,2], 'r-', linewidth=1.5, alpha=0.6, label='Target (Noisy)' if i==0 else "")
    
    # Registered (Green Solid + Points)
    p_reg = est_rot @ p_s + est_t
    d_reg = est_rot @ d_s
    r_pts = np.array([p_reg - d_reg*2, p_reg + d_reg*2])
    ax.plot(r_pts[:,0], r_pts[:,1], r_pts[:,2], 'g-o', markersize=4, alpha=0.8, label='Registered' if i==0 else "")

ax.set_title(f"Grassmann Registration (Noise={noise_level})\nTrans Error: {np.linalg.norm(true_t - est_t):.4f}")
ax.legend()
plt.show()

# --- Numerical Data Analysis ---
# Translation Error (Euclidean distance)
t_err_dist = np.linalg.norm(true_t - est_t)

# Rotation Error (Angle in degrees)
# R_error = R_est^T * R_true. 
# The trace of R_error relates to the angle theta: trace(R) = 1 + 2*cos(theta)
relative_rot = est_rot.T @ true_rot
cos_theta = (np.trace(relative_rot) - 1) / 2
# Clip to avoid numerical errors outside [-1, 1]
cos_theta = np.clip(cos_theta, -1.0, 1.0)
r_err_deg = np.degrees(np.arccos(cos_theta))

print("\n" + "="*30)
print("   REGISTRATION RESULTS")
print("="*30)
print(f"Noise Level:        {noise_level}")
print(f"Final Solver Cost:  {res.fun:.8f}")
print("-" * 30)
print(f"True Translation:   {true_t}")
print(f"Est. Translation:   {est_t}")
print(f"Translation Error:  {t_err_dist:.6f} units")
print("-" * 30)
print(f"Rotation Error:     {r_err_deg:.6f} degrees")
print("="*30)