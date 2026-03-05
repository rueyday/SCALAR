import numpy as np
from scipy.optimize import minimize

def run_rotation_ransac(p1, p2, max_iterations=500, angle_threshold_deg=2.0):
    best_ic = 0
    best_R = np.eye(3)
    best_mask = None
    N = p1.shape[1]
    
    d1 = p1[3:, :] 
    d2 = p2[3:, :]
    
    cos_threshold = np.cos(np.radians(angle_threshold_deg))**2

    for _ in range(max_iterations):
        idx = np.random.choice(N, 2, replace=False)
        
        M = d2[:, idx] @ d1[:, idx].T
        u, s, vh = np.linalg.svd(M)
        R_cand = u @ vh
        if np.linalg.det(R_cand) < 0:
            vh[2, :] *= -1
            R_cand = u @ vh
        
        d1_rot = R_cand @ d1
        alignment = np.sum(d1_rot * d2, axis=0)**2
        mask = alignment > cos_threshold
        ic = np.sum(mask)

        if ic > best_ic:
            best_ic = ic
            best_mask = mask
            best_R = R_cand

    return best_R, best_mask

def refine_translation_convex(inliers1, inliers2, R_fixed, last_scale=-1.0):
    lambda_s = 10.0
    m1_rot_all = R_fixed @ inliers1[:3, :]
    d1_rot_all = R_fixed @ inliers1[3:, :]
    m2_all = inliers2[:3, :]

    def objective(t):
        t_vec = t[:3]
        s = t[3]
        total_err = 0
        
        for i in range(inliers1.shape[1]):
            d1_rot = d1_rot_all[:, i]
            m1_rot = m1_rot_all[:, i]
            m2 = m2_all[:, i]
            
            residual = np.cross(t_vec.flatten(), d1_rot) - (m2 - s * m1_rot)
            if last_scale > 0:
                scale_loss = lambda_s * (s - last_scale)**2
                total_err += np.sum(residual**2) + scale_loss
            else:
                total_err += np.sum(residual**2)
            
        return total_err

    res = minimize(objective, np.zeros(4), method='L-BFGS-B')
    return res.x[:3], res.x[3]