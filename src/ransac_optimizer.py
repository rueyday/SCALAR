import numpy as np
import random

def skew(x):
    """Returns the skew-symmetric matrix of a 3D vector."""
    return np.array([[0, -x[2], x[1]],
                     [x[2], 0, -x[0]],
                     [-x[1], x[0], 0]], dtype=np.float32)

def best_fit_transform(plucker1, plucker2):
    """Calculates the least-squares best-fit [R|t] mapping plucker1 to plucker2."""
    assert plucker1.shape == plucker2.shape
    nb_lines = plucker1.shape[1]

    # 1. Solve for Rotation using Direction Vectors (Plucker rows 3:6)
    M = np.zeros((3, 3), dtype=np.float32)
    for i in range(nb_lines):
        M += np.outer(plucker2[3:, i], plucker1[3:, i])

    u, s, vh = np.linalg.svd(M)
    rotation_est = u @ vh
    if np.linalg.det(rotation_est) < 0:
        vh[2, :] *= -1
        rotation_est = u @ vh

    # 2. Solve for Translation using Moments (Plucker rows 0:3)
    A = np.zeros((3 * nb_lines, 3), dtype=np.float32)
    b = np.zeros((3 * nb_lines, 1), dtype=np.float32)

    for i in range(nb_lines):
        d1_rot = rotation_est @ plucker1[3:, i]
        A[3*i:3*(i+1), :] = skew(d1_rot).T
        b[3*i:3*(i+1), 0] = plucker2[:3, i] - (rotation_est @ plucker1[:3, i])

    trans_est, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    return rotation_est, trans_est

def run_ransac(p1, p2, max_iterations=500, threshold=0.05):
    """RANSAC wrapper to find the best R, t and inlier mask."""
    best_ic = 0
    best_model = (np.eye(3), np.zeros((3, 1)))
    best_mask = None
    N = p1.shape[1]
    
    if N < 2: return None, None, 0, None

    for _ in range(max_iterations):
        # Sample 2 lines (minimal set for 6-DOF)
        idx = np.random.choice(N, 2, replace=False)
        try:
            R_est, t_est = best_fit_transform(p1[:, idx], p2[:, idx])
            
            # Score against all lines
            # Line transformation: L' = H_line * L
            # Where H_line = [[R, skew(t)R], [0, R]]
            m_move = np.zeros((6, 6))
            m_move[:3, :3] = R_est
            m_move[:3, 3:] = skew(t_est.flatten()) @ R_est
            m_move[3:, 3:] = R_est
            
            p1_trans = m_move @ p1
            dist = np.linalg.norm(p2 - p1_trans, axis=0)
            mask = dist < threshold
            ic = np.sum(mask)

            if ic > best_ic:
                best_ic = ic
                best_mask = mask
                best_model = (R_est, t_est)
        except np.linalg.LinAlgError:
            continue
    
    if best_ic >= 2:
        final_R, final_t = best_fit_transform(p1[:, best_mask], p2[:, best_mask])
        return final_R, final_t, best_ic, best_mask
    
    return best_model[0], best_model[1], best_ic, best_mask