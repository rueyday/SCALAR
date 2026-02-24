import numpy as np
import heapq
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation as R_tool

from src.util import compute_angle_errors, angle_axis_to_matrix

SQRT3 = 1.73205080757
REFINE_INLIER_THRESH = 0.0028

def compute_b_at_t(b_data: np.ndarray, d_data: np.ndarray, t: np.ndarray) -> np.ndarray:
    t_dot_d = d_data @ t
    t_perp = t[None, :] - t_dot_d[:, None] * d_data
    return b_data - t_perp

def disp_dist_batch(b_Rt: np.ndarray, b_model: np.ndarray) -> np.ndarray:
    ones = np.ones((len(b_Rt), 1))
    v1 = np.hstack([b_Rt, ones]); v2 = np.hstack([b_model, ones])
    v1 /= np.linalg.norm(v1, axis=1, keepdims=True)
    v2 /= np.linalg.norm(v2, axis=1, keepdims=True)
    dots = np.einsum('ij,ij->i', v1, v2)
    return np.where(dots >= 0, np.arccos(np.clip(dots, -1.0, 1.0)), 
                    np.pi - np.arccos(np.clip(-dots, -1.0, 1.0)))

def optimize_R(d_data, d_model, R_init, opt_inlier_count):
    d_rot = (R_init @ d_data.T).T
    angles_init = compute_angle_errors(d_rot, d_model)
    inlier_init = int(np.sum(angles_init < REFINE_INLIER_THRESH))
    if inlier_init > opt_inlier_count: return R_init, inlier_init

    def cost(rvec):
        Rm = R_tool.from_rotvec(rvec).as_matrix()
        absd = np.abs(np.einsum('ij,ij->i', (Rm @ d_data.T).T, d_model))
        return float(np.sum(np.log(1.0 + ((1.0 - absd) / 0.06) ** 2)))

    res = minimize(cost, R_tool.from_matrix(R_init).as_rotvec(), method='L-BFGS-B')
    R_opt = R_tool.from_rotvec(res.x).as_matrix()
    inlier_opt = int(np.sum(compute_angle_errors((R_opt @ d_data.T).T, d_model) < REFINE_INLIER_THRESH))
    return (R_opt, inlier_opt) if inlier_opt > opt_inlier_count else (R_init, opt_inlier_count)

class GrassmannianRefine:
    def __init__(self, config: dict):
        self.thresh = 0.0018
        self.trans_thresh = config.get('transThresh', 0.003)
        self.pair_thresh = config.get('pairThresh', 0.03)
        self.best_R = np.eye(3)
        self.best_t = np.zeros(3)
        self.max_rot_ang = [min(SQRT3 * ((2.0 * np.pi / (2.0 ** i)) / 2.0), np.pi) for i in range(30)]

    def solve_rotation(self, m_dirs, d_dirs):
        self.best_inlier_count = -1
        self.best_R, self.best_inlier_count = optimize_R(d_dirs, m_dirs, np.eye(3), -1)
        
        init_corner, init_w = np.full(3, -np.pi), 2.0 * np.pi
        init_center = init_corner + init_w / 2.0
        
        heap = [(-0, -init_w, 0, list(init_corner), init_w)]
        while heap:
            neg_ub, neg_w, level, corner_list, w = heapq.heappop(heap)
            if -neg_ub <= self.best_inlier_count and level > 0: break

            new_w, new_level = w / 2.0, level + 1
            corner = np.array(corner_list)
            for j in range(8):
                child_corner = corner + new_w * np.array([j & 1, (j >> 1) & 1, (j >> 2) & 1], dtype=float)
                child_center = child_corner + new_w / 2.0
                if np.linalg.norm(child_center) - SQRT3 * new_w / 2.0 > np.pi: continue

                R_child = angle_axis_to_matrix(child_center)
                d_rot = (R_child @ d_dirs.T).T
                psi = compute_angle_errors(d_rot, m_dirs)
                lb, ub = int(np.sum(psi < self.thresh)), int(np.sum(psi < self.thresh + self.max_rot_ang[new_level]))

                if self.best_inlier_count < 2 * lb:
                    R_ref, ref_inliers = optimize_R(d_dirs, m_dirs, R_child, self.best_inlier_count)
                    if ref_inliers > self.best_inlier_count:
                        self.best_inlier_count, self.best_R = ref_inliers, R_ref
                if ub > self.best_inlier_count:
                    heapq.heappush(heap, (-ub, -new_w, new_level, list(child_corner), new_w))
        return self.best_R

    def solve_t_convex(self, b_data, d_data, b_model, R_opt, iterations=5):
        t = self.best_t.copy()
        for _ in range(iterations):
            A_list, Y_list = [], []
            bdt = compute_b_at_t(b_data, d_data, t)
            weights = 1.0 / (1.0 + (np.linalg.norm((R_opt @ bdt.T).T - b_model, axis=1) / 0.05)**2)
            for i in range(len(b_data)):
                Ai = R_opt @ (np.eye(3) - np.outer(d_data[i], d_data[i]))
                Yi = (R_opt @ b_data[i]) - b_model[i]
                A_list.append(weights[i] * Ai)
                Y_list.append(weights[i] * Yi)
            
            # Tikhonov regularization
            A, Y = np.vstack(A_list), np.concatenate(Y_list)
            AtA = A.T @ A + 1e-4 * np.eye(3)
            AtY = A.T @ Y + 1e-4 * self.best_t
            t = np.linalg.solve(AtA, AtY)
        return t

    def solve_translation_ransac(self, pairs, b_data, d_data, b_model, iterations=100):
        if len(pairs) < 3: return self.best_t
        m_idx = np.array([p[0] for p in pairs])
        d_idx = np.array([p[1] for p in pairs])
        
        max_inliers, best_t_found, best_mask = -1, self.best_t.copy(), None
        
        for i in range(iterations):
            sample_idx = np.random.choice(len(pairs), 3, replace=False)
            t_hypo = self.solve_t_convex(b_data[d_idx[sample_idx]], d_data[d_idx[sample_idx]], 
                                         b_model[m_idx[sample_idx]], self.best_R, iterations=1)
            
            bdt = compute_b_at_t(b_data[d_idx], d_data[d_idx], t_hypo)
            mask = disp_dist_batch((self.best_R @ bdt.T).T, b_model[m_idx]) < self.trans_thresh
            inlier_count = np.sum(mask)

            if inlier_count > max_inliers:
                max_inliers, best_t_found, best_mask = inlier_count, t_hypo, mask

        if max_inliers >= 3:
            self.best_t = self.solve_t_convex(b_data[d_idx[best_mask]], d_data[d_idx[best_mask]], 
                                              b_model[m_idx[best_mask]], self.best_R, iterations=5)
        return self.best_t

    def get_potential_pairs(self, m_dirs, d_dirs, R_final):
        d_rotated = (R_final @ d_dirs.T).T
        abs_dots = np.abs(m_dirs @ d_rotated.T)
        mi, di = np.where(np.arccos(np.clip(abs_dots, 0.0, 1.0)) < self.pair_thresh)
        return list(zip(mi.tolist(), di.tolist()))