import numpy as np
from scipy.spatial.transform import Rotation as R

class AffineGrassmannian:
    @staticmethod
    def rotation_cost(r_vec, source_features, target_features):
        R_mat = R.from_rotvec(r_vec).as_matrix()
        total_cost = 0
        for src, tgt in zip(source_features, target_features):
            d_s = src['basis'].flatten()
            d_t = tgt['basis'].flatten()
            
            # Use simple Euclidean distance between the rotated source and target
            # This forces the vectors to point in the same direction.
            d_s_rot = R_mat @ d_s
            total_cost += np.linalg.norm(d_s_rot - d_t)**2
        return total_cost

    @staticmethod
    def translation_cost(t_vec, R_fixed, source_features, target_features):
        """
        Calculates the affine distance given a fixed rotation.
        This is a convex quadratic function of t_vec.
        """
        total_cost = 0
        t_vec = t_vec.reshape(3, 1)
        
        for src, tgt in zip(source_features, target_features):
            d_s = src['basis'].reshape(3, 1)
            b0_s = src['b0'].reshape(3, 1)
            b0_t = tgt['b0'].reshape(3, 1)
            
            # Eq (3) from Shin et al. 2025
            # b0_prime = R*b0_s + R*(I - d_s*d_s^T)*R^T * t
            proj_orth_s = np.eye(3) - d_s @ d_s.T
            M = R_fixed @ proj_orth_s @ R_fixed.T
            b0_prime = R_fixed @ b0_s + M @ t_vec
            
            # Distance in the embedding space
            total_cost += np.linalg.norm(b0_prime - b0_t)**2
            
        return total_cost