import numpy as np
from scipy.spatial.transform import Rotation as R

def get_grassmann_features(p1, p2):
    """
    Returns the two components of the line used in the decoupled paper costs.
    A: Direction vector (linear subspace basis)
    b0: Orthogonal displacement (moment vector)
    """
    direction = p2 - p1
    A = direction / np.linalg.norm(direction)
    # b0 is the point on the line closest to origin
    b0 = p1 - np.dot(p1, A) * A
    return A, b0

def rotation_cost_bnb(R_mat, A_sources, A_targets):
    """
    Paper Eq for Rotation-only BnB:
    Minimizes the distance between the linear subspaces (directions).
    This is independent of translation.
    """
    cost = 0
    for A0, A1 in zip(A_sources, A_targets):
        # Geodesic distance between directions in Grassmannian G(1,3)
        # d = 1 - (A1^T * R * A0)^2
        inner_prod = np.dot(A1, R_mat @ A0)
        cost += (1.0 - inner_prod**2)
    return cost

def translation_cost_ls(t_vec, R_known, b0_sources, b0_targets, A_targets):
    """
    Paper Eq for Translation:
    Once R is fixed, t is found by aligning the displaced moment vectors.
    """
    cost = 0
    for b0_s, b0_t, A_t in zip(b0_sources, b0_targets, A_targets):
        # b0_transformed = R @ b0_s + (I - A_t @ A_t^T) @ t
        # The paper notes that translation only matters in the plane 
        # orthogonal to the target line direction.
        
        # Projection matrix onto the orthogonal complement of target line
        P_orth = np.eye(3) - np.outer(A_t, A_t)
        
        err = (R_known @ b0_s + P_orth @ t_vec) - b0_t
        cost += np.linalg.norm(err)**2
    return cost