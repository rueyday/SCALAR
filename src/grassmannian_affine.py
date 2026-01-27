import numpy as np

def get_orthonormal_representation(basis, b0):
    n = basis.shape[0]
    k = basis.shape[1]
    
    denom = np.sqrt(1 + np.linalg.norm(b0)**2)
    Y = np.zeros((n + 1, k + 1))

    Y[:n, :k] = basis
    Y[:n, k] = b0.flatten() / denom
    Y[n, k] = 1.0 / denom
    return Y

def geodesic_cost(R_mat, t_vec, source_features, target_features):
    total_cost = 0.0
    n = 3
    t_vec = np.array(t_vec).reshape(3, 1)
    
    for src, tgt in zip(source_features, target_features):
        A_s, b0_s = src['basis'], src['b0']
        A_t, b0_t = tgt['basis'], tgt['b0']
        
        b0_s = b0_s.reshape(3, 1)
        
        # Rotation Alignment (Linear Part)
        A_s_rot = R_mat @ A_s
        P_linear_t = A_t @ A_t.T 
        dist_rot = A_s_rot.shape[1] - np.trace(A_s_rot.T @ P_linear_t @ A_s_rot)
        
        # Translation Alignment (Affine Part): b0' = R*b0 + R*(I - B*B^T)*R^T * t
        proj_orth_s = np.eye(n) - A_s @ A_s.T
        
        # Calculate the two components of b0_prime separately to ensure shapes
        term1 = R_mat @ b0_s # (3, 1)
        term2 = (R_mat @ proj_orth_s @ R_mat.T) @ t_vec # (3, 1)
        b0_prime = term1 + term2
        
        # Construct Y matrix for transformed source
        Y_s_prime = get_orthonormal_representation(A_s_rot, b0_prime)
        
        # Projection matrix of target affine subspace (Eq 5)
        Y_t = get_orthonormal_representation(A_t, b0_t)
        P_affine_t = Y_t @ Y_t.T
        
        # Geodesic distance on Grassmannian
        dist_aff = Y_s_prime.shape[1] - np.trace(Y_s_prime.T @ P_affine_t @ Y_s_prime)
        
        total_cost += (dist_rot + dist_aff)
        
    return total_cost
