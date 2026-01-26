import numpy as np
from scipy.spatial.transform import Rotation as R

def get_orthonormal_basis(direction, point):
    """
    Orthonormal Matrix Representation of Affine Grassmannian.
    """
    d = direction / np.linalg.norm(direction)
    b0 = point - np.dot(point, d) * d
    
    norm_factor = np.sqrt(1 + np.linalg.norm(b0)**2)
    col1 = np.append(d, 0)
    col2 = np.append(b0 / norm_factor, 1 / norm_factor)
    
    return np.column_stack([col1, col2])

def grassmann_cost(params, source_bases, target_projections):
    # params: [Quaternion, tx, ty, tz]
    q_raw = params[:4]
    q_norm = np.linalg.norm(q_raw)
    q = q_raw / q_norm if q_norm > 1e-8 else np.array([0, 0, 0, 1])
    
    rot = R.from_quat(params[:4]).as_matrix()
    t = params[4:].flatten() 
    
    total_error = 0
    for Y_s, P_t in zip(source_bases, target_projections):
        
        d_s = Y_s[:3, 0]
        b0_s = Y_s[:3, 1] / Y_s[3, 1]
        
        # Transform the line direction
        d_prime = rot @ d_s
        
        # Transform the displacement
        # Note: (I - dd^T)t projects t onto the space orthogonal to the line
        proj_matrix = np.eye(3) - np.outer(d_prime, d_prime)
        b_prime = (rot @ b0_s) + (proj_matrix @ t)
        
        # Re-embed into 4D Grassmannian Basis
        norm_p = np.sqrt(1 + np.linalg.norm(b_prime)**2)
        
        col1 = np.append(d_prime, 0)
        col2 = np.append(b_prime / norm_p, 1 / norm_p)
        
        y_prime = np.column_stack([col1, col2])
        
        # Calculate projection error
        # Error = || (I - P_target) @ Y_transformed_source ||
        residual = y_prime - (P_t @ y_prime)
        
        total_error += np.sum(residual**2)
        
    return total_error