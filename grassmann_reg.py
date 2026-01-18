import numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.optimize import minimize

def get_orthonormal_basis(direction, point):
    """
    Implements Definition 3: Orthonormal Matrix Representation of Affine Grassmannian.
    Converts a 3D line (direction d, point p) into a 4x2 matrix Y.
    """
    d = direction / np.linalg.norm(direction)
    # b0 is the unique displacement vector orthogonal to the direction
    b0 = point - np.dot(point, d) * d
    
    # Construction of Yz (Equation 2)
    norm_factor = np.sqrt(1 + np.linalg.norm(b0)**2)
    col1 = np.append(d, 0)
    col2 = np.append(b0 / norm_factor, 1 / norm_factor)
    
    return np.column_stack([col1, col2])

def grassmann_cost(params, source_bases, target_projections):
    # params: [roll, pitch, yaw, tx, ty, tz]
    rot = R.from_euler('zyx', params[:3]).as_matrix()
    # Ensure t is a simple 1D array of length 3
    t = params[3:].flatten() 
    
    total_error = 0
    for Y_s, P_t in zip(source_bases, target_projections):
        # 1. Extract source components
        d_s = Y_s[:3, 0]
        # Recover b0 from the normalized embedding
        # b0_normalized = Y_s[:3, 1], scale = Y_s[3, 1]
        b0_s = Y_s[:3, 1] / Y_s[3, 1]
        
        # 2. Transform the line direction
        d_prime = rot @ d_s
        
        # 3. Transform the displacement (Equation 3 from the paper)
        # Note: (I - dd^T)t projects t onto the space orthogonal to the line
        proj_matrix = np.eye(3) - np.outer(d_prime, d_prime)
        b_prime = (rot @ b0_s) + (proj_matrix @ t)
        
        # 4. Re-embed into 4D Grassmannian Basis (Definition 3)
        norm_p = np.sqrt(1 + np.linalg.norm(b_prime)**2)
        
        col1 = np.append(d_prime, 0)         # Size (4,)
        col2 = np.append(b_prime / norm_p, 1 / norm_p) # Size (4,)
        
        # This was where your error happened! 
        # We ensure col1 and col2 are both exactly (4,)
        y_prime = np.column_stack([col1, col2])
        
        # 5. Calculate projection error
        # Error = || (I - P_target) @ Y_transformed_source ||
        residual = y_prime - (P_t @ y_prime)
        total_error += np.sum(residual**2)
        
    return total_error