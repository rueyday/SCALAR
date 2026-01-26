import heapq
import numpy as np
from scipy.spatial.transform import Rotation as R

class BnBNode:
    def __init__(self, bounds, lower_bound):
        self.bounds = bounds
        self.lower_bound = lower_bound
        
    def __lt__(self, other):
        return self.lower_bound < other.lower_bound

def solve_optimal_translation(rot_matrix, source_bases, target_projections):
    """
    For a FIXED rotation, finds the translation t that minimizes 
    the Grassmannian distance using a linear least squares approach.
    """
    A = np.zeros((3, 3))
    B = np.zeros(3)
    
    for Y_s, P_t in zip(source_bases, target_projections):
        d_s = Y_s[:3, 0]
        b0_s = Y_s[:3, 1] / Y_s[3, 1]
        
        d_prime = rot_matrix @ d_s
        proj_matrix = np.eye(3) - np.outer(d_prime, d_prime)
        
        # The target displacement we are trying to match
        # Derived from the target projection matrix
        # (This is a simplified version of the paper's linear solver)
        b_target = (P_t[:3, 3] / P_t[3, 3]) if P_t[3,3] != 0 else np.zeros(3)
        
        # Accumulate Linear System: A @ t = B
        A += proj_matrix
        B += proj_matrix @ (b_target - rot_matrix @ b0_s)
        
    # Solve 3x3 system
    try:
        t_opt = np.linalg.solve(A, B)
    except np.linalg.LinAlgError:
        t_opt = np.zeros(3)
    return t_opt

def bnb_solve(cost_function, source_bases, target_projections, rot_range=np.pi, tolerance=1e-2):
    # Only 3D now: [roll, pitch, yaw]
    initial_bounds = [(-rot_range, rot_range)] * 3
    root = BnBNode(initial_bounds, 0)
    queue = [root]
    
    best_upper_bound = float('inf')
    best_params = None # Will store [q_x, q_y, q_z, q_w, tx, ty, tz]

    while queue:
        current_node = heapq.heappop(queue)
        if current_node.lower_bound >= best_upper_bound:
            continue
            
        dims = [b[1] - b[0] for b in current_node.bounds]
        split_dim = np.argmax(dims)
        low, high = current_node.bounds[split_dim]
        mid = (low + high) / 2
        
        for sub_range in [(low, mid), (mid, high)]:
            new_bounds = list(current_node.bounds)
            new_bounds[split_dim] = sub_range
            
            # 1. Evaluate Center Rotation
            center_rot = np.array([(b[0] + b[1]) / 2 for b in new_bounds])
            rot_obj = R.from_euler('zyx', center_rot)
            rot_mtx = rot_obj.as_matrix()
            
            # 2. INSTANTLY find best translation for this rotation
            t_star = solve_optimal_translation(rot_mtx, source_bases, target_projections)
            
            # 3. Calculate Cost
            q_center = rot_obj.as_quat()
            full_params = np.concatenate([q_center, t_star])
            current_cost = cost_function(full_params, source_bases, target_projections)
            
            if current_cost < best_upper_bound:
                best_upper_bound = current_cost
                best_params = full_params
            
            # 4. Bounding
            box_radius = np.linalg.norm([b[1] - b[0] for b in new_bounds]) / 2
            # L can be smaller now because translation is already 'optimized'
            lower_bound = current_cost - (5.0 * box_radius) 
            
            if lower_bound < best_upper_bound and box_radius > tolerance:
                heapq.heappush(queue, BnBNode(new_bounds, lower_bound))
                    
    return best_params