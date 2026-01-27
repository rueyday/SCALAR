import numpy as np
import heapq
from scipy.spatial.transform import Rotation as R
from scipy.optimize import minimize
from grassmannian_affine import geodesic_cost

class BnBNode:
    def __init__(self, bound, center, width):
        self.bound = bound
        self.center = center
        self.width = width

    def __lt__(self, other):
        return self.bound < other.bound

class BnBSolver:
    def __init__(self, source_feats, target_feats):
        self.src = source_feats
        self.tgt = target_feats
        self.best_R = np.eye(3)
        self.best_t = np.zeros(3)
        self.min_cost = float('inf')

    def solve_translation_given_R(self, R_mat):
        """Finds optimal t for a fixed R using the optimizable cost from Eq (6)."""
        res = minimize(
            lambda t: geodesic_cost(R_mat, t, self.src, self.tgt),
            x0=np.zeros(3),
            method='L-BFGS-B'
        )
        return res.x, res.fun

    def branch_and_bound(self):
        """Global SO(3) search as described in Section 4.3 of the paper."""
        queue = []
        # Initial search: Axis-angle pi-ball
        initial_center = np.zeros(3)
        initial_width = np.pi
        
        # Calculate starting point
        t_init, cost_init = self.solve_translation_given_R(np.eye(3))
        self.min_cost = cost_init
        
        heapq.heappush(queue, BnBNode(0, initial_center, initial_width))
        
        iters = 0
        while queue and iters < 100000:
            node = heapq.heappop(queue)
            
            # Prune if the lower bound is already worse than our best find
            if node.bound > self.min_cost:
                continue

            R_curr = R.from_rotvec(node.center).as_matrix()
            t_curr, cost = self.solve_translation_given_R(R_curr)
            
            if cost < self.min_cost:
                self.min_cost = cost
                self.best_R = R_curr
                self.best_t = t_curr
            
            # Branching logic
            if node.width > 0.01: # Convergence threshold
                new_w = node.width / 2
                for i in [-1, 1]:
                    for j in [-1, 1]:
                        for k in [-1, 1]:
                            child_center = node.center + np.array([i, j, k]) * new_w
                            
                            # Lipschitz bound: Eq (13) suggests L is related to feature count
                            L = len(self.src) * 4.0
                            lower_bound = cost - (L * new_w)
                            
                            if lower_bound < self.min_cost:
                                heapq.heappush(queue, BnBNode(lower_bound, child_center, new_w))
            iters += 1
            
        return self.best_R, self.best_t