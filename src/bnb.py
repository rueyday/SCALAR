import queue

class BnBSolver:
    def __init__(self, threshold=0.01):
        self.threshold = threshold

    def solve(self, sources, targets):
        """
        sources/targets: List of Grassmannian basis matrices.
        Searches rotation space [-pi, pi]^3.
        """
        # Priority Queue for Best-First Search
        # (lower_bound, center, width)
        q = queue.PriorityQueue()
        q.put((0, np.zeros(3), 2 * np.pi)) 
        
        best_R = np.eye(3)
        min_cost = float('inf')

        while not q.empty():
            lb, center, width = q.get()
            
            if lb > min_cost: continue # Prune
            if width < self.threshold:
                return R.from_rotvec(center).as_matrix()

            # Split cube into 8 octants
            new_width = width / 2
            offsets = [-new_width/2, new_width/2]
            for dx in offsets:
                for dy in offsets:
                    for dz in offsets:
                        child_center = center + np.array([dx, dy, dz])
                        
                        # Calculate Lower Bound (conservative estimate of best possible cost)
                        # The paper uses the angular radius of the rotation cube
                        l_bound = self.compute_lower_bound(child_center, new_width, sources, targets)
                        
                        if l_bound < min_cost:
                            q.put((l_bound, child_center, new_width))
                            # Update best upper bound (cost at center)
                            curr_R = R.from_rotvec(child_center).as_matrix()
                            curr_cost = sum([grassmannian_cost(curr_R, np.zeros(3), s, t) for s, t in zip(sources, targets)])
                            if curr_cost < min_cost:
                                min_cost = curr_cost
                                best_R = curr_R
        return best_R

    def compute_lower_bound(self, center, width, sources, targets):
        # Simplification: In practice, subtract the max variation 
        # based on the cube's radius from the center cost.
        radius = (np.sqrt(3)/2) * width
        cost_at_center = sum([grassmannian_cost(R.from_rotvec(center).as_matrix(), np.zeros(3), s, t) for s, t in zip(sources, targets)])
        return max(0, cost_at_center - radius)