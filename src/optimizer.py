import numpy as np
import heapq
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation as R_tool

# ── C++ constants ──────────────────────────────────────────────────────────────
PI    = np.pi
SQRT3 = 1.732050808

# Hard-coded thresholds from line_fitting.cpp (NOT the config values)
REFINE_INLIER_THRESH = 0.008   # used inside optimize_R / optimize_t_MC
PAIR_THRESH          = 0.03    # used in RotationSearch to build correspondence


# ══════════════════════════════════════════════════════════════════════════════
#  Geometry helpers
# ══════════════════════════════════════════════════════════════════════════════

def angle_axis_to_matrix(rvec: np.ndarray) -> np.ndarray:
    """Rodrigues angle-axis → 3×3 rotation matrix."""
    angle = np.linalg.norm(rvec)
    if angle < 1e-10:
        return np.eye(3)
    ax = rvec / angle
    c, s, C = np.cos(angle), np.sin(angle), 1 - np.cos(angle)
    x, y, z = ax
    return np.array([
        [c + x*x*C,     x*y*C - z*s,  x*z*C + y*s],
        [y*x*C + z*s,   c + y*y*C,    y*z*C - x*s],
        [z*x*C - y*s,   z*y*C + x*s,  c + z*z*C  ]
    ])


def compute_angle_errors(d_rotated: np.ndarray, d_model: np.ndarray) -> np.ndarray:
    """
    Grassmannian geodesic (undirected lines).
    Matches C++: dot > 0 ? acos(dot) : PI - acos(-dot)
    """
    dots = np.einsum('ij,ij->i', d_rotated, d_model)
    return np.where(dots >= 0,
                    np.arccos(np.clip( dots, -1.0, 1.0)),
                    PI - np.arccos(np.clip(-dots, -1.0, 1.0)))


def compute_b_at_t(b_data: np.ndarray, d_data: np.ndarray,
                   t: np.ndarray) -> np.ndarray:
    """
    Closest-point-to-origin of the translated data line.
    C++: b_data - d x (t x d)  =  b_data - (t - (t·d)d)
    Works for both single line (1-D) and batched (N, 3).
    """
    if b_data.ndim == 1:
        t_perp = t - np.dot(t, d_data) * d_data
        return b_data - t_perp
    else:
        t_dot_d = d_data @ t                          # (N,)
        t_perp  = t[None, :] - t_dot_d[:, None] * d_data  # (N,3)
        return b_data - t_perp


def disp_dist_batch(b_Rt: np.ndarray, b_model: np.ndarray) -> np.ndarray:
    """
    Displacement distance used in C++ TranslationMCSearch.
    b_Rt, b_model : (N, 3)  – the displacement vectors (NOT homogeneous yet).
    C++: homogeneous [b; 1] normalized, then Grassmannian acos.
    """
    ones = np.ones((len(b_Rt), 1))
    v1 = np.hstack([b_Rt,    ones])
    v2 = np.hstack([b_model, ones])
    v1 /= np.linalg.norm(v1, axis=1, keepdims=True)
    v2 /= np.linalg.norm(v2, axis=1, keepdims=True)
    dots = np.einsum('ij,ij->i', v1, v2)
    return np.where(dots >= 0,
                    np.arccos(np.clip( dots, -1.0, 1.0)),
                    PI - np.arccos(np.clip(-dots, -1.0, 1.0)))


# ══════════════════════════════════════════════════════════════════════════════
#  Python equivalents of C++ Ceres optimisers
# ══════════════════════════════════════════════════════════════════════════════

def optimize_R(d_data: np.ndarray, d_model: np.ndarray,
               R_init: np.ndarray, opt_inlier_count: int):
    """
    Python equivalent of C++ optimizer::optimize_R (line_fitting.cpp).

    Residual  : 1 - |dot(R·d_data[i], d_model[i])|
    Loss      : Cauchy(scale=2)  ⟹  log(1 + (r/2)²)
    Inlier cnt: acos threshold = 0.008 (hard-coded in C++, ≠ config thresh)
    Early-exit: if R_init already beats opt_inlier_count, skip solve.
    """
    # ── Step 1: count inliers at R_init ───────────────────────────────────────
    d_rot = (R_init @ d_data.T).T
    angles_init = compute_angle_errors(d_rot, d_model)
    inlier_init = int(np.sum(angles_init < REFINE_INLIER_THRESH))

    if inlier_init > opt_inlier_count:          # C++ early-exit
        return R_init, inlier_init

    # ── Step 2: minimise Cauchy-robust cost over ALL lines ────────────────────
    def cost(rvec):
        Rm   = R_tool.from_rotvec(rvec).as_matrix()
        d_r  = (Rm @ d_data.T).T
        absd = np.abs(np.einsum('ij,ij->i', d_r, d_model))
        res  = 1.0 - absd
        return float(np.sum(np.log(1.0 + (res / 2.0) ** 2)))

    rvec0  = R_tool.from_matrix(R_init).as_rotvec()
    result = minimize(cost, rvec0, method='L-BFGS-B',
                      options={'maxiter': 500, 'ftol': 1e-14, 'gtol': 1e-9})
    R_opt  = R_tool.from_rotvec(result.x).as_matrix()

    # ── Step 3: count inliers at optimised R ──────────────────────────────────
    d_rot2       = (R_opt @ d_data.T).T
    angles_opt   = compute_angle_errors(d_rot2, d_model)
    inlier_opt   = int(np.sum(angles_opt < REFINE_INLIER_THRESH))

    if inlier_opt > opt_inlier_count:
        return R_opt, inlier_opt
    return R_init, opt_inlier_count


def optimize_t(b_data: np.ndarray, d_data: np.ndarray,
               b_model: np.ndarray, t_init: np.ndarray,
               R_opt: np.ndarray,
               max_iter: int = 10000,
               error_diff: float = 1e-6) -> tuple:
    """
    Python equivalent of C++ optimizer::optimize_t (used in TranslationSearch).

    Residual (3-D): R*(b_data(t) - b_model)  where b_data(t) = b - (t - (t·d)d)
    Loss: Cauchy(scale=2) on the 3-D residual vector.
    Convergence: iterates until sqrt(ΣΔ²) changes by < error_diff * N.
    Returns (t_opt, final_error).
    """
    N    = len(b_data)
    t    = t_init.copy()
    prev_error = -1.0

    for _ in range(max_iter):
        def cost(tv):
            bdt = compute_b_at_t(b_data, d_data, tv)      # (N,3)
            bRt = (R_opt @ bdt.T).T                        # (N,3)
            res = bRt - b_model                            # (N,3)
            rn  = np.linalg.norm(res, axis=1)              # (N,)
            return float(np.sum(np.log(1.0 + (rn / 2.0) ** 2)))

        result = minimize(cost, t, method='L-BFGS-B',
                          options={'maxiter': 200, 'ftol': 1e-14, 'gtol': 1e-9})
        t = result.x

        # C++ convergence check: sqrt(Σ psi²) where psi = disp_dist(R*b(t), b_model)
        bdt         = compute_b_at_t(b_data, d_data, t)
        b_Rt        = (R_opt @ bdt.T).T
        psi         = disp_dist_batch(b_Rt, b_model)
        updated_err = float(np.sqrt(np.sum(psi ** 2)))

        if updated_err > 0 and updated_err - prev_error < error_diff * N:
            break
        prev_error = updated_err

    return t, prev_error


def optimize_t_MC(b_data: np.ndarray, d_data: np.ndarray,
                  b_model: np.ndarray, t_init: np.ndarray,
                  R_opt: np.ndarray, opt_inlier_count: int) -> tuple:
    """
    Python equivalent of C++ optimizer::optimize_t_MC (used in TranslationMCSearch).

    Same Cauchy cost as optimize_t but with:
      - early-exit if inlier_new > opt_inlier_count (same pattern as optimize_R)
      - inlier threshold = 0.008 (hard-coded)
    Returns (t_opt, inlier_count).
    """
    N = len(b_data)

    # ── Count inliers at t_init ───────────────────────────────────────────────
    bdt_init  = compute_b_at_t(b_data, d_data, t_init)
    b_Rt_init = (R_opt @ bdt_init.T).T
    psi_init  = disp_dist_batch(b_Rt_init, b_model)
    inlier_init = int(np.sum(psi_init < REFINE_INLIER_THRESH))

    if inlier_init > opt_inlier_count:          # C++ early-exit
        return t_init, inlier_init

    # ── Minimise Cauchy-robust cost ────────────────────────────────────────────
    def cost(tv):
        bdt = compute_b_at_t(b_data, d_data, tv)
        bRt = (R_opt @ bdt.T).T
        res = bRt - b_model
        rn  = np.linalg.norm(res, axis=1)
        return float(np.sum(np.log(1.0 + (rn / 2.0) ** 2)))

    result = minimize(cost, t_init, method='L-BFGS-B',
                      options={'maxiter': 500, 'ftol': 1e-14, 'gtol': 1e-9})
    t_opt = result.x

    # ── Count inliers at t_opt ────────────────────────────────────────────────
    bdt_opt  = compute_b_at_t(b_data, d_data, t_opt)
    b_Rt_opt = (R_opt @ bdt_opt.T).T
    psi_opt  = disp_dist_batch(b_Rt_opt, b_model)
    inlier_opt = int(np.sum(psi_opt < REFINE_INLIER_THRESH))

    if inlier_opt > opt_inlier_count:
        return t_opt, inlier_opt
    return t_init, opt_inlier_count


# ══════════════════════════════════════════════════════════════════════════════
#  Main BnB class
# ══════════════════════════════════════════════════════════════════════════════

class GrassmannianBnB:
    def __init__(self, config: dict):
        # From config
        self.thresh       = config.get('RotationMSEThresh',    0.007)
        self.trans_thresh = config.get('TranslationMSEThresh', 0.007)

        # Translation search bounds (from config, matches C++ initNodeTrans_MC)
        self.trans_min = np.array([
            config.get('transMinX', -0.5),
            config.get('transMinY', -0.5),
            config.get('transMinZ', -0.5),
        ])
        self.trans_width = config.get('transWidth', 1.0)

        # Best estimates
        self.best_R = np.eye(3)
        self.best_t = np.zeros(3)
        self.best_inlier_count = 0

        # maxRotAng[l] = min(√3·σ, π)  where σ = (2π/2^l)/2
        # mirrors C++ Initialize():  sigma = initNodeRot.w / pow(2,i) / 2
        self.max_rot_ang = []
        for i in range(30):
            sigma = (2.0 * PI / (2.0 ** i)) / 2.0
            ang   = SQRT3 * sigma
            self.max_rot_ang.append(min(ang, PI))

    # ──────────────────────────────────────────────────────────────────────────
    #  Rotation BnB  (mirrors C++ RotationSearch)
    # ──────────────────────────────────────────────────────────────────────────

    def _rot_lb_ub(self, m_dirs, d_dirs, R_center, level):
        d_rot        = (R_center @ d_dirs.T).T
        psi          = compute_angle_errors(d_rot, m_dirs)
        cur_max      = min(self.max_rot_ang[level], PI / 2.0)
        lb = int(np.sum(psi <  self.thresh))
        ub = int(np.sum(psi <  self.thresh + cur_max))
        return lb, ub

    def solve_rotation(self, m_dirs: np.ndarray,
                       d_dirs: np.ndarray) -> np.ndarray:
        """
        Branch-and-bound over full SO(3) (angle-axis [-π,π]³, width 2π).
        Mirrors C++ RotationSearch() in l2l.cpp exactly.
        """
        # Seed with identity (C++ calls optimize_R on identity first)
        self.best_R, self.best_inlier_count = optimize_R(
            d_dirs, m_dirs, np.eye(3), -1)
        print(f"Initial (identity) inliers after optimize_R: {self.best_inlier_count}")

        init_corner = np.full(3, -PI)
        init_w      = 2.0 * PI
        init_center = init_corner + init_w / 2.0
        R_ic        = angle_axis_to_matrix(init_center)
        _, ub0      = self._rot_lb_ub(m_dirs, d_dirs, R_ic, 0)

        # heap: (-ub, -w, level, corner_list, w)
        heap = [(-ub0, -init_w, 0, list(init_corner), init_w)]
        heapq.heapify(heap)
        last_ub = ub0

        while heap:
            neg_ub, neg_w, level, corner_list, w = heapq.heappop(heap)
            ub_parent = -neg_ub
            last_ub   = ub_parent

            # C++: if ub <= optInlier: break
            if ub_parent <= self.best_inlier_count:
                break

            new_w, new_level = w / 2.0, level + 1
            corner = np.array(corner_list)

            for j in range(8):
                child_corner  = corner + new_w * np.array(
                    [j & 1, (j >> 1) & 1, (j >> 2) & 1], dtype=float)
                child_center  = child_corner + new_w / 2.0

                # Skip cubes entirely outside SO(3) ball of radius π
                if np.linalg.norm(child_center) - SQRT3 * new_w / 2.0 > PI:
                    continue

                R_child     = angle_axis_to_matrix(child_center)
                lb, ub      = self._rot_lb_ub(m_dirs, d_dirs, R_child, new_level)

                # Refinement trigger: optInlier < 2*lb
                if self.best_inlier_count < 2 * lb:
                    R_ref, ref_inliers = optimize_R(
                        d_dirs, m_dirs, R_child, self.best_inlier_count)
                    if ref_inliers > self.best_inlier_count:
                        self.best_inlier_count = ref_inliers
                        self.best_R            = R_ref
                        q = R_tool.from_matrix(R_ref).as_quat()
                        print(f"NEW BEST -> Inliers: {self.best_inlier_count}, "
                              f"UB: {ub}, Quat(xyzw): {q}")
                        # Prune heap
                        new_heap = []
                        while heap:
                            e = heapq.heappop(heap)
                            if -e[0] > self.best_inlier_count:
                                new_heap.append(e)
                            else:
                                break
                        heapq.heapify(new_heap)
                        heap = new_heap

                if ub < self.best_inlier_count:
                    continue

                heapq.heappush(heap,
                    (-ub, -new_w, new_level, list(child_corner), new_w))

        print("Rotation Queue Empty.")
        print(f"Inlier num: {self.best_inlier_count}, UB: {last_ub}")
        return self.best_R

    # ──────────────────────────────────────────────────────────────────────────
    #  Correspondence pairs  (mirrors C++ RotationSearch correspondence building)
    # ──────────────────────────────────────────────────────────────────────────

    def get_potential_pairs(self, m_dirs: np.ndarray,
                            d_dirs: np.ndarray,
                            R_final: np.ndarray) -> list:
        """
        C++ uses 1:1 pairing: pair (i,i) when angle(R*d_data[i], d_model[i]) < 0.03.
        Falls back to full pairwise if sizes differ.
        """
        d_rotated = (R_final @ d_dirs.T).T
        if len(m_dirs) == len(d_dirs):
            psi   = compute_angle_errors(d_rotated, m_dirs)
            pairs = [(i, i) for i in range(len(psi)) if psi[i] < PAIR_THRESH]
        else:
            abs_dots  = np.abs(m_dirs @ d_rotated.T)
            all_ang   = np.arccos(np.clip(abs_dots, 0.0, 1.0))
            mi, di    = np.where(all_ang < PAIR_THRESH)
            pairs     = list(zip(mi.tolist(), di.tolist()))
        return pairs

    # ──────────────────────────────────────────────────────────────────────────
    #  Consistency graph  (mirrors C++ FindMaxClique graph building)
    # ──────────────────────────────────────────────────────────────────────────

    def build_consistency_graph(self, m_data: np.ndarray,
                                d_data: np.ndarray,
                                pairs: list) -> np.ndarray:
        """
        C++ uses: |dist(sp_data_i, sp_data_j) - dist(sp_model_i, sp_model_j)| < 0.3
        where dist is the line-to-line distance computed from START POINTS (sp_).
        Threshold is hard-coded 0.3, NOT trans_thresh from config.

        m_data / d_data must be [N, 9]: [sp(3) | ep(3) | d(3)]
        (use load_lines_full below).
        """
        n   = len(pairs)
        adj = np.zeros((n, n), dtype=np.int32)
        print(f"Building Graph: {n} nodes...")

        sp_m = m_data[:, :3]   # start points
        sp_d = d_data[:, :3]
        d_m  = m_data[:, 6:9]  # unit directions
        d_d  = d_data[:, 6:9]

        GRAPH_THRESH = 0.3     # hard-coded in C++ FindMaxClique

        for i in range(n):
            mi, di = pairs[i]
            for j in range(i + 1, n):
                mj, dj = pairs[j]

                cross_m = np.cross(d_m[mi], d_m[mj])
                cross_d = np.cross(d_d[di], d_d[dj])
                cn_m    = np.linalg.norm(cross_m)
                cn_d    = np.linalg.norm(cross_d)

                if cn_m < 1e-8 or cn_d < 1e-8:
                    continue   # parallel lines — skip

                dist_m = abs(np.dot(sp_m[mj] - sp_m[mi], cross_m)) / cn_m
                dist_d = abs(np.dot(sp_d[dj] - sp_d[di], cross_d)) / cn_d

                if abs(dist_m - dist_d) < GRAPH_THRESH:
                    adj[i, j] = adj[j, i] = 1

        edges = int(np.sum(adj) // 2)
        print(f"Graph Built. Edges: {edges}")
        return adj

    # ──────────────────────────────────────────────────────────────────────────
    #  Translation BnB  (mirrors C++ TranslationMCSearch)
    # ──────────────────────────────────────────────────────────────────────────

    def solve_translation(self, b_data: np.ndarray, d_data: np.ndarray,
                          b_model: np.ndarray) -> np.ndarray:
        """
        Branch-and-bound over translation cube [transMin, transMin+transWidth]³.
        Mirrors C++ TranslationMCSearch() in l2l.cpp.

        Uses self.best_R (set by solve_rotation).
        b_data, d_data, b_model: arrays of shape (N, 3) for the CORRESPONDENCE lines
                                  (i.e. already filtered by pairs / max-clique).
        Returns t_opt (3,).
        Note: final world-frame translation = R * t_opt  (C++ sign convention)
        """
        R    = self.best_R
        N    = len(b_data)

        # ── Seed with zero translation ─────────────────────────────────────────
        t_seed = np.zeros(3)
        t_seed, self.best_inlier_count = optimize_t_MC(
            b_data, d_data, b_model, t_seed, R, -1)
        self.best_t = t_seed

        # Re-count at best_t with config threshold (for BnB lb/ub)
        bdt       = compute_b_at_t(b_data, d_data, self.best_t)
        b_Rt      = (R @ bdt.T).T
        psi_best  = disp_dist_batch(b_Rt, b_model)
        self.best_inlier_count = int(np.sum(psi_best < self.trans_thresh))

        # ── Initial translation node ───────────────────────────────────────────
        init_corner = self.trans_min.copy()
        init_w      = self.trans_width
        init_center = init_corner + init_w / 2.0

        # Compute ub for root node
        _, ub0 = self._trans_lb_ub(b_data, d_data, b_model, R,
                                   init_corner, init_w)

        # heap: (-ub, -w, corner_list, w)
        heap = [(-ub0, -init_w, list(init_corner), init_w)]
        heapq.heapify(heap)
        last_ub = ub0
        count   = 0

        while heap:
            neg_ub, neg_w, corner_list, w = heapq.heappop(heap)
            ub_parent = -neg_ub
            last_ub   = ub_parent

            # C++: if count > 0 and ub <= optInlier: break
            if count > 0 and ub_parent <= self.best_inlier_count:
                break

            new_w    = w / 2.0
            corner   = np.array(corner_list)

            for j in range(8):
                child_corner = corner + new_w * np.array(
                    [j & 1, (j >> 1) & 1, (j >> 2) & 1], dtype=float)
                child_center = child_corner + new_w / 2.0
                count       += 1

                lb, ub = self._trans_lb_ub(b_data, d_data, b_model, R,
                                           child_corner, new_w)

                # Refinement trigger
                if self.best_inlier_count < 2 * lb:
                    t_ref, ref_inliers = optimize_t_MC(
                        b_data, d_data, b_model, child_center, R,
                        self.best_inlier_count)
                    if ref_inliers > self.best_inlier_count:
                        self.best_inlier_count = ref_inliers
                        self.best_t            = t_ref
                        print(f"TRANS NEW BEST -> Inliers: {self.best_inlier_count}, "
                              f"UB: {ub}, t: {t_ref}")
                        # Prune heap
                        new_heap = []
                        while heap:
                            e = heapq.heappop(heap)
                            if -e[0] > self.best_inlier_count:
                                new_heap.append(e)
                            else:
                                break
                        heapq.heapify(new_heap)
                        heap = new_heap

                if ub < self.best_inlier_count:
                    continue

                heapq.heappush(heap,
                    (-ub, -new_w, list(child_corner), new_w))

        print("Translation Queue Empty.")
        print(f"Translation Inlier num: {self.best_inlier_count}, UB: {last_ub}")
        return self.best_t

    def _trans_lb_ub(self, b_data, d_data, b_model, R,
                     node_corner, w):
        """
        Compute (lb, ub) for a translation node.
        center = corner + w/2
        psi[i]       = disp_dist at center translation
        lb += 1 if trans_thresh - psi[i] > 0
        ub += 1 if trans_thresh - psi[i] + maxTransDist[i] > 0

        maxTransDist[i]: max disp_dist over 8 corner translations relative to center.
        C++: acos((b_center·b_vertex + 1) / (√(1+|b_c|²) · √(1+|b_v|²)))
        """
        center = node_corner + w / 2.0

        # psi at center
        bdt_c  = compute_b_at_t(b_data, d_data, center)  # (N,3)
        bRt_c  = (R @ bdt_c.T).T                          # (N,3)
        psi    = disp_dist_batch(bRt_c, b_model)           # (N,)

        lb = int(np.sum(psi < self.trans_thresh))

        # maxTransDist: max over 8 corners
        max_dist = np.zeros(len(b_data))
        for k in range(8):
            vertex = node_corner + w * np.array(
                [k & 1, (k >> 1) & 1, (k >> 2) & 1], dtype=float)
            bdt_v  = compute_b_at_t(b_data, d_data, vertex)
            bRt_v  = (R @ bdt_v.T).T
            # C++ formula: acos((b_c·b_v + 1) / (√(1+|b_c|²) · √(1+|b_v|²)))
            dot_cv = np.einsum('ij,ij->i', bRt_c, bRt_v)
            nrm_c  = np.linalg.norm(bRt_c, axis=1)
            nrm_v  = np.linalg.norm(bRt_v, axis=1)
            arg    = np.clip((dot_cv + 1.0) /
                             (np.sqrt(1.0 + nrm_c**2) *
                              np.sqrt(1.0 + nrm_v**2)), -1.0, 1.0)
            d_kv   = np.arccos(arg)
            d_kv   = np.minimum(d_kv, PI / 2.0)   # C++ cap at PI/2
            max_dist = np.maximum(max_dist, d_kv)

        ub = int(np.sum(self.trans_thresh - psi + max_dist > 0))
        return lb, ub


# ══════════════════════════════════════════════════════════════════════════════
#  Data loader  (replaces BeyondPointLoader – matches C++ loadLines exactly)
# ══════════════════════════════════════════════════════════════════════════════

def load_lines_full(file_path: str) -> np.ndarray:
    """
    Load lines from a file in C++ format:
        <N>
        sp_x sp_y sp_z  ep_x ep_y ep_z   (one line per row)

    Returns ndarray of shape (N, 9):
        cols 0-2 : sp  (start point)
        cols 3-5 : ep  (end point)
        cols 6-8 : d_  (unit direction = normalize(ep - sp))

    Also computes b_ = d_ × m_  (displacement, closest point to origin),
    stored as attribute on the returned array via a simple struct.
    """
    raw = np.loadtxt(file_path, skiprows=1)
    sp  = raw[:, :3]
    ep  = raw[:, 3:6]

    diff  = ep - sp
    norms = np.linalg.norm(diff, axis=1, keepdims=True)
    d_    = diff / (norms + 1e-12)

    # b_ = sp - (sp·d_)·d_   (foot of perpendicular from origin to line)
    sp_dot_d = np.einsum('ij,ij->i', sp, d_)
    b_       = sp - sp_dot_d[:, None] * d_

    data = np.hstack([sp, ep, d_])   # (N, 9)

    # Attach b_ as a separate array (returned as tuple for clarity)
    return data, b_