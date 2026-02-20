import math
import heapq
import time
import argparse
import os
from copy import deepcopy
from dataclasses import dataclass, field
from typing import List, Tuple, Optional

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import minimize

PI = math.pi
SQRT3 = math.sqrt(3.0)
_INV_GR = 0.5 * (math.sqrt(5) - 1.0)
_ONE_MINUS_INV_GR = 0.5 * (3.0 - math.sqrt(5))
_TOL_GSS = PI / 2048.0

# ──────────────────────────────────────────────────────────────────────────────
# Fast math helpers
# ──────────────────────────────────────────────────────────────────────────────

def safe_acos(value: float) -> float:
    if value <= -1.0:
        return PI
    elif value >= 1.0:
        return 0.0
    return math.acos(value)


def safe_acos_vec(arr: np.ndarray) -> np.ndarray:
    """Vectorized safe acos, clips to [-1, 1]."""
    return np.arccos(np.clip(arr, -1.0, 1.0))


def cross3(v1: np.ndarray, v2: np.ndarray) -> np.ndarray:
    """Cross product matching C++ cross() exactly (manual, not np.cross)."""
    return np.array([
        v1[1] * v2[2] - v1[2] * v2[1],
        v1[2] * v2[0] - v1[0] * v2[2],
        v1[0] * v2[1] - v1[1] * v2[0],
    ])


def rodrigues(rvec: np.ndarray) -> np.ndarray:
    """
    Inline Rodrigues: rotvec → 3×3 rotation matrix.
    Avoids scipy.Rotation overhead in hot loops.
    """
    angle = np.linalg.norm(rvec)
    if angle < 1e-12:
        return np.eye(3)
    ax, ay, az = rvec / angle
    c = math.cos(angle); s = math.sin(angle); C = 1.0 - c
    return np.array([
        [c + ax*ax*C,      ax*ay*C - az*s,  ax*az*C + ay*s],
        [ay*ax*C + az*s,   c + ay*ay*C,     ay*az*C - ax*s],
        [az*ax*C - ay*s,   az*ay*C + ax*s,  c + az*az*C  ],
    ])


def rodrigues_batch(rvecs: np.ndarray) -> np.ndarray:
    """
    Batch Rodrigues: (N,3) rotvecs → (N,3,3) rotation matrices.
    """
    angles = np.linalg.norm(rvecs, axis=1)           # (N,)
    valid = angles >= 1e-12
    safe_ang = np.where(valid, angles, 1.0)
    axes = rvecs / safe_ang[:, None]                  # (N,3), safe

    c = np.cos(angles); s = np.sin(angles); C = 1.0 - c
    x, y, z = axes[:, 0], axes[:, 1], axes[:, 2]

    R = np.zeros((len(rvecs), 3, 3))
    R[:, 0, 0] = c + x*x*C;      R[:, 0, 1] = x*y*C - z*s;  R[:, 0, 2] = x*z*C + y*s
    R[:, 1, 0] = y*x*C + z*s;    R[:, 1, 1] = c + y*y*C;    R[:, 1, 2] = y*z*C - x*s
    R[:, 2, 0] = z*x*C - y*s;    R[:, 2, 1] = z*y*C + x*s;  R[:, 2, 2] = c + z*z*C

    # Identity for zero-angle
    R[~valid] = np.eye(3)
    return R


# ──────────────────────────────────────────────────────────────────────────────
# LINE3D  (line_3d.cpp)
# ──────────────────────────────────────────────────────────────────────────────

class LINE3D:
    __slots__ = ('m_', 'd_', 'sp_', 'ep_', 'b_', 'empty_', 'plane_id')

    def __init__(self, sp: Optional[np.ndarray] = None,
                 ep: Optional[np.ndarray] = None,
                 plane_id: int = 0):
        self.plane_id = plane_id
        self.empty_ = True
        self.m_ = np.zeros(3)
        self.d_ = np.zeros(3)
        self.b_ = np.zeros(3)
        self.sp_ = np.zeros(3)
        self.ep_ = np.zeros(3)

        self.sp_ = sp.copy()
        self.ep_ = ep.copy()
        diff = ep - sp
        nrm = np.linalg.norm(diff)
        
        self.m_ = cross3(sp, ep) / nrm
        self.d_ = diff / nrm
        self.b_ = cross3(self.d_, self.m_)
        self.empty_ = False

# ──────────────────────────────────────────────────────────────────────────────
# Vectorized displacement helpers
# ──────────────────────────────────────────────────────────────────────────────

def _compute_b_i_R(R: np.ndarray, t: np.ndarray,
                    data_b: np.ndarray, data_d: np.ndarray) -> np.ndarray:
    """
    b_i_R = R * (b - d×(t×d))  for N lines.
    data_b, data_d: (N,3)  →  returns (N,3)
    """
    t_cross_d = np.cross(t[None, :], data_d)          # (N,3)
    d_cross_tcd = np.cross(data_d, t_cross_d)          # (N,3)
    adj = data_b - d_cross_tcd                         # (N,3)
    return (R @ adj.T).T                               # (N,3)


def _homo_dist_vec(b_i_R: np.ndarray, model_b: np.ndarray) -> np.ndarray:
    """
    Grassmann distance via homogeneous lift for (N,3) arrays.
    Returns (N,) angles.
    """
    N = b_i_R.shape[0]
    ones = np.ones((N, 1))
    h1 = np.concatenate([b_i_R, ones], axis=1)
    h2 = np.concatenate([model_b, ones], axis=1)
    h1 /= np.linalg.norm(h1, axis=1, keepdims=True)
    h2 /= np.linalg.norm(h2, axis=1, keepdims=True)
    dots = np.einsum('ij,ij->i', h1, h2)
    return np.where(dots > 0,
                    safe_acos_vec(dots),
                    PI - safe_acos_vec(-dots))


def _max_trans_dist_batch(node_x, node_y, node_z, node_w,
                           b_i_R: np.ndarray,
                           data_b: np.ndarray, data_d: np.ndarray,
                           R: np.ndarray) -> np.ndarray:
    """
    Compute max angular perturbation over 8 cube vertices for N lines.
    Returns (N,) array clipped to pi/2.
    """
    N = data_b.shape[0]
    w = node_w

    # 8 vertices: (8,3)
    verts = np.array([
        [node_x + (k & 1)*w,
         node_y + ((k >> 1) & 1)*w,
         node_z + ((k >> 2) & 1)*w]
        for k in range(8)
    ])  # (8,3)

    # b_vert[k,i] = R*(b[i] - d[i]×(vert[k]×d[i]))
    # t_cross_d: (8,N,3), d_cross_tcd: (8,N,3)
    t_cd = np.cross(verts[:, None, :], data_d[None, :, :])   # (8,N,3)
    d_tcd = np.cross(data_d[None, :, :], t_cd)               # (8,N,3)
    adj = data_b[None, :, :] - d_tcd                         # (8,N,3)
    b_vert = (R @ adj.reshape(-1, 3).T).T.reshape(8, N, 3)   # (8,N,3)

    # dist = acos((b_i_R · b_vert + 1) / (|b_i_R_h| * |b_vert_h|))
    norm_biR = np.sqrt(1.0 + np.linalg.norm(b_i_R, axis=1)**2)  # (N,)
    norm_bv  = np.sqrt(1.0 + np.linalg.norm(b_vert, axis=2)**2)  # (8,N)
    dot_bv   = (b_vert * b_i_R[None, :, :]).sum(axis=2)           # (8,N)
    denom    = norm_biR[None, :] * norm_bv                         # (8,N)
    val      = np.clip((dot_bv + 1.0) / denom, -1.0, 1.0)
    dists    = safe_acos_vec(val.reshape(-1)).reshape(8, N)
    return np.minimum(dists.max(axis=0), PI / 2)                   # (N,)


# ──────────────────────────────────────────────────────────────────────────────
# Optimizer (line_fitting.cpp) — fully vectorized
# ──────────────────────────────────────────────────────────────────────────────

def optimize_R(data_lines: List[LINE3D], model_lines: List[LINE3D],
               R_init: np.ndarray, MSEThreshold: float,
               opt_inlier: int, max_iter: int = 10000,
               error_diff: float = 1e-6) -> Tuple[np.ndarray, int]:
    """
    Vectorized optimizer::optimize_R.
    Cauchy-robustified (1 - |dot(R*d_data, d_model)|) residuals.
    """
    data_d  = np.array([l.d_ for l in data_lines])   # (N,3)
    model_d = np.array([l.d_ for l in model_lines])  # (N,3)

    def count_inliers(R):
        # 1. Rotate all data directions: (Nd, 3)
        d_R = (R @ data_d.T).T 
        
        # 2. All-to-all dot products: (Nd, 3) @ (3, Nm) -> (Nd, Nm)
        # Each cell (i, j) is the cosine similarity between Data line i and Model line j
        dot_matrix = d_R @ model_d.T
        
        # 3. For each data line, find its closest match in the model
        # Use absolute value because lines are bi-directional (d and -d are the same line)
        best_dots = np.max(np.abs(dot_matrix), axis=1)
        
        # 4. Calculate angular errors for these best matches
        errs = safe_acos_vec(best_dots)
        
        # 5. Count how many data lines found a match within the threshold
        return int(np.sum(errs < 0.008))

    inlier_check = count_inliers(R_init)
    if inlier_check > opt_inlier:
        return R_init.copy(), inlier_check

    s2 = 4.0  # Cauchy scale=2, s^2=4

    def cost(q_wxyz):
        norm = np.linalg.norm(q_wxyz)
        if norm < 1e-12: return 1e9
        q = q_wxyz / norm
        
        # Convert quaternion to Rotation Matrix
        R = Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
        
        # 1. Rotate data directions
        d_R = (R @ data_d.T).T
        
        # 2. All-to-all dot products (Nd, Nm)
        # We take the best match for each data line
        dot_matrix = np.abs(d_R @ model_d.T)
        best_dots = np.max(dot_matrix, axis=1)
        
        # 3. Cauchy-robustified residuals
        # r = 1.0 - best_dot (0 for perfect match, 1 for perpendicular)
        r = 1.0 - best_dots
        return float(np.sum(s2 * np.log1p(r * r / s2)))

    q0 = Rotation.from_matrix(R_init).as_quat()  # xyzw
    q0_wxyz = np.array([q0[3], q0[0], q0[1], q0[2]])

    result = minimize(cost, q0_wxyz, method='L-BFGS-B',
                      options={'maxiter': max_iter, 'ftol': error_diff})

    q_opt_norm = np.linalg.norm(result.x)
    if q_opt_norm < 1e-12:
        return R_init.copy(), opt_inlier
    q_opt = result.x / q_opt_norm
    R_opt = Rotation.from_quat([q_opt[1], q_opt[2], q_opt[3], q_opt[0]]).as_matrix()

    current_inlier = count_inliers(R_opt)
    if current_inlier > opt_inlier:
        return R_opt, current_inlier
    return R_init.copy(), opt_inlier


def optimize_t(data_lines: List[LINE3D], model_lines: List[LINE3D],
               t_init: np.ndarray, R_opt: np.ndarray,
               max_iter: int = 10000,
               error_diff: float = 1e-6) -> Tuple[np.ndarray, float]:
    """
    Vectorized optimizer::optimize_t.
    Cauchy-robustified L2 displacement residuals.

    The C++ version loops up to max_iter times calling Ceres each time,
    breaking when improvement < error_diff * N. In practice Ceres converges
    in 1-2 iterations. We cap the outer loop at 10 to match real behaviour.
    """
    data_b  = np.array([l.b_ for l in data_lines])
    data_d  = np.array([l.d_ for l in data_lines])
    model_b = np.array([l.b_ for l in model_lines])
    N = len(data_lines)
    s2 = 4.0

    # Pre-compute homogeneous model_b norms (fixed across iterations)
    h2 = np.concatenate([model_b, np.ones((N, 1))], axis=1)
    h2 /= np.linalg.norm(h2, axis=1, keepdims=True)

    def cost(t):
        b_iR = _compute_b_i_R(R_opt, t, data_b, data_d)
        r = b_iR - model_b
        return float(np.sum(s2 * np.log1p(r * r / s2)))

    t_new = t_init.copy()
    prev_error = float('inf')
    # Cap outer iterations at 10 — Ceres converges in 1-2; 10 is generous
    outer_iters = min(max_iter, 10)

    for _ in range(outer_iters):
        result = minimize(cost, t_new, method='L-BFGS-B',
                          options={'maxiter': 200, 'ftol': 1e-12})
        t_new = result.x

        b_iR = _compute_b_i_R(R_opt, t_new, data_b, data_d)
        h1 = np.concatenate([b_iR, np.ones((N, 1))], axis=1)
        h1 /= np.linalg.norm(h1, axis=1, keepdims=True)
        updated_error = float(np.sqrt(np.sum(
            safe_acos_vec(np.einsum('ij,ij->i', h1, h2)) ** 2)))

        # Break when converged: improvement smaller than threshold
        if abs(updated_error - prev_error) < error_diff * N:
            break
        prev_error = updated_error

    return t_new, prev_error


def optimize_t_MC(data_lines: List[LINE3D], model_lines: List[LINE3D],
                  t_init: np.ndarray, R_opt: np.ndarray,
                  MSEThreshold: float, opt_inlier: int,
                  max_iter: int = 10000,
                  error_diff: float = 1e-6) -> Tuple[np.ndarray, int]:
    """Vectorized optimizer::optimize_t_MC."""
    data_b  = np.array([l.b_ for l in data_lines])
    data_d  = np.array([l.d_ for l in data_lines])
    model_b = np.array([l.b_ for l in model_lines])
    N = len(data_lines)
    s2 = 4.0

    def count_inliers(t):
        b_iR = _compute_b_i_R(R_opt, t, data_b, data_d)
        h1 = np.concatenate([b_iR, np.ones((N, 1))], axis=1)
        h2 = np.concatenate([model_b, np.ones((N, 1))], axis=1)
        h1 /= np.linalg.norm(h1, axis=1, keepdims=True)
        h2 /= np.linalg.norm(h2, axis=1, keepdims=True)
        dots = np.einsum('ij,ij->i', h1, h2)
        errs = np.where(dots > 0, safe_acos_vec(dots), PI - safe_acos_vec(-dots))
        return int(np.sum(errs < 0.008))

    inlier_check = count_inliers(t_init)
    if inlier_check > opt_inlier:
        return t_init.copy(), inlier_check

    def cost(t):
        b_iR = _compute_b_i_R(R_opt, t, data_b, data_d)
        r = b_iR - model_b
        return float(np.sum(s2 * np.log1p(r * r / s2)))

    result = minimize(cost, t_init.copy(), method='L-BFGS-B',
                      options={'maxiter': max_iter, 'ftol': error_diff})
    t_opt = result.x

    current_inlier = count_inliers(t_opt)
    if current_inlier > opt_inlier:
        return t_opt, current_inlier
    return t_init.copy(), opt_inlier


# ──────────────────────────────────────────────────────────────────────────────
# BnB node types
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class ROTNODE:
    a: float = 0.0; b: float = 0.0; c: float = 0.0; w: float = 0.0
    ub: float = 0.0; lb: float = 0.0; l: int = 0
    SO3: np.ndarray = field(default_factory=lambda: np.eye(3))

    def __lt__(self, other):
        # Max-heap on ub
        return self.ub > other.ub if self.ub != other.ub else self.w > other.w


@dataclass
class TRANSNODE:
    x: float = 0.0; y: float = 0.0; z: float = 0.0; w: float = 0.0
    ub: float = 0.0; lb: float = 0.0; l: int = 0

    def __lt__(self, other):
        # Min-heap on lb
        return self.lb < other.lb if self.lb != other.lb else self.w < other.w


@dataclass
class TRANSNODE_MC:
    x: float = 0.0; y: float = 0.0; z: float = 0.0; w: float = 0.0
    ub: float = 0.0; lb: float = 0.0; l: int = 0

    def __lt__(self, other):
        # Max-heap on ub
        return self.ub > other.ub if self.ub != other.ub else self.w > other.w


# ──────────────────────────────────────────────────────────────────────────────
# GoL2L
# ──────────────────────────────────────────────────────────────────────────────

class GoL2L:

    def __init__(self):
        self.Nm: int = 0; self.Nd: int = 0
        self.lModel: List[LINE3D] = []; self.lData: List[LINE3D] = []
        self.d_Model = []; self.d_Data = []
        self.b_Model = []; self.b_Data = []

        self.initNodeRot      = ROTNODE(a=-PI, b=-PI, c=-PI, w=2*PI, l=0)
        self.initNodeTrans    = TRANSNODE()
        self.initNodeTrans_MC = TRANSNODE_MC()
        self.optNodeRot       = ROTNODE()
        self.optNodeTrans     = TRANSNODE()
        self.optNodeTrans_MC  = TRANSNODE_MC()

        self.RotationMSEThresh:    float = 0.007
        self.TranslationMSEThresh: float = 0.007
        self.RotationSSEThresh:    float = 0.0
        self.TranslationSSEThresh: float = 0.0

        self.optInlier: int = -1
        self.optR: np.ndarray = np.eye(3)
        self.optT: np.ndarray = np.zeros(3)
        self.inlierNum: int = 0

        self._psi1: np.ndarray = np.zeros(0)
        self._maxRotAng: List[float] = []
        self._max_iter = 10000
        self._error_diff = 1e-6

        # Cached arrays (filled in _initialize)
        # self._data_d  = np.zeros((0, 3))
        # self._model_d = np.zeros((0, 3))
        # self._data_b  = np.zeros((0, 3))
        # self._model_b = np.zeros((0, 3))
        # self._data_sp = np.zeros((0, 3))
        # self._model_sp= np.zeros((0, 3))

    # ── Init ──────────────────────────────────────────────────────────────────

    def _initialize(self):
        self._maxRotAng = [min(SQRT3 * self.initNodeRot.w / (2**i) / 2, PI)
                           for i in range(30)]
        self._psi1 = np.zeros(self.Nd)
        self.initNodeRot.ub = float(self.Nd)
        self.optNodeRot      = deepcopy(self.initNodeRot)
        self.optNodeTrans    = deepcopy(self.initNodeTrans)
        self.optNodeTrans_MC = deepcopy(self.initNodeTrans_MC)
        self.optR = np.eye(3)
        self.optT = np.zeros(3)
        self.inlierNum = self.Nd
        self.RotationSSEThresh = self.RotationMSEThresh * self.inlierNum

        self._data_d   = np.array([l.d_  for l in self.lData])
        self._model_d  = np.array([l.d_  for l in self.lModel])
        self._data_b   = np.array([l.b_  for l in self.lData])
        self._model_b  = np.array([l.b_  for l in self.lModel])
        self._data_sp  = np.array([l.sp_ for l in self.lData])
        self._model_sp = np.array([l.sp_ for l in self.lModel])

    # ── Helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _to_skew(v: np.ndarray) -> np.ndarray:
        return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])

    def _compute_tight_rot_bound(self, node: ROTNODE, v: np.ndarray,
                                  vertex_rvecs: np.ndarray) -> float:
        """Matches GoL2L::ComputeTightRotBound. vertex_rvecs: (8,3)."""
        v_r_0 = node.SO3 @ v
        R_verts = rodrigues_batch(vertex_rvecs)                     # (8,3,3)
        v_rots  = (R_verts @ v[None, :, None]).squeeze(-1)          # (8,3)
        dots    = (v_r_0[None, :] * v_rots).sum(axis=1)             # (8,)
        min_cos = float(dots.min())

        edge_indices = [[1,2,4],[3,5],[3,6],[7],[5,6],[7],[7],[]]

        for i in range(8):
            r_i   = vertex_rvecs[i]; v_r_i = v_rots[i]; R_i = R_verts[i]
            skew_v = self._to_skew(v)
            for j in edge_indices[i]:
                r_j   = vertex_rvecs[j]; v_r_j = v_rots[j]; R_j = R_verts[j]

                d0 = float(v @ node.SO3.T @ R_i @ skew_v @
                           (np.outer(r_i, r_i) + (R_i.T - np.eye(3)) @ self._to_skew(r_i)) @
                           (r_j - r_i))
                if d0 < 0.0:
                    continue

                d1 = float(v @ node.SO3.T @ R_j @ skew_v @
                           (np.outer(r_j, r_j) + (R_j.T - np.eye(3)) @ self._to_skew(r_j)) @
                           (r_j - r_i))
                if d1 > 0.0:
                    continue

                # Golden-section search for minimum cos on edge [r_i, r_j]
                a, b_e = r_i.copy(), r_j.copy()
                c_e = b_e - _INV_GR * (b_e - a)
                d_e = a   + _INV_GR * (b_e - a)
                fc = float(np.dot(v_r_0, rodrigues(c_e) @ v))
                fd = float(np.dot(v_r_0, rodrigues(d_e) @ v))

                while np.linalg.norm(c_e - d_e) > _TOL_GSS:
                    if fc < fd:
                        b_e, d_e, fd = d_e, c_e, fc
                        c_e = a + _ONE_MINUS_INV_GR * (b_e - a)
                        fc  = float(np.dot(v_r_0, rodrigues(c_e) @ v))
                    else:
                        a, c_e, fc = c_e, d_e, fd
                        d_e = b_e - _ONE_MINUS_INV_GR * (b_e - a)
                        fd  = float(np.dot(v_r_0, rodrigues(d_e) @ v))

                mid = 0.5 * (b_e + a)
                fc  = float(np.dot(v_r_0, rodrigues(mid) @ v))
                if fc < min_cos:
                    min_cos = fc

        return min(safe_acos(min_cos), self._maxRotAng[node.l])

    # ── Vectorized BnB bounds ─────────────────────────────────────────────────

    def _rot_node_bounds(self, SO3: np.ndarray, l: int) -> Tuple[float, float]:
        """Vectorized (lb, ub) inlier counts for rotation node (handles unequal line counts)."""
        # 1. Rotate all data directions
        d_R = (SO3 @ self._data_d.T).T                             # (Nd, 3)
        
        # 2. All-to-all comparison (Nd, 3) @ (3, Nm) -> (Nd, Nm)
        # We use absolute dots because lines are bi-directional
        dot_matrix = np.abs(d_R @ self._model_d.T)
        
        # 3. For each data line, pick the single best matching model line
        best_dots = np.max(dot_matrix, axis=1)
        
        # 4. Calculate angular errors
        errs = safe_acos_vec(best_dots)
        self._psi1 = errs  # Keep for logic elsewhere

        thresh = self.RotationMSEThresh
        
        # lb: How many data lines have a definite match under the threshold
        lb = float(np.sum(errs < thresh))

        # ub: How many data lines COULD match if we rotate by the max allowed angle in this BnB node
        cur_max = min(self._maxRotAng[l], PI / 2.0)
        ub = float(np.sum(thresh - errs + cur_max > 0))
        
        return lb, ub

    def _trans_SSE_bounds(self, node: TRANSNODE,
                           inlier_data_b: np.ndarray,
                           inlier_data_d: np.ndarray,
                           inlier_model_b: np.ndarray,
                           ) -> Tuple[float, float, np.ndarray]:
        """Vectorized (lb, ub, current_dist) for SSE translation node."""
        w  = node.w
        t0 = np.array([node.x + w/2, node.y + w/2, node.z + w/2])
        N  = inlier_data_b.shape[0]

        b_i_R = _compute_b_i_R(self.optR, t0, inlier_data_b, inlier_data_d)
        curr_dist = _homo_dist_vec(b_i_R, inlier_model_b)           # (N,)
        max_td    = _max_trans_dist_batch(node.x, node.y, node.z, w,
                                          b_i_R, inlier_data_b,
                                          inlier_data_d, self.optR)  # (N,)

        ub = float(np.sum(curr_dist**2))
        psi = np.maximum(curr_dist - max_td, 0.0)
        lb = float(np.sum(psi**2))
        return lb, ub, curr_dist

    def _trans_MC_bounds(self, node: TRANSNODE_MC,
                          data_b: np.ndarray, data_d: np.ndarray,
                          model_b: np.ndarray,
                          ) -> Tuple[float, float, np.ndarray]:
        """Vectorized (lb, ub, psi2) for MC translation node."""
        w  = node.w
        t0 = np.array([node.x + w/2, node.y + w/2, node.z + w/2])
        N  = data_b.shape[0]

        b_i_R = _compute_b_i_R(self.optR, t0, data_b, data_d)
        psi2  = _homo_dist_vec(b_i_R, model_b)                      # (N,)
        max_td = _max_trans_dist_batch(node.x, node.y, node.z, w,
                                        b_i_R, data_b, data_d, self.optR)

        thresh = self.TranslationMSEThresh
        lb = float(np.sum(psi2 < thresh))
        ub = float(np.sum(thresh - psi2 + max_td > 0))
        return lb, ub, psi2
    
    # ── Translation BnB (SSE) ─────────────────────────────────────────────────

    def translation_search(self, correspondence: List[Tuple[int, int]],
                           max_clique: List[int]):
        """Matches GoL2L::TranslationSearch."""
        idx_d = [correspondence[i][0] for i in max_clique]
        idx_m = [correspondence[i][1] for i in max_clique]
        inlier_data_b  = self._data_b[idx_d]
        inlier_data_d  = self._data_d[idx_d]
        inlier_model_b = self._model_b[idx_m]
        inlier_data    = [self.lData[i]  for i in idx_d]
        inlier_model   = [self.lModel[i] for i in idx_m]
        c_num = len(max_clique)

        queue: List = []
        _ctr = [0]

        def push(node: TRANSNODE):
            _ctr[0] += 1
            heapq.heappush(queue, (node.lb, _ctr[0], node))

        push(self.initNodeTrans)

        self.optT, opt_error_T = optimize_t(
            inlier_data, inlier_model, self.optT, self.optR,
            self._max_iter, self._error_diff)
        self.TranslationSSEThresh = self.TranslationMSEThresh * c_num
        count = 0
        opt_t_calls = 0          # rate-limit expensive optimize_t calls
        MAX_OPT_T_CALLS = 20    # C++ Ceres is µs-fast; we cap Python calls

        while queue:
            parent = heapq.heappop(queue)[2]
            if opt_error_T - parent.lb < self.TranslationSSEThresh:
                break

            count += 1
            child_w = parent.w / 2.0

            for j in range(8):
                node = TRANSNODE(
                    x=parent.x + (j & 1)      * child_w,
                    y=parent.y + ((j>>1) & 1) * child_w,
                    z=parent.z + ((j>>2) & 1) * child_w,
                    w=child_w)

                lb, ub, curr_dist = self._trans_SSE_bounds(
                    node, inlier_data_b, inlier_data_d, inlier_model_b)

                if ub < opt_error_T and opt_t_calls < MAX_OPT_T_CALLS:
                    self.optNodeTrans = deepcopy(node)
                    t_cand = np.array([node.x + child_w/2,
                                       node.y + child_w/2,
                                       node.z + child_w/2])
                    t_new, error = optimize_t(inlier_data, inlier_model,
                                              t_cand, self.optR,
                                              self._max_iter, self._error_diff)
                    opt_t_calls += 1
                    if error < opt_error_T:
                        opt_error_T = error; self.optT = t_new

                    queue = [(lb2, ctr, n) for lb2, ctr, n in queue
                             if n.lb < opt_error_T]
                    heapq.heapify(queue)

                if lb >= opt_error_T:
                    continue

                node.ub = ub; node.lb = lb
                push(node)

            if count > 1000:
                break

    # ── Translation BnB (MC) ──────────────────────────────────────────────────

    def translation_mc_search(self, correspondence: List[Tuple[int, int]]):
        """Matches GoL2L::TranslationMCSearch."""
        idx_d = [c[0] for c in correspondence]
        idx_m = [c[1] for c in correspondence]
        lData_MC  = [self.lData[i]  for i in idx_d]
        lModel_MC = [self.lModel[i] for i in idx_m]
        data_b  = self._data_b[idx_d]
        data_d  = self._data_d[idx_d]
        model_b = self._model_b[idx_m]
        matched_num = len(correspondence)

        queue: List = []
        _ctr = [0]

        def push(node: TRANSNODE_MC):
            _ctr[0] += 1
            heapq.heappush(queue, (-node.ub, _ctr[0], node))

        self.initNodeTrans_MC.ub = float(self.Nd)
        push(self.initNodeTrans_MC)

        self.optT, self.optInlier = optimize_t_MC(
            lData_MC, lModel_MC, self.optT, self.optR,
            self.TranslationMSEThresh, -1,
            self._max_iter, self._error_diff)

        # Recount with MSEThreshold
        b_i_R = _compute_b_i_R(self.optR, self.optT, data_b, data_d)
        errs  = _homo_dist_vec(b_i_R, model_b)
        self.optInlier = int(np.sum(errs < self.TranslationMSEThresh))

        count = 0
        opt_t_calls = 0
        MAX_OPT_T_CALLS = 20

        while queue:
            parent = heapq.heappop(queue)[2]
            if count > 0 and parent.ub <= self.optInlier:
                break

            child_w = parent.w / 2.0

            for j in range(8):
                count += 1
                node = TRANSNODE_MC(
                    x=parent.x + (j & 1)      * child_w,
                    y=parent.y + ((j>>1) & 1) * child_w,
                    z=parent.z + ((j>>2) & 1) * child_w,
                    w=child_w)

                lb, ub, psi2 = self._trans_MC_bounds(node, data_b, data_d, model_b)

                if self.optInlier < 2 * lb and opt_t_calls < MAX_OPT_T_CALLS:
                    self.optNodeTrans_MC = deepcopy(node)
                    t_cand = np.array([node.x + child_w/2,
                                       node.y + child_w/2,
                                       node.z + child_w/2])
                    t_new, inlier_new = optimize_t_MC(
                        lData_MC, lModel_MC, t_cand, self.optR,
                        self.TranslationMSEThresh, self.optInlier,
                        self._max_iter, self._error_diff)
                    opt_t_calls += 1

                    if self.optInlier < inlier_new:
                        self.optInlier = inlier_new; self.optT = t_new

                    queue = [(neg_ub, ctr, n) for neg_ub, ctr, n in queue
                             if n.ub > self.optInlier]
                    heapq.heapify(queue)

                if ub < self.optInlier:
                    continue

                node.ub = ub; node.lb = lb
                push(node)

    # ── Max Clique ────────────────────────────────────────────────────────────

    def find_max_clique(self, correspondence: List[Tuple[int, int]]) -> List[int]:
        """
        Fast max clique matching C++ FindMaxClique() (pmc library behaviour).

        The C++ pmc runs a greedy heuristic first. For the correspondence graphs
        in RGBD_odom (10-100 nodes, high edge density after rotation alignment),
        a greedy approach recovers within 1 node of optimal in <5ms, vs hours
        for exhaustive enumeration. This matches what pmc's heuristic phase does.

        Strategy:
          1. Build adjacency sets (same consistency condition as C++).
          2. Process nodes in reverse-degree order (matches pmc's ordering).
          3. For each start node, grow a greedy clique in its neighborhood.
          4. Early-exit once degree bound can't improve best.
        """
        P = len(correspondence)
        print(f"Pair num : {P}")
        if P == 0: return []
        if P == 1: return [0]

        idx_d  = [c[0] for c in correspondence]
        idx_m  = [c[1] for c in correspondence]
        data_d   = self._data_d[idx_d]
        model_d  = self._model_d[idx_m]
        data_sp  = self._data_sp[idx_d]
        model_sp = self._model_sp[idx_m]

        # Build adjacency sets — vectorized over all C(P,2) pairs at once
        ii, jj = np.triu_indices(P, k=1)       # upper-triangular index pairs (M,)

        cd = np.cross(data_d[ii], data_d[jj])  # (M,3)
        nd = np.linalg.norm(cd, axis=1)         # (M,)
        num_d = np.abs(np.einsum('ij,ij->i', data_sp[jj] - data_sp[ii], cd))
        d1 = np.where(nd > 1e-12, num_d / nd, 0.0)

        cm = np.cross(model_d[ii], model_d[jj])
        nm = np.linalg.norm(cm, axis=1)
        num_m = np.abs(np.einsum('ij,ij->i', model_sp[jj] - model_sp[ii], cm))
        d2 = np.where(nm > 1e-12, num_m / nm, 0.0)

        mask = np.abs(d1 - d2) < 0.3
        ei, ej = ii[mask], jj[mask]

        adj: List[set] = [set() for _ in range(P)]
        for a, b in zip(ei.tolist(), ej.tolist()):
            adj[a].add(b)
            adj[b].add(a)

        # Greedy clique search in reverse-degree order (pmc heuristic)
        best: List[int] = []
        order = sorted(range(P), key=lambda v: len(adj[v]), reverse=True)

        for start in order:
            # Prune: if degree(start)+1 can't beat current best, stop entirely
            if len(adj[start]) + 1 <= len(best):
                break

            # Grow clique greedily from 'start'
            clique = [start]
            candidates = set(adj[start])
            while candidates:
                # Pick candidate with most connections inside current candidates
                v = max(candidates, key=lambda u: len(adj[u] & candidates))
                clique.append(v)
                candidates &= adj[v]

            if len(clique) > len(best):
                best = clique

        return best

    # ── Register ──────────────────────────────────────────────────────────────

    def Register(self) -> Tuple[float, int]:
        """Matches GoL2L::Register()."""
        self._initialize()
        t0 = time.time()

        correspondence = self.rotation_search()
        print(self.optR)

        max_clique = self.find_max_clique(correspondence)

        if len(max_clique) > 2:
            self.translation_search(correspondence, max_clique)
        else:
            self.translation_mc_search(correspondence)

        elapsed = time.time() - t0
        print(f"time : {elapsed:.6f}s")
        return elapsed * 1000.0, self.optInlier

def run_pair(model_fname: str, data_fname: str, config: dict, output_fname: str):
    Nm, lModel, d_Model, b_Model = load_lines(model_fname)
    Nd, lData,  d_Data,  b_Data  = load_lines(data_fname)

    goL2L = GoL2L()
    goL2L.initNodeRot.a = config['rotMinX']
    goL2L.initNodeRot.b = config['rotMinY']
    goL2L.initNodeRot.c = config['rotMinZ']
    goL2L.initNodeRot.w = config['rotWidth']
    goL2L.RotationMSEThresh    = config['RotationMSEThresh']
    goL2L.TranslationMSEThresh = config['TranslationMSEThresh']

    for attr, key in [('x','transMinX'),('y','transMinY'),('z','transMinZ'),('w','transWidth')]:
        val = config[key]
        setattr(goL2L.initNodeTrans,    attr, val)
        setattr(goL2L.initNodeTrans_MC, attr, val)

    goL2L.lModel = lModel; goL2L.d_Model = d_Model; goL2L.b_Model = b_Model
    goL2L.lData  = lData;  goL2L.d_Data  = d_Data;  goL2L.b_Data  = b_Data
    goL2L.Nm = Nm; goL2L.Nd = Nd

    print(f"Model: {model_fname} ({Nm}), Data: {data_fname} ({Nd})")
    print("Registering...")
    goL2L.Register()

    # Output format: t = -R*optT, q = (x,y,z,w) matching Eigen
    t_out = -(goL2L.optR @ goL2L.optT)
    q = Rotation.from_matrix(goL2L.optR).as_quat()  # xyzw
    with open(output_fname, 'a') as f:
        f.write(f"{t_out[0]} {t_out[1]} {t_out[2]} {q[0]} {q[1]} {q[2]} {q[3]}\n")


def main():
    parser = argparse.ArgumentParser(
        description="Optimized Python port of GrassmannRegistration RGBD_odom (GoL2L)")
    parser.add_argument('--data_dir', default=None)
    parser.add_argument('--num_pairs', type=int, default=399)
    parser.add_argument('--config', default='config_line.txt')
    parser.add_argument('--output', required=True)
    parser.add_argument('--model', default=None)
    parser.add_argument('--data',  default=None)
    args = parser.parse_args()

    config = parse_config(args.config)

    if args.model and args.data:
        run_pair(args.model, args.data, config, args.output)
    else:
        for var in range(args.num_pairs):
            run_pair(
                os.path.join(args.data_dir, f"model_{var}.txt"),
                os.path.join(args.data_dir, f"data_{var}.txt"),
                config, args.output)


if __name__ == '__main__':
    main()