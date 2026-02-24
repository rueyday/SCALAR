import numpy as np

def compute_angle_errors(d_rotated: np.ndarray, d_model: np.ndarray) -> np.ndarray:
    dots = np.einsum('ij,ij->i', d_rotated, d_model)
    return np.where(dots >= 0, np.arccos(np.clip(dots, -1.0, 1.0)), 
                    np.pi - np.arccos(np.clip(-dots, -1.0, 1.0)))

def angle_axis_to_matrix(rvec: np.ndarray) -> np.ndarray:
    angle = np.linalg.norm(rvec)
    if angle < 1e-12:
        return np.eye(3)
    ax = rvec / angle
    c, s, C = np.cos(angle), np.sin(angle), 1 - np.cos(angle)
    x, y, z = ax
    return np.array([
        [c + x*x*C,     x*y*C - z*s,  x*z*C + y*s],
        [y*x*C + z*s,   c + y*y*C,    y*z*C - x*s],
        [z*x*C - y*s,   z*y*C + x*s,  c + z*z*C  ]
    ])