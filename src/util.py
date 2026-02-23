import numpy as np

def load_lines(file_path: str) -> np.ndarray:
    raw = np.loadtxt(file_path, skiprows=1)
    sp  = raw[:, :3]
    ep  = raw[:, 3:6]

    diff  = ep - sp
    norms = np.linalg.norm(diff, axis=1, keepdims=True)
    d_    = diff / (norms + 1e-12)

    # b_ = d_ × m_ = sp - (sp·d_)·d_  Displacement: closest point to origin, foot of perpendicular from origin to line
    sp_dot_d = np.einsum('ij,ij->i', sp, d_)
    b_       = sp - sp_dot_d[:, None] * d_

    data = np.hstack([sp, ep, d_])   # (N, 9)
    
    return data, b_