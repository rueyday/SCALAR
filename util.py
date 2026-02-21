import numpy as np
from typing import Optional, List, Tuple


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

        if sp is None or ep is None:
            return

        self.sp_ = sp.copy()
        self.ep_ = ep.copy()
        diff = ep - sp
        nrm = np.linalg.norm(diff)

        if nrm < 1e-12:   # degenerate: sp == ep
            return

        self.m_ = np.cross(sp, ep) / nrm
        self.d_ = diff / nrm
        self.b_ = np.cross(self.d_, self.m_)
        self.empty_ = False

    @staticmethod
    def load_lines(fname: str) -> Tuple[int, list, list, list]:
        with open(fname) as f:
            tokens = f.read().split()

        idx = 0
        N = int(tokens[idx]); idx += 1
        lines_, dir_, disp_ = [], [], []

        for _ in range(N):
            sp = np.array([float(tokens[idx + k]) for k in range(3)]); idx += 3
            ep = np.array([float(tokens[idx + k]) for k in range(3)]); idx += 3
            line = LINE3D(sp, ep)
            if not line.empty_:
                lines_.append(line)
                dir_.append(line.d_)
                disp_.append(line.b_)

        return len(lines_), lines_, dir_, disp_


def parse_config(fname: str) -> dict:
    cfg = {}
    with open(fname) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            if '=' in line:
                k, v = line.split('=', 1)
                cfg[k.strip()] = float(v.strip())
    return cfg