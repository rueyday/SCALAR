import numpy as np
from dataclasses import dataclass
from typing import List, Tuple

config_file = "config_line.txt"

@dataclass
class ROTNODE:
    a: float = 0.0; b: float = 0.0; c: float = 0.0; w: float = 0.0
    ub: float = 0.0; lb: float = 0.0; l: int = 0
    SO3: np.ndarray = field(default_factory=lambda: np.eye(3))

    def __lt__(self, other):
        # Max-heap on ub
        return self.ub > other.ub if self.ub != other.ub else self.w > other.w

config = {}
with open(config_file) as f:
    for line in f:
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        if '=' in line:
            k, v = line.split('=', 1)
            config[k.strip()] = float(v.strip())
print("Config:", config)

class bnb:
    def __init__(self):
        self.initNodeRot = ROTNODE(a=config['rotMinX'], b=config['rotMinY'], c=config['rotMinZ'], w=config['rotWidth'], l=0)

        self.RotationMSEThresh  = config['RotationMSEThresh']
        self.TranslationMSEThresh = config['TranslationMSEThresh']



        return

    # def rotation_bnb(self) -> List[Tuple[int, int]]:
    #         self.optInlier = -1
    #         correspondence: List[Tuple[int, int]] = []

    #         # Initial refinement
    #         self.optR, self.optInlier = optimize_R(
    #             self.lData, self.lModel, self.optR,
    #             self.RotationMSEThresh, self.optInlier,
    #             self._max_iter, self._error_diff)

    #         d_R  = (self.optR @ self._data_d.T).T
    #         # dots = np.einsum('ij,ij->i', d_R, self._model_d)
    #         dot_matrix = d_R @ self._model_d.T                 # Shape: (170, 171)
    #         dots = np.max(np.abs(dot_matrix), axis=1)         # Find best match for each data line
    #         errs = np.where(dots > 0, safe_acos_vec(dots), PI - safe_acos_vec(-dots))
    #         self.optInlier = int(np.sum(errs < self.RotationMSEThresh))

    #         queue: List = []
    #         _ctr = [0]

    #         def push(node: ROTNODE):
    #             _ctr[0] += 1
    #             heapq.heappush(queue, (-node.ub, _ctr[0], node))

    #         push(self.initNodeRot)

    #         while queue:
    #             parent = heapq.heappop(queue)[2]
    #             if parent.ub <= self.optInlier:
    #                 break

    #             child_w = parent.w / 2.0
    #             child_l = parent.l + 1

    #             for j in range(8):
    #                 a = parent.a + (j & 1)       * child_w
    #                 b = parent.b + ((j>>1) & 1)  * child_w
    #                 c = parent.c + ((j>>2) & 1)  * child_w
    #                 v1 = a + child_w/2; v2 = b + child_w/2; v3 = c + child_w/2
    #                 t  = math.sqrt(v1*v1 + v2*v2 + v3*v3)

    #                 if t - SQRT3*child_w/2 > PI:
    #                     continue

    #                 node = ROTNODE(a=a, b=b, c=c, w=child_w, l=child_l)
    #                 if t > 0:
    #                     ux, uy, uz = v1/t, v2/t, v3/t
    #                     ct = math.cos(t); C = 1-ct; st = math.sin(t)
    #                     node.SO3 = np.array([
    #                         [ct+ux*ux*C,   ux*uy*C-uz*st, ux*uz*C+uy*st],
    #                         [ux*uy*C+uz*st, ct+uy*uy*C,   uy*uz*C-ux*st],
    #                         [ux*uz*C-uy*st, uy*uz*C+ux*st, ct+uz*uz*C  ],
    #                     ])
    #                 else:
    #                     node.SO3 = np.eye(3)

    #                 lb, ub = self._rot_node_bounds(node.SO3, child_l)

    #                 if self.optInlier < 2 * lb:
    #                     self.optNodeRot = deepcopy(node)
    #                     R_new, inlier_new = optimize_R(
    #                         self.lData, self.lModel, node.SO3.copy(),
    #                         self.RotationMSEThresh, self.optInlier,
    #                         self._max_iter, self._error_diff)

    #                     if self.optInlier < inlier_new:
    #                         self.optInlier = inlier_new
    #                         self.optR = R_new
    #                         # Rebuild correspondence at threshold 0.03
    #                         d_R2 = (self.optR @ self._data_d.T).T
    #                         # dots2 = np.einsum('ij,ij->i', d_R2, self._model_d)
    #                         dot_matrix = np.abs(d_R2 @ self._model_d.T)
    #                         dots2 = np.max(dot_matrix, axis=1)
    #                         errs2 = np.where(dots2 > 0,
    #                                         safe_acos_vec(dots2),
    #                                         PI - safe_acos_vec(-dots2))
    #                         best_match_idx = np.argmax(np.abs(dot_matrix), axis=1)
    #                         correspondence = [(i, best_match_idx[i]) for i in range(self.Nd) if errs[i] < 0.03]

    #                     # Prune queue: keep only nodes with ub > optInlier
    #                     queue = [(neg_ub, ctr, n) for neg_ub, ctr, n in queue
    #                             if n.ub > self.optInlier]
    #                     heapq.heapify(queue)

    #                 if ub < self.optInlier:
    #                     continue

    #                 node.ub = ub; node.lb = lb
    #                 push(node)

    #         return correspondence