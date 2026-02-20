import sys
sys.path.insert(0, '.')

from util import LINE3D
import src.optimizer as optimizer 

import argparse
import os
import numpy as np
from scipy.spatial.transform import Rotation

parser = argparse.ArgumentParser()
parser.add_argument('--data_dir', required=True)
args = parser.parse_args()

model_file = os.path.join(args.data_dir, 'model_0.txt')
data_file  = os.path.join(args.data_dir, 'data_0.txt')

# Load lines
Nm, lModel, d_Model, b_Model = LINE3D.load_lines(model_file)
Nd, lData,  d_Data,  b_Data  = LINE3D.load_lines(data_file)
print(f"Model lines: {Nm},  Data lines: {Nd}")

solver = optimizer.bnb()

# goL2L = reg_module.GoL2L()

# for attr, key in [('x','transMinX'),('y','transMinY'),('z','transMinZ'),('w','transWidth')]:
#     val = config[key]
#     setattr(goL2L.initNodeTrans,    attr, val)
#     setattr(goL2L.initNodeTrans_MC, attr, val)

# goL2L.lModel = lModel;  goL2L.d_Model = d_Model;  goL2L.b_Model = b_Model
# goL2L.lData  = lData;   goL2L.d_Data  = d_Data;   goL2L.b_Data  = b_Data
# goL2L.Nm = Nm;  goL2L.Nd = Nd

# # ── Register ──────────────────────────────────────────────────────────────────
# print("\nRegistering frame 0 -> 1 ...")
# elapsed_ms, inliers = goL2L.Register()

# # ── Results ───────────────────────────────────────────────────────────────────
# R = goL2L.optR
# T = goL2L.optT
# t_out = -(R @ T)
# q = Rotation.from_matrix(R).as_quat()   # (x, y, z, w)

# print(f"\n=== RESULT ===")
# print(f"Inliers  : {inliers} / {Nd}")
# print(f"Time     : {elapsed_ms:.1f} ms")
# print(f"R        :\n{R}")
# print(f"t (world): {t_out}")
# print(f"q (xyzw) : {q}")
# print(f"\nOne-line output: {t_out[0]:.6f} {t_out[1]:.6f} {t_out[2]:.6f} "
#       f"{q[0]:.6f} {q[1]:.6f} {q[2]:.6f} {q[3]:.6f}")