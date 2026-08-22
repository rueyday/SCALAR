"""Cache shipped grass rotation (top-1, G(2,4), 2-sign, refit k_r=2) per case so
(t,s) studies skip the slow rotation. Usage: cache_rotations.py <out.pkl> <glob>...
"""
import glob, os, sys, pickle, numpy as np, torch
sys.path.insert(0, 'third_party/ScalePluckerNet')
from lib.sim3_solver import Sim3Solver
os.environ['GRASS_SCORE'] = os.environ.get('GRASS_SCORE', 'g24')
out = sys.argv[1]; cache = {}
for pat in sys.argv[2:]:
    for f in sorted(glob.glob(pat)):
        d = np.load(f); corr = d['corr']
        if len(corr) < 4:
            continue
        s = Sim3Solver((d['q1'], d['q2']), (d['r1'], d['r2']), device=torch.device('cpu'))
        o = s.grass_ransac_rotation(s.p_q[corr[:, 0]].T.astype(float),
                                    s.p_r[corr[:, 1]].T.astype(float),
                                    thresh_deg=16.0, n_modes=12, seed=0)
        cache[f] = o[0][0]
pickle.dump(cache, open(out, 'wb'))
print(f"cached {len(cache)} rotations -> {out}")
