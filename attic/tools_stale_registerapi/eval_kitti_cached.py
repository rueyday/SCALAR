"""Tune the KITTI solver on cached v19 matcher prob (no matcher re-run).
Usage: eval_kitti_cached.py <cache.pkl> [kw=val ...]  e.g. bound_scale=True verify=perp"""
import sys, ast, time, pickle, numpy as np, torch
sys.path.insert(0, 'third_party/ScalePluckerNet')
from lib.sim3_solver import Sim3Solver
def rot_err(R, Rg): return float(np.degrees(np.arccos(np.clip((np.trace(R@Rg.T)-1)/2, -1, 1))))
cache = pickle.load(open(sys.argv[1], 'rb'))
kw = {}
for a in sys.argv[2:]:
    k, v = a.split('=', 1)
    try: kw[k] = ast.literal_eval(v)
    except Exception: kw[k] = v
print(f"register kwargs: {kw}")
for seq, d in cache.items():
    solver = Sim3Solver((d['q1'], d['q2']), (d['r1'], d['r2']), device=torch.device('cpu'))
    t0 = time.time()
    s, R, t, info = solver.register(prob=torch.from_numpy(d['prob']), **kw)
    dt = time.time() - t0
    if s is None: print(f"  {seq}: FAILED"); continue
    se = abs(s - d['s_gt'])/d['s_gt']*100; re = rot_err(R, d['R_gt']); te = float(np.linalg.norm(np.asarray(t)-d['t_gt']))
    ok = "PASS" if (se < 10 and re < 5) else "fail"
    print(f"  {seq}: s_err={se:6.1f}%  rot={re:6.2f}  t={te:7.2f}m  s0={info['s0']:.3f}  [{ok}]  ({dt:.0f}s)")
