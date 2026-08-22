"""(t,s)-only eval on a CACHED rotation. Variants via TS_METHOD:
  global : global LS (t,s) on direction-inliers under R          (baseline)
  pcm    : PCM-filter the correspondences, then global LS on the kept set
Also reports the PCM pairwise-distance scale estimate (_pcm_s_med) as e_s(pcm).
TS_GATE deg (default 16), PCM_KEEP frac (default 0.5). GPU-free.
Usage: eval_ts_cached.py <cache.pkl> <glob> <label>
"""
import glob, os, sys, pickle, numpy as np, torch
sys.path.insert(0, 'third_party/ScalePluckerNet')
from lib.sim3_solver import Sim3Solver, solve_translation_scale, solve_ts_irls
CACHE = pickle.load(open(sys.argv[1], 'rb'))
pat, label = sys.argv[2], sys.argv[3]
method = os.environ.get('TS_METHOD', 'global')
gate = np.cos(np.deg2rad(float(os.environ.get('TS_GATE', '16'))))
keepf = float(os.environ.get('PCM_KEEP', '0.5'))
def rerr(R, Rg):
    return float(np.degrees(np.arccos(np.clip((np.trace(R @ Rg.T) - 1) / 2, -1, 1))))
eR, eT, eS, eSpcm = [], [], [], []
for f in sorted(glob.glob(pat)):
    if f not in CACHE:
        continue
    d = np.load(f); corr = d['corr']
    R_gt, s_gt, t_gt = d['R_gt'], float(d['s_gt']), d['t_gt'].reshape(3)
    R = CACHE[f]
    solver = Sim3Solver((d['q1'], d['q2']), (d['r1'], d['r2']), device=torch.device('cpu'))
    plq = solver.p_q[corr[:, 0]].T.astype(float)
    plr = solver.p_r[corr[:, 1]].T.astype(float)
    eR.append(rerr(R, R_gt))
    dcos = np.abs(((R @ plq[3:]) * plr[3:]).sum(0))
    I = dcos > gate
    if method == 'pcm':
        solver.s_lo, solver.s_hi = solver._s_lo0, solver._s_hi0
        keep = solver.pcm_filter(plq, plr, keep_frac=keepf, min_keep=20)
        eSpcm.append(abs(solver._pcm_s_med - s_gt) / s_gt * 100)   # pairwise-dist scale
        I = keep
    if I.sum() < 3:
        eT.append(999.); eS.append(999.); continue
    t, s = solve_translation_scale(plq[:, I], plr[:, I], R)
    t = np.asarray(t).reshape(3) / solver.alpha
    eT.append(float(np.linalg.norm(t - t_gt)))
    eS.append(abs(s - s_gt) / s_gt * 100)
eR, eT, eS = map(np.array, (eR, eT, eS)); n = len(eR)
extra = f"  med e_s(pcm-dist)={np.median(eSpcm):5.1f}%" if eSpcm else ""
print(f"{label:<14} {method:<7} n={n}  med e_R={np.median(eR):5.2f}  "
      f"<5={int((eR<5).sum()):>3}/{n}  med e_t={np.median(eT):7.3f}m  "
      f"med e_s={np.median(eS):5.1f}%{extra}")
