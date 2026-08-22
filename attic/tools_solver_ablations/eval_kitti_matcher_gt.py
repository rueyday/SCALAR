"""KITTI / submap matcher percent-match-with-GT (P@200). For each gt_corr npz
(q1,q2,r1,r2 endpoints + GT `corr` index pairs), run the matcher forward exactly
as eval_matcher_gt.py (std2 moment-norm), take top-200 predicted pairs, and report
P@200 = fraction that are true GT matches. Also runs solve_sim3_unified for reg.
Usage: eval_kitti_matcher_gt.py <ckpt> <gt_corr_dir> [tag] [--snorm]
"""
import os, sys, glob, numpy as np, torch
sys.path.insert(0, 'tools'); sys.path.insert(0, 'third_party/ScalePluckerNet')
from eval_registration_gt import load_network, segments_to_plucker, rot_err_deg
from lib.sim3_solver import Sim3Solver, solve_sim3_unified
CKPT, DIR = sys.argv[1], sys.argv[2]
TAG = sys.argv[3] if len(sys.argv) > 3 and not sys.argv[3].startswith('--') else os.path.basename(DIR)
SNORM = '--snorm' in sys.argv
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = load_network(CKPT, dev)
def _extent(a1, a2):
    p0 = (np.asarray(a1)+np.asarray(a2))/2; c = np.median(p0, 0)
    return float(np.median(np.linalg.norm(p0-c, axis=1)))+1e-9
rows = []
for f in sorted(glob.glob(os.path.join(DIR, '*.npz'))):
    d = np.load(f); q1, q2, r1, r2 = d['q1'], d['q2'], d['r1'], d['r2']
    corr = np.asarray(d['corr']).astype(int)
    if len(corr) == 0 or len(q1) < 5 or len(r1) < 5:
        continue
    Nq, Nr = len(q1), len(r1)
    if corr[:, 0].max() < Nq and corr[:, 1].max() < Nr:      # (query, ref)
        gt = set(map(tuple, corr))
    else:                                                     # stored (ref, query) -> flip
        gt = set(map(tuple, corr[:, ::-1]))
    gamma = (_extent(r1, r2)/_extent(q1, q2)) if SNORM else 1.0
    solver = Sim3Solver((q1*gamma, q2*gamma), (r1, r2), device=dev)
    p_q = segments_to_plucker(q1*gamma*solver.alpha, q2*gamma*solver.alpha)
    p_r = segments_to_plucker(r1*solver.alpha, r2*solver.alpha)
    std2 = float(p_q[:, :3].std())+1e-6
    nrm = lambda x: np.concatenate([x[:, :3]/std2, x[:, 3:]], 1).astype(np.float32)
    with torch.no_grad():
        pr, _, _ = model(torch.from_numpy(nrm(p_r)[None]).to(dev),
                         torch.from_numpy(nrm(p_q)[None]).to(dev))
    prob = pr[0]; pt = torch.as_tensor(prob); k = min(200, pt.numel())
    _, flat = torch.topk(pt.flatten(), k=k)
    ir = (flat // pt.size(-1)).cpu().numpy(); iq = (flat % pt.size(-1)).cpu().numpy()
    hits = sum((int(a), int(b)) in gt for a, b in zip(iq, ir))
    prec = 100.0*hits/k
    R, t, s = solve_sim3_unified(solver, prob.cpu().numpy()); s = s*gamma
    re = rot_err_deg(R, d['R_gt']); se = abs(s-float(d['s_gt']))/float(d['s_gt'])*100
    ok5 = se < 10 and re < 5
    rows.append((os.path.basename(f)[:-4], prec, se, re, ok5, len(gt)))
    print(f'  {os.path.basename(f)[:-4]:<16} P@{k}={prec:5.1f}%  (n_gt={len(gt):3d})  reg: s={se:6.1f}% R={re:7.2f} {"OK" if ok5 else "  "}', flush=True)
if rows:
    P = np.array([r[1] for r in rows]); ok = sum(r[4] for r in rows)
    print(f'\n[{TAG}] n={len(rows)}  mean P@200={P.mean():.1f}%  median={np.median(P):.1f}%  reg @5={ok}/{len(rows)}')
