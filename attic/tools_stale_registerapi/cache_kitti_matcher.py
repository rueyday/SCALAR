"""Cache the v19 matcher prob for KITTI 06/07 (+ lines + GT) so the solver can be
tuned without re-running the ~50s/pair matcher forward. Usage: <ckpt> <out.pkl>"""
import os, sys, pickle, numpy as np, torch
sys.path.insert(0, 'tools'); sys.path.insert(0, 'third_party/ScalePluckerNet')
from analyze_real_noise import load_segments, read_db
from eval_registration_gt import load_network, segments_to_plucker
from lib.sim3_solver import Sim3Solver
from eval_kitti_sim3solver import gt_alignment_kitti, BASE
dev = torch.device('cpu'); model = load_network(sys.argv[1], dev); cache = {}
for seq in ['06', '07']:
    qpath = os.path.join(BASE, f'{seq}_camlines.db'); rpath = os.path.join(BASE, 'lidar_lines', f'{seq}_lidarv3.db')
    qdb = read_db(qpath); al, err = gt_alignment_kitti(qdb, seq, max_rmse=15.0)
    s_gt, R_gt, t_gt = al[0], al[1], np.asarray(al[2]).reshape(3)
    q1, q2 = load_segments(qdb, len_percentile=40); r1, r2 = load_segments(read_db(rpath), len_percentile=40)
    if len(q1) > 400:
        k = np.random.default_rng(1).choice(len(q1), 400, replace=False); q1, q2 = q1[k], q2[k]
    solver = Sim3Solver((q1, q2), (r1, r2), device=dev)
    p_q = segments_to_plucker(q1 * solver.alpha, q2 * solver.alpha); p_r = segments_to_plucker(r1 * solver.alpha, r2 * solver.alpha)
    std2 = float(p_q[:, :3].std()) + 1e-6
    nrm = lambda x: np.concatenate([x[:, :3] / std2, x[:, 3:]], 1).astype(np.float32)
    with torch.no_grad():
        prob, _, _ = model(torch.from_numpy(nrm(p_r)[None]).to(dev), torch.from_numpy(nrm(p_q)[None]).to(dev))
    cache[seq] = dict(q1=q1, q2=q2, r1=r1, r2=r2, prob=prob[0].cpu().numpy().astype(np.float32),
                      s_gt=float(s_gt), R_gt=np.asarray(R_gt), t_gt=t_gt)
    print(f'{seq}: prob {prob[0].shape}, s_gt={s_gt:.3f}, q={len(q1)} r={len(r1)}', flush=True)
pickle.dump(cache, open(sys.argv[2], 'wb')); print('cached ->', sys.argv[2])
