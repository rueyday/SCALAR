"""
Probe the beam-refined candidates (via Sim3Solver._capture hook) to measure the
near-flip ambiguity: for target stairs03 + controls, print each refined pose's
rotation error vs GT, its line-verification score, and its trajectory score.
Confirms the correct pose is in the beam, the line-score margin, and whether the
trajectory witness cleanly separates truth from flip. Run: SIGN_INV=1 python tools/probe_flip_beam.py <ckpt>
"""
import os, sys, glob
import numpy as np, torch
sys.path.insert(0, 'tools'); sys.path.insert(0, 'third_party/ScalePluckerNet')
from analyze_real_noise import read_db, load_segments, load_keyframes
from eval_registration_gt import (gt_alignment, compose_gt, load_network,
                                  segments_to_plucker, rot_err_deg)
from lib.sim3_solver import Sim3Solver

CKPT = sys.argv[1]
TARGETS = ['stairs/seq03', 'stairs/seq04', 'office/seq06', 'redkitchen/seq12',
           'chess/seq05', 'stairs/seq02']
dev = torch.device('cpu') if os.environ.get('EVAL_CPU') else torch.device('cuda', 0)
model = load_network(CKPT, dev)

# preload references per scene
for label in TARGETS:
    scene, seq = label.split('/')
    sd = f'test_data/7scenes/{scene}'
    rgbd_db = read_db(sorted(glob.glob(f'{sd}/*_rgbd.db'))[0])
    rseq = os.path.basename(sorted(glob.glob(f'{sd}/*_rgbd.db'))[0]).replace('_rgbd.db', '')
    rgbd_al, _ = gt_alignment(rgbd_db, os.path.join(sd, rseq, 'gt_tum.txt'), 0.3)
    r1, r2 = load_segments(rgbd_db, len_percentile=40); _, r_kf = load_keyframes(rgbd_db)
    mdb = read_db(f'{sd}/{seq}_mono.db')
    mal, _ = gt_alignment(mdb, os.path.join(sd, seq, 'gt_tum.txt'), 0.3)
    s_gt, R_gt, t_gt = compose_gt(mal, rgbd_al)
    q1, q2 = load_segments(mdb, len_percentile=40)
    if len(q1) > 400:
        k = np.random.default_rng(1).choice(len(q1), 400, replace=False); q1, q2 = q1[k], q2[k]
    _, q_kf = load_keyframes(mdb)
    solver = Sim3Solver((q1, q2), (r1, r2), device=dev, q_traj=q_kf, r_traj=r_kf)
    p_q = segments_to_plucker(q1 * solver.alpha, q2 * solver.alpha)
    p_r = segments_to_plucker(r1 * solver.alpha, r2 * solver.alpha)
    std2 = float(p_q[:, :3].std()) + 1e-6
    nrm = lambda x: np.concatenate([x[:, :3] / std2, x[:, 3:]], 1).astype(np.float32)
    with torch.no_grad():
        prob, _, _ = model(torch.from_numpy(nrm(p_r)[None]).to(dev),
                           torch.from_numpy(nrm(p_q)[None]).to(dev))
    solver._capture = True
    s, R, t, info = solver.register(prob=prob[0])
    print(f"\n{label}  (picked e_R={rot_err_deg(R, R_gt):.1f}, s0={solver.s0:.2f}, s_gt={s_gt:.2f})")
    print(f"  {'rank':>4} {'e_R':>7} {'line_score':>11} {'traj_score':>11}")
    for i, (Rr, tr, sr, ls, ts) in enumerate(solver._cap_refined):
        tag = '  <-truth' if rot_err_deg(Rr, R_gt) < 15 else ('  <-FLIP' if rot_err_deg(Rr, R_gt) > 120 else '')
        print(f"  {i:>4} {rot_err_deg(Rr, R_gt):>7.1f} {ls:>11.3f} {ts:>11.3f}{tag}")
