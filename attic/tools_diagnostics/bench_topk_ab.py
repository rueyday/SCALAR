"""
Same-prob A/B of solver configs on the 37-pair 7-Scenes bench. For each pair the
matcher forward pass runs ONCE and every config is solved on that identical prob
matrix, so the comparison is immune to matcher-fwd nondeterminism (critical while
v17 trains on the same GPU). Reports per-config @5deg / @10deg / <15deg tallies +
per-pair rotation for the pairs that move. Run: SIGN_INV=1 python tools/bench_topk_ab.py <ckpt>
"""
import os, sys, glob, time
import numpy as np, torch
sys.path.insert(0, 'tools'); sys.path.insert(0, 'third_party/ScalePluckerNet')
from analyze_real_noise import read_db, load_segments, load_keyframes
from eval_registration_gt import (gt_alignment, compose_gt, load_network,
                                  segments_to_plucker, rot_err_deg)
from lib.sim3_solver import Sim3Solver

CKPT = sys.argv[1]
CONFIGS = {
    'candidates':  dict(),                                          # shipped stage
    'grass_k5':    dict(rot_mode='grass', grass_flip_keep=0.5),     # offer flip rival within 50%
    'grass_k2':    dict(rot_mode='grass', grass_flip_keep=0.2),     # offer almost always
}
VALIDITY_DROP = {'stairs/seq05', 'stairs/seq06'}
dev = torch.device('cpu') if os.environ.get('EVAL_CPU') else torch.device('cuda', 0)
model = load_network(CKPT, dev)

results = {k: [] for k in CONFIGS}          # config -> list[(label, se, re, te)]
for scene in ['chess', 'fire', 'heads', 'office', 'pumpkin', 'redkitchen', 'stairs']:
    sd = f'test_data/7scenes/{scene}'
    rdbs = sorted(glob.glob(os.path.join(sd, '*_rgbd.db')))
    if not rdbs:
        continue
    rgbd_db = read_db(rdbs[0]); rseq = os.path.basename(rdbs[0]).replace('_rgbd.db', '')
    rgbd_al, _ = gt_alignment(rgbd_db, os.path.join(sd, rseq, 'gt_tum.txt'), 0.3)
    if rgbd_al is None:
        continue
    r1, r2 = load_segments(rgbd_db, len_percentile=40); _, r_kf = load_keyframes(rgbd_db)
    for mp in sorted(glob.glob(os.path.join(sd, '*_mono.db'))):
        seq = os.path.basename(mp).replace('_mono.db', ''); label = f'{scene}/{seq}'
        if label in VALIDITY_DROP:
            continue
        mdb = read_db(mp); mal, _ = gt_alignment(mdb, os.path.join(sd, seq, 'gt_tum.txt'), 0.3)
        if mal is None:
            continue
        s_gt, R_gt, t_gt = compose_gt(mal, rgbd_al); t_gt = np.asarray(t_gt).reshape(3)
        q1, q2 = load_segments(mdb, len_percentile=40)
        if len(q1) < 10:
            continue
        if len(q1) > 400:
            k = np.random.default_rng(1).choice(len(q1), 400, replace=False); q1, q2 = q1[k], q2[k]
        _, q_kf = load_keyframes(mdb)
        # matcher fwd ONCE, shared across configs
        solver0 = Sim3Solver((q1, q2), (r1, r2), device=dev, q_traj=q_kf, r_traj=r_kf)
        p_q = segments_to_plucker(q1 * solver0.alpha, q2 * solver0.alpha)
        p_r = segments_to_plucker(r1 * solver0.alpha, r2 * solver0.alpha)
        std2 = float(p_q[:, :3].std()) + 1e-6
        nrm = lambda x: np.concatenate([x[:, :3] / std2, x[:, 3:]], 1).astype(np.float32)
        with torch.no_grad():
            prob, _, _ = model(torch.from_numpy(nrm(p_r)[None]).to(dev),
                               torch.from_numpy(nrm(p_q)[None]).to(dev))
        prob = prob[0]
        for cfg, kw in CONFIGS.items():
            solver = Sim3Solver((q1, q2), (r1, r2), device=dev, q_traj=q_kf, r_traj=r_kf)
            s, R, t, info = solver.register(prob=prob, **kw)
            re = rot_err_deg(R, R_gt); se = abs(s - s_gt) / s_gt * 100
            te = float(np.linalg.norm(t - t_gt))
            results[cfg].append((label, se, re, te))
        base_re = results[next(iter(CONFIGS))][-1][2]
        line = f'{label:<18}'
        for cfg in CONFIGS:
            line += f'  {cfg}={results[cfg][-1][2]:6.1f}'
        # flag pairs that move a lot vs base
        moved = any(abs(results[cfg][-1][2] - base_re) > 20 for cfg in CONFIGS)
        print(line + ('   <== MOVED' if moved else ''), flush=True)

print('\n=== summary (n=%d) ===' % len(results[next(iter(CONFIGS))]))
print(f"{'config':<12} {'@5deg':>7} {'@10deg':>7} {'<15deg':>7} {'medR':>6} {'medS%':>6}")
for cfg in CONFIGS:
    a = np.array([(se, re, te) for _, se, re, te in results[cfg]])
    at5 = int(((a[:, 0] < 10) & (a[:, 1] < 5)).sum())
    at10 = int(((a[:, 0] < 10) & (a[:, 1] < 10)).sum())
    lt15 = int((a[:, 1] < 15).sum())
    print(f'{cfg:<12} {at5:>7} {at10:>7} {lt15:>7} {np.median(a[:,1]):>6.1f} {np.median(a[:,0]):>6.1f}')
