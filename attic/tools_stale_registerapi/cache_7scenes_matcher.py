"""Cache v19 matcher prob for all 7-Scenes mono->rgbd pairs (+ lines + GT).
Usage: cache_7scenes_matcher.py <ckpt> <out.pkl>"""
import os, sys, glob, pickle, numpy as np, torch
sys.path.insert(0, 'tools'); sys.path.insert(0, 'third_party/ScalePluckerNet')
from analyze_real_noise import read_db, load_segments, load_keyframes
from eval_registration_gt import gt_alignment, compose_gt, load_network, segments_to_plucker
from lib.sim3_solver import Sim3Solver
DROP = {'stairs/seq05', 'stairs/seq06'}
dev = torch.device('cpu'); model = load_network(sys.argv[1], dev); cache = {}
for scene in ['chess', 'fire', 'heads', 'office', 'pumpkin', 'redkitchen', 'stairs']:
    sd = f'test_data/7scenes/{scene}'; rdbs = sorted(glob.glob(os.path.join(sd, '*_rgbd.db')))
    if not rdbs:
        continue
    rgbd = read_db(rdbs[0]); rseq = os.path.basename(rdbs[0]).replace('_rgbd.db', '')
    ral, _ = gt_alignment(rgbd, os.path.join(sd, rseq, 'gt_tum.txt'), 0.3)
    if ral is None:
        continue
    r1, r2 = load_segments(rgbd, len_percentile=40)
    for mp in sorted(glob.glob(os.path.join(sd, '*_mono.db'))):
        seq = os.path.basename(mp).replace('_mono.db', ''); lab = f'{scene}/{seq}'
        if lab in DROP:
            continue
        mdb = read_db(mp); mal, _ = gt_alignment(mdb, os.path.join(sd, seq, 'gt_tum.txt'), 0.3)
        if mal is None:
            continue
        s_gt, R_gt, t_gt = compose_gt(mal, ral); t_gt = np.asarray(t_gt).reshape(3)
        q1, q2 = load_segments(mdb, len_percentile=40)
        if len(q1) < 10:
            continue
        if len(q1) > 400:
            k = np.random.default_rng(1).choice(len(q1), 400, replace=False); q1, q2 = q1[k], q2[k]
        solver = Sim3Solver((q1, q2), (r1, r2), device=dev)
        p_q = segments_to_plucker(q1 * solver.alpha, q2 * solver.alpha)
        p_r = segments_to_plucker(r1 * solver.alpha, r2 * solver.alpha)
        std2 = float(p_q[:, :3].std()) + 1e-6
        nrm = lambda x: np.concatenate([x[:, :3] / std2, x[:, 3:]], 1).astype(np.float32)
        with torch.no_grad():
            prob, _, _ = model(torch.from_numpy(nrm(p_r)[None]).to(dev),
                               torch.from_numpy(nrm(p_q)[None]).to(dev))
        cache[lab] = dict(q1=q1, q2=q2, r1=r1, r2=r2, prob=prob[0].cpu().numpy().astype(np.float32),
                          s_gt=float(s_gt), R_gt=np.asarray(R_gt), t_gt=t_gt)
        print(f'{lab}: prob {tuple(prob[0].shape)}', flush=True)
pickle.dump(cache, open(sys.argv[2], 'wb'))
print(f'cached {len(cache)} pairs -> {sys.argv[2]}')
