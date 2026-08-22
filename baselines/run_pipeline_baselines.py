"""Run the Sim(3) estimator baselines on the 7-Scenes benchmark, all consuming
the SAME ScalePluckerNet correspondences as our estimator (isolates the solver).
Records e_s / e_R / e_t / success AND compute time per method.

Usage: python baselines/run_pipeline_baselines.py <ckpt> [methods]
  methods (comma-sep): bartoli,lineicp,pointumeyama,pointteaser  (default all avail)

Mirrors tools/bench_sim3_solver.py setup (Sim3Solver prenorm + model prob).
Success = e_s < 10% and e_R < 5deg (paper protocol).
"""
import glob, os, sys, time, numpy as np, torch
sys.path.insert(0, 'tools'); sys.path.insert(0, 'third_party/ScalePluckerNet')
sys.path.insert(0, 'baselines')
from analyze_real_noise import read_db, load_segments, load_keyframes
from eval_registration_gt import (gt_alignment, compose_gt, load_network,
                                  segments_to_plucker, rot_err_deg)
from lib.sim3_solver import Sim3Solver
from solvers import (bartoli_sim3_ransac, line_icp_sim3, point_reduction_sim3)

CKPT = sys.argv[1]
METHODS = (sys.argv[2].split(',') if len(sys.argv) > 2
           else ['bartoli', 'lineicp', 'pointumeyama', 'pointteaser'])
TOPK = 200
VALIDITY_DROP = {'stairs/seq05', 'stairs/seq06'}
dev = torch.device('cpu') if os.environ.get('EVAL_CPU') else torch.device('cuda', 0)
model = load_network(CKPT, dev)

rows = {m: [] for m in METHODS}
times = {m: [] for m in METHODS}

for scene in ['chess', 'fire', 'heads', 'office', 'pumpkin', 'redkitchen', 'stairs']:
    sd = f'test_data/7scenes/{scene}'
    rdbs = sorted(glob.glob(os.path.join(sd, '*_rgbd.db')))
    if not rdbs:
        continue
    rgbd_db = read_db(rdbs[0])
    rseq = os.path.basename(rdbs[0]).replace('_rgbd.db', '')
    rgbd_al, _ = gt_alignment(rgbd_db, os.path.join(sd, rseq, 'gt_tum.txt'), 0.3)
    if rgbd_al is None:
        continue
    r1, r2 = load_segments(rgbd_db, len_percentile=40)
    mid_r = (r1 + r2) * 0.5
    p_metric_raw = segments_to_plucker(r1, r2)
    for mp in sorted(glob.glob(os.path.join(sd, '*_mono.db'))):
        seq = os.path.basename(mp).replace('_mono.db', '')
        label = f'{scene}/{seq}'
        if label in VALIDITY_DROP:
            continue
        mdb = read_db(mp)
        mal, _ = gt_alignment(mdb, os.path.join(sd, seq, 'gt_tum.txt'), 0.3)
        if mal is None:
            continue
        s_gt, R_gt, t_gt = compose_gt(mal, rgbd_al)
        t_gt = np.asarray(t_gt).reshape(3)
        q1, q2 = load_segments(mdb, len_percentile=40)
        if len(q1) < 10:
            continue
        if len(q1) > 400:
            k = np.random.default_rng(1).choice(len(q1), 400, replace=False)
            q1, q2 = q1[k], q2[k]
        mid_q = (q1 + q2) * 0.5
        solver = Sim3Solver((q1, q2), (r1, r2), device=dev)
        p_q = segments_to_plucker(q1 * solver.alpha, q2 * solver.alpha)
        p_r = segments_to_plucker(r1 * solver.alpha, r2 * solver.alpha)
        std2 = float(p_q[:, :3].std()) + 1e-6
        nrm = lambda x: np.concatenate([x[:, :3] / std2, x[:, 3:]], 1).astype(np.float32)
        with torch.no_grad():
            prob, _, _ = model(torch.from_numpy(nrm(p_r)[None]).to(dev),
                               torch.from_numpy(nrm(p_q)[None]).to(dev))
        P = prob[0].detach().cpu().numpy()             # (n_r, n_q)
        nq = P.shape[1]
        k = min(TOPK, P.size)
        flat = np.argpartition(P.ravel(), -k)[-k:]
        i_ref, i_qry = flat // nq, flat % nq
        # RAW (unnormalized) Plücker for the correspondences the solvers use
        plq_raw = segments_to_plucker(q1, q2)[i_qry].T   # (6, K)
        plr_raw = segments_to_plucker(r1, r2)[i_ref].T
        cmq, cmr = mid_q[i_qry], mid_r[i_ref]            # corresponding midpoints

        def record(m, s, R, t):
            se = abs(s - s_gt) / s_gt * 100
            re = rot_err_deg(R, R_gt)
            te = float(np.linalg.norm(np.asarray(t).reshape(3) - t_gt))
            rows[m].append((label, se, re, te))

        for m in METHODS:
            t0 = time.time()
            try:
                if m == 'bartoli':
                    s, R, t, _ = bartoli_sim3_ransac(plq_raw, plr_raw)
                elif m == 'lineicp':
                    # local ICP over FULL maps, geometric init (no matcher)
                    s, R, t = line_icp_sim3(segments_to_plucker(q1, q2).T,
                                            segments_to_plucker(r1, r2).T,
                                            mid_q, mid_r)
                elif m == 'pointumeyama':
                    s, R, t, _ = point_reduction_sim3(cmq, cmr, method='umeyama')
                elif m == 'pointteaser':
                    s, R, t, _ = point_reduction_sim3(cmq, cmr, method='teaser')
                else:
                    continue
                times[m].append(time.time() - t0)
                record(m, s, R, t)
            except Exception as e:
                print(f'  {label} {m} FAILED: {e}', flush=True)
        print(f'{label:<18} ' + '  '.join(
            f'{m}={rows[m][-1][2]:6.1f}deg/{rows[m][-1][1]:5.1f}%'
            for m in METHODS if rows[m] and rows[m][-1][0] == label), flush=True)

print(f'\n=== estimator baselines, n=37 (same corr, {os.path.basename(CKPT)}) ===')
print(f'{"method":<16} {"med e_s%":>9} {"med e_R":>8} {"med e_t":>8} '
      f'{"succ@5/10":>10} {"time(s)":>8}')
for m in METHODS:
    if not rows[m]:
        print(f'{m:<16} (no results)'); continue
    a = np.array([(x, y, z) for _, x, y, z in rows[m]])
    succ = int(((a[:, 0] < 10) & (a[:, 1] < 5)).sum())
    print(f'{m:<16} {np.median(a[:,0]):9.1f} {np.median(a[:,1]):8.2f} '
          f'{np.median(a[:,2]):8.3f} {succ:>7}/{len(a)} '
          f'{np.mean(times[m]):8.3f}')
