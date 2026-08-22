"""
Diagnose WHY the matcher is blind on the failed pairs, to decide whether
regenerating training data can help. For each GT correspondence (q_i -> r_j):
  * matcher RANK of the true partner r_j within query q_i's row (of N_ref);
  * matcher PROB of the true pair vs the row max (is the true pair's score
    absolutely low, or just out-competed?);
  * ALIAS COUNT = # ref lines with direction within ang_deg of r_j AND |moment|
    within mom_frac of r_j (structural look-alikes that compete for q_i).
Two regimes, opposite data fixes:
  ALIASING  (true partner buried under many aliases, but its prob is not tiny)
            -> need harder position-discrimination training (collision-like).
  MISMATCH  (true pair prob is absolutely tiny / rank ~ random, few aliases)
            -> descriptor domain gap; regenerate to match real line statistics.
Run: SIGN_INV=1 python tools/diagnose_matcher_blind.py <ckpt>
"""
import sys, glob, os
import numpy as np, torch
sys.path.insert(0, 'tools'); sys.path.insert(0, 'third_party/ScalePluckerNet')
from analyze_real_noise import read_db, load_segments
from eval_registration_gt import load_network, segments_to_plucker
from lib.sim3_solver import Sim3Solver
dev = torch.device('cuda')


def unit(v):
    return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-12)


def analyze(dq, mq, dr, mr, corr, prob, ang_deg=12.0, mom_frac=0.25):
    """prob: (N_ref, N_qry). corr: (K,2) = (query_idx, ref_idx)."""
    W = prob.shape[1]
    ranks, prob_ratio, alias = [], [], []
    dr_u = unit(dr); mr_n = np.linalg.norm(mr, axis=1)
    cosang = float(np.cos(np.deg2rad(ang_deg)))
    for a, b in corr:
        a, b = int(a), int(b)
        col = prob[:, a]                                  # scores of all ref for query a
        r = int((col > col[b]).sum())                     # rank of true partner (0=best)
        ranks.append(r)
        prob_ratio.append(float(col[b] / (col.max() + 1e-12)))
        # structural aliases of ref line b among all ref lines
        d_ok = np.abs(dr_u @ dr_u[b]) > cosang
        m_ok = np.abs(mr_n - mr_n[b]) < mom_frac * (mr_n[b] + 1e-9)
        alias.append(int((d_ok & m_ok).sum()))
    return np.array(ranks), np.array(prob_ratio), np.array(alias)


def load_pair(kind, label):
    if kind == '7s':
        scene, seq = label.split('/')
        sd = f'test_data/7scenes/{scene}'
        r1, r2 = load_segments(read_db(sorted(glob.glob(f'{sd}/*_rgbd.db'))[0]), len_percentile=40)
        q1, q2 = load_segments(read_db(f'{sd}/{seq}_mono.db'), len_percentile=40)
        z = np.load(f'test_data/7scenes/gt_corr/{scene}_{seq}.npz')
        corr = z['corr']
    else:  # kitti
        z = np.load(f'test_data/kitti/gt_corr/{label}_mono_best.npz')
        q1, q2, r1, r2, corr = z['q1'], z['q2'], z['r1'], z['r2'], z['corr']
    return q1, q2, r1, r2, corr


model = load_network(sys.argv[1], dev)
CASES = [('7s', 'chess/seq05'), ('7s', 'stairs/seq02'), ('7s', 'stairs/seq04'),
         ('kitti', '05')]
print(f"{'case':16s}{'nGT':>5}{'rank<10':>8}{'rank<50':>8}{'medRank':>8}"
      f"{'medProbRatio':>13}{'medAlias':>9}{'Nref':>6}")
for kind, label in CASES:
    q1, q2, r1, r2, corr = load_pair(kind, label)
    if len(q1) > 400:
        k = np.random.default_rng(1).choice(len(q1), 400, replace=False)
        pos = {int(v): i for i, v in enumerate(k)}
        corr = np.array([[pos[int(a)], int(b)] for a, b in corr if int(a) in pos])
        q1, q2 = q1[k], q2[k]
    if len(corr) == 0:
        print(f'{label:16s}  no surviving corr'); continue
    s = Sim3Solver((q1, q2), (r1, r2), device='cuda')
    pq = segments_to_plucker(q1 * s.alpha, q2 * s.alpha); pr = segments_to_plucker(r1 * s.alpha, r2 * s.alpha)
    sd_ = float(pq[:, :3].std()) + 1e-6
    nrm = lambda x: np.concatenate([x[:, :3] / sd_, x[:, 3:]], 1).astype(np.float32)
    with torch.no_grad():
        prob, _, _ = model(torch.from_numpy(nrm(pr)[None]).to(dev), torch.from_numpy(nrm(pq)[None]).to(dev))
    prob = prob[0].cpu().numpy()
    ranks, pr_ratio, alias = analyze(pr[:, 3:], pr[:, :3], pr[:, 3:], pr[:, :3], corr, prob)
    print(f'{label:16s}{len(corr):>5}{100*(ranks<10).mean():>7.0f}%{100*(ranks<50).mean():>7.0f}%'
          f'{np.median(ranks):>8.0f}{np.median(pr_ratio):>13.3f}{np.median(alias):>9.0f}{r1.shape[0]:>6}')
