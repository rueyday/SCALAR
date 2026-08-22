"""Cache the matcher prob for KITTI full-map pairs, reading lines + GT
directly from the gt_corr npz (single source of truth built by
build_kitti_gt_corr_v2.py). Pairs with fewer than --min_corr GT
correspondences are excluded as badly constructed (same rule as 7-Scenes).

Usage: cache_kitti_matcher_v2.py <ckpt> <out.pkl> [--query mono_best]
           [--seqs 03,04,05,06,07,10] [--min_corr 50]
"""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, 'tools'); sys.path.insert(0, 'third_party/ScalePluckerNet')
from eval_registration_gt import load_network, segments_to_plucker
from lib.sim3_solver import Sim3Solver

GTC = 'test_data/kitti/gt_corr'

ap = argparse.ArgumentParser()
ap.add_argument('ckpt'); ap.add_argument('out')
ap.add_argument('--query', default='mono_best')
ap.add_argument('--seqs', default='03,04,05,06,07,10')
ap.add_argument('--min_corr', type=int, default=50)
args = ap.parse_args()

import pickle
dev = torch.device('cpu'); model = load_network(args.ckpt, dev); cache = {}
for seq in args.seqs.split(','):
    f = os.path.join(GTC, f'{seq}_{args.query}.npz')
    if not os.path.exists(f):
        print(f'{seq}: no gt_corr npz'); continue
    g = np.load(f)
    if len(g['corr']) < args.min_corr:
        print(f'{seq}: EXCLUDED ({len(g["corr"])} gt corr < {args.min_corr})')
        continue
    q1, q2 = g['q1'].astype(np.float64), g['q2'].astype(np.float64)
    r1, r2 = g['r1'].astype(np.float64), g['r2'].astype(np.float64)
    sub = np.arange(len(q1))
    if len(q1) > 400:
        sub = np.random.default_rng(1).choice(len(q1), 400, replace=False)
        q1, q2 = q1[sub], q2[sub]
    solver = Sim3Solver((q1, q2), (r1, r2), device=dev)
    p_q = segments_to_plucker(q1 * solver.alpha, q2 * solver.alpha)
    p_r = segments_to_plucker(r1 * solver.alpha, r2 * solver.alpha)
    std2 = float(p_q[:, :3].std()) + 1e-6
    nrm = lambda x: np.concatenate([x[:, :3] / std2, x[:, 3:]], 1).astype(np.float32)
    with torch.no_grad():
        prob, _, _ = model(torch.from_numpy(nrm(p_r)[None]).to(dev),
                           torch.from_numpy(nrm(p_q)[None]).to(dev))
    cache[seq] = dict(q1=q1, q2=q2, r1=r1, r2=r2, sub=sub,
                      prob=prob[0].cpu().numpy().astype(np.float32),
                      s_gt=float(g['s_gt']), R_gt=np.asarray(g['R_gt']),
                      t_gt=np.asarray(g['t_gt']).reshape(3))
    print(f'{seq}: prob {tuple(prob[0].shape)}, s_gt={float(g["s_gt"]):.3f}, '
          f'q={len(q1)} r={len(r1)}, gt_corr={len(g["corr"])}', flush=True)
pickle.dump(cache, open(args.out, 'wb'))
print(f'cached {len(cache)} pairs -> {args.out}')
