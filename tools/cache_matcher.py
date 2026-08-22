"""Cache the matcher prob matrix (+ lines + GT) for a benchmark, so solver
evals are deterministic and never re-run the GPU-numerics-sensitive matcher
forward. Consolidates cache_7scenes_matcher.py / cache_kitti_matcher.py /
cache_kitti_matcher_v2.py (2026-08-14; originals in attic/tools_stale_registerapi/).
Protocol identical to the originals: len_percentile=40, query subsample 400
with rng(1), moment whitening by query-moment std — now taken straight from
Sim3Solver.matcher_input() so the matcher and the solver share ONE
normalization (caches still store RAW endpoints).

Usage:
  cache_matcher.py <ckpt> <out.pkl> --dataset 7scenes
  cache_matcher.py <ckpt> <out.pkl> --dataset kitti      # 06/07 camlines vs lidarv3
  cache_matcher.py <ckpt> <out.pkl> --dataset kitti_v2 \
      [--query mono_best] [--seqs 03,04,05,06,07,10] [--min_corr 50]
"""
import argparse
import glob
import os
import pickle
import sys

import numpy as np
import torch

sys.path.insert(0, 'tools'); sys.path.insert(0, 'third_party/ScalePluckerNet')
from eval_registration_gt import load_network
from lib.sim3_solver import Sim3Solver


def subsample(q1, q2, cap=400):
    sub = np.arange(len(q1))
    if len(q1) > cap:
        sub = np.random.default_rng(1).choice(len(q1), cap, replace=False)
        q1, q2 = q1[sub], q2[sub]
    return q1, q2, sub


def matcher_prob(model, dev, solver):
    # The network consumes the SOLVER's own normalized lines (alpha + moment
    # whitening) — one normalization, computed once, no second scaling here.
    # canon comes from the CHECKPOINT (load_network sets model.canon), never
    # guessed: canon-trained weights and sign_inv weights need opposite inputs.
    p_q, p_r = solver.matcher_input(canon=getattr(model, 'canon', True))
    with torch.no_grad():
        prob, r, c = model(torch.from_numpy(p_r[None]).to(dev),
                           torch.from_numpy(p_q[None]).to(dev))
    # r/c = the model's per-line matchability marginals (rows=ref, cols=query).
    # Kept for diagnostics ONLY. prob*r*c re-ranking was tested 2026-08-19 and
    # REJECTED (7S 23->21 @5, mono 2->1): the failure mode is PAIR-level
    # aliasing (pairings of individually-matchable lines) which per-LINE
    # matchability is structurally blind to — do not re-adopt as a ranking fix.
    return (prob[0].cpu().numpy().astype(np.float32),
            r[0].cpu().numpy().astype(np.float32),
            c[0].cpu().numpy().astype(np.float32))


def pairs_7scenes(args):
    from analyze_real_noise import read_db, load_segments
    from eval_registration_gt import gt_alignment, compose_gt
    drop = {'stairs/seq05', 'stairs/seq06'}
    for scene in ['chess', 'fire', 'heads', 'office', 'pumpkin', 'redkitchen', 'stairs']:
        sd = f'test_data/7scenes/{scene}'
        rdbs = sorted(glob.glob(os.path.join(sd, '*_rgbd.db')))
        if not rdbs:
            continue
        rgbd = read_db(rdbs[0])
        rseq = os.path.basename(rdbs[0]).replace('_rgbd.db', '')
        ral, _ = gt_alignment(rgbd, os.path.join(sd, rseq, 'gt_tum.txt'), 0.3)
        if ral is None:
            continue
        r1, r2 = load_segments(rgbd, len_percentile=40)
        for mp in sorted(glob.glob(os.path.join(sd, '*_mono.db'))):
            seq = os.path.basename(mp).replace('_mono.db', '')
            lab = f'{scene}/{seq}'
            if lab in drop:
                continue
            mdb = read_db(mp)
            mal, _ = gt_alignment(mdb, os.path.join(sd, seq, 'gt_tum.txt'), 0.3)
            if mal is None:
                continue
            s_gt, R_gt, t_gt = compose_gt(mal, ral)
            q1, q2 = load_segments(mdb, len_percentile=40)
            if len(q1) < 10:
                continue
            q1, q2, _ = subsample(q1, q2)
            yield lab, q1, q2, r1, r2, float(s_gt), np.asarray(R_gt), \
                np.asarray(t_gt).reshape(3), {}


def pairs_kitti(args):
    from analyze_real_noise import load_segments, read_db
    from eval_kitti_sim3solver import gt_alignment_kitti, BASE
    for seq in ['06', '07']:
        qdb = read_db(os.path.join(BASE, f'{seq}_camlines.db'))
        rdb = read_db(os.path.join(BASE, 'lidar_lines', f'{seq}_lidarv3.db'))
        al, _ = gt_alignment_kitti(qdb, seq, max_rmse=15.0)
        s_gt, R_gt, t_gt = al[0], al[1], np.asarray(al[2]).reshape(3)
        q1, q2 = load_segments(qdb, len_percentile=40)
        r1, r2 = load_segments(rdb, len_percentile=40)
        q1, q2, _ = subsample(q1, q2)
        yield seq, q1, q2, r1, r2, float(s_gt), np.asarray(R_gt), t_gt, {}


def pairs_kitti_v2(args):
    gtc = 'test_data/kitti/gt_corr'
    for seq in args.seqs.split(','):
        f = os.path.join(gtc, f'{seq}_{args.query}.npz')
        if not os.path.exists(f):
            print(f'{seq}: no gt_corr npz'); continue
        g = np.load(f)
        if len(g['corr']) < args.min_corr:
            print(f'{seq}: EXCLUDED ({len(g["corr"])} gt corr < {args.min_corr})')
            continue
        q1, q2 = g['q1'].astype(np.float64), g['q2'].astype(np.float64)
        r1, r2 = g['r1'].astype(np.float64), g['r2'].astype(np.float64)
        q1, q2, sub = subsample(q1, q2)
        yield seq, q1, q2, r1, r2, float(g['s_gt']), np.asarray(g['R_gt']), \
            np.asarray(g['t_gt']).reshape(3), dict(sub=sub)


def pairs_kitti_submap(args):
    """14 kept submap quarters (test_data/kitti/submap_gt_corr, same npz schema
    as kitti_v2). True scales 8.6-42x: eval with PRENORM_S0=1."""
    gtc = 'test_data/kitti/submap_gt_corr'
    for f in sorted(glob.glob(os.path.join(gtc, '*_Q*.npz'))):
        g = np.load(f)
        lab = os.path.basename(f).replace('.npz', '')
        q1, q2 = g['q1'].astype(np.float64), g['q2'].astype(np.float64)
        r1, r2 = g['r1'].astype(np.float64), g['r2'].astype(np.float64)
        q1, q2, sub = subsample(q1, q2)
        yield lab, q1, q2, r1, r2, float(g['s_gt']), np.asarray(g['R_gt']), \
            np.asarray(g['t_gt']).reshape(3), dict(sub=sub)


PAIRS = dict({'7scenes': pairs_7scenes, 'kitti': pairs_kitti,
              'kitti_v2': pairs_kitti_v2, 'kitti_submap': pairs_kitti_submap})

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('ckpt'); ap.add_argument('out')
    ap.add_argument('--dataset', required=True, choices=sorted(PAIRS))
    ap.add_argument('--query', default='mono_best')       # kitti_v2 only
    ap.add_argument('--seqs', default='03,04,05,06,07,10')  # kitti_v2 only
    ap.add_argument('--min_corr', type=int, default=50)   # kitti_v2 only
    args = ap.parse_args()

    dev = torch.device('cpu')
    model = load_network(args.ckpt, dev)
    cache = {}
    for lab, q1, q2, r1, r2, s_gt, R_gt, t_gt, extra in PAIRS[args.dataset](args):
        solver = Sim3Solver((q1, q2), (r1, r2))
        prob, mr, mc = matcher_prob(model, dev, solver)
        cache[lab] = dict(q1=q1, q2=q2, r1=r1, r2=r2, prob=prob,
                          match_r=mr, match_c=mc,
                          s_gt=s_gt, R_gt=R_gt, t_gt=t_gt, **extra)
        print(f'{lab}: prob {prob.shape}, s_gt={s_gt:.3f}, '
              f'q={len(q1)} r={len(r1)}', flush=True)
    pickle.dump(cache, open(args.out, 'wb'))
    print(f'cached {len(cache)} pairs -> {args.out}')
