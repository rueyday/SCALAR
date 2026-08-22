#!/usr/bin/env python3
"""
eval_matcher_gt.py — matcher quality against the precomputed GT
correspondence sets (test_data/7scenes/gt_corr/), plus downstream
registration success with the shipped solver (paper tab:matching).
Ported 2026-08-14 from the removed register() to solve_sim3_unified —
reg-success columns are NOT comparable to pre-port runs.

Per benchmark pair: P@200 = fraction of the matcher's top-200 predicted
(query, ref) pairs that are in the GT set (15 deg / 0.15 m endpoint-free,
many-to-many). Registration success = paper gate (e_s < 10%, e_R < 5 deg).
Uses the exact benchmark protocol (len_pct 40, query subsample 400 rng(1));
GT indices are remapped through the subsample.

Usage: eval_matcher_gt.py <ckpt-path | nn> [tag]
  nn = mutual nearest neighbour in sign-canonicalized, moment-normalized
       Plucker space (the correspondence-free baseline).
"""
import glob
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, 'tools'); sys.path.insert(0, 'third_party/ScalePluckerNet')
from analyze_real_noise import read_db, load_segments
from eval_registration_gt import (gt_alignment, compose_gt, load_network,
                                  segments_to_plucker, rot_err_deg)
from lib.sim3_solver import Sim3Solver, solve_sim3

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GTC = os.path.join(ROOT, 'test_data', '7scenes', 'gt_corr')
VALIDITY_DROP = {'stairs/seq05', 'stairs/seq06'}

ARG = sys.argv[1]
TAG = sys.argv[2] if len(sys.argv) > 2 else os.path.basename(ARG)
dev = torch.device('cpu') if os.environ.get('EVAL_CPU') else torch.device('cuda', 0)
model = None if ARG == 'nn' else load_network(ARG, dev)


# ONE canon definition, shared with training and Sim3Solver.matcher_input()
from lib.sim3_solver import canonicalize_sign as canon   # noqa: E402


def mutual_nn_prob(p_q, p_r):
    """Binary (N_ref, N_qry) matrix of mutual NNs in canonicalized Plucker
    space. p_q/p_r come from Sim3Solver.matcher_input() (already normalized)."""
    fq = canon(p_q)
    fr = canon(p_r)
    tq = torch.as_tensor(fq, dtype=torch.float32, device=dev)
    tr = torch.as_tensor(fr, dtype=torch.float32, device=dev)
    D = torch.cdist(tr, tq)                       # (Nr, Nq)
    nn_q = D.argmin(0)                            # best ref per query
    nn_r = D.argmin(1)                            # best query per ref
    P = torch.zeros_like(D)
    q_idx = torch.arange(len(tq), device=dev)
    mutual = nn_r[nn_q] == q_idx
    # score mutual pairs by inverse distance so topk ranks them
    dvals = D[nn_q[mutual], q_idx[mutual]]
    P[nn_q[mutual], q_idx[mutual]] = 1.0 / (1.0 + dvals)
    return P


rows = []
for scene in ['chess', 'fire', 'heads', 'office', 'pumpkin',
              'redkitchen', 'stairs']:
    sd = f'test_data/7scenes/{scene}'
    rdbs = sorted(glob.glob(os.path.join(sd, '*_rgbd.db')))
    if not rdbs:
        continue
    rgbd_db = read_db(rdbs[0])
    rseq = os.path.basename(rdbs[0]).replace('_rgbd.db', '')
    rgbd_al, _ = gt_alignment(rgbd_db, os.path.join(sd, rseq, 'gt_tum.txt'),
                              0.3)
    if rgbd_al is None:
        continue
    r1, r2 = load_segments(rgbd_db, len_percentile=40)
    for mp in sorted(glob.glob(os.path.join(sd, '*_mono.db'))):
        seq = os.path.basename(mp).replace('_mono.db', '')
        label = f'{scene}/{seq}'
        if label in VALIDITY_DROP:
            continue
        gtf = os.path.join(GTC, f'{scene}_{seq}.npz')
        if not os.path.exists(gtf):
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
        sub = np.arange(len(q1))
        if len(q1) > 400:
            sub = np.random.default_rng(1).choice(len(q1), 400,
                                                  replace=False)
            q1, q2 = q1[sub], q2[sub]
        g = np.load(gtf)
        gt_set = set(map(tuple, g['corr']))       # (full_query_idx, ref_idx)

        solver = Sim3Solver((q1, q2), (r1, r2))
        # canon from the CHECKPOINT; the mutual-NN baseline keeps canon=False
        # because mutual_nn_prob() canonicalizes its own descriptors (applying
        # it here too would shift the whitening std and move baseline numbers).
        p_q, p_r = solver.matcher_input(
            canon=False if model is None else getattr(model, 'canon', True))
        if model is None:
            prob = mutual_nn_prob(p_q, p_r)
        else:
            with torch.no_grad():
                pr, _, _ = model(torch.from_numpy(p_r[None]).to(dev),
                                 torch.from_numpy(p_q[None]).to(dev))
            prob = pr[0]

        pt = torch.as_tensor(prob)
        k = min(200, int((pt > 0).sum())) if model is None \
            else min(200, pt.numel())
        if k == 0:
            print(f'{label:<20} no candidates'); continue
        _, flat = torch.topk(pt.flatten(), k=k)
        ir = (flat // pt.size(-1)).cpu().numpy()
        iq = (flat % pt.size(-1)).cpu().numpy()
        hits = sum((int(sub[a]), int(b)) in gt_set for a, b in zip(iq, ir))
        prec = 100.0 * hits / k

        t0 = time.time()
        prob_np = prob.cpu().numpy() if torch.is_tensor(prob) else np.asarray(prob)
        R, t, s = solve_sim3(solver, prob_np)
        dt = time.time() - t0
        re = rot_err_deg(R, R_gt)
        se = abs(s - s_gt) / s_gt * 100
        ok5 = se < 10 and re < 5
        ok10 = se < 10 and re < 10
        rows.append((label, prec, k, ok5, ok10))
        print(f'{label:<20} P@{k}={prec:5.1f}%  reg: s={se:6.1f}% '
              f'R={re:7.2f}  {"OK " if ok5 else "    "}({dt:.2f}s)',
              flush=True)

a = np.array([(p, o5, o10) for _, p, _, o5, o10 in rows])
print(f'\n[{TAG}] n={len(rows)}  mean P@200={a[:,0].mean():.1f}%  '
      f'median={np.median(a[:,0]):.1f}%  '
      f'reg success @5deg: {int(a[:,1].sum())}/{len(rows)} '
      f'({100*a[:,1].mean():.0f}%)   @10deg: {int(a[:,2].sum())}/{len(rows)}')
