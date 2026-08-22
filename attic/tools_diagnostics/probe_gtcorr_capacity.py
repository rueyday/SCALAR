#!/usr/bin/env python3
"""
probe_gtcorr_capacity.py — DIAGNOSTIC ONLY (not a paper result).

Fine-tune the best matcher DIRECTLY on the real 7-Scenes ground-truth
correspondence sets (the benchmark's own answers), overfitting to ask a
single question: is the PluckerNetKnn architecture even CAPABLE of
representing the correct matches for the three matcher-blind pairs
(chess/seq05, stairs/seq02, stairs/seq04, all P@200=0)?

  - If direct supervision on their own GT matches STILL cannot lift their
    P@200 -> architectural ceiling (the network cannot separate the true
    matches from the flipped twins no matter what).
  - If it CAN -> the failure is purely the synthetic->real generalization
    gap, and better/different training data could in principle close it.

Trains on ALL 37 pairs (so it learns real matching, not degenerate
memorization of 3) under the benchmark's exact input normalization, and
reports P@200 on the blind trio + overall.
"""
import glob
import os
import sys

import numpy as np
import torch

sys.path.insert(0, 'tools'); sys.path.insert(0, 'third_party/ScalePluckerNet')
from eval_registration_gt import load_network, segments_to_plucker
from lib.loss import TotalLoss

GTC = 'test_data/7scenes/gt_corr'
DROP = {'stairs_seq05', 'stairs_seq06'}
BLIND = {'chess/seq05', 'stairs/seq02', 'stairs/seq04'}
dev = torch.device('cuda')


def build_pair(npz):
    z = np.load(npz)
    q1, q2, r1, r2 = z['q1'], z['q2'], z['r1'], z['r2']
    corr = z['corr']
    # benchmark normalization: prenorm so ref p0-radius median = 2.5, then
    # moment-whiten by query moment std
    p_r0 = segments_to_plucker(r1, r2)
    p0 = np.cross(p_r0[:, :3], p_r0[:, 3:])
    rad = float(np.median(np.linalg.norm(p0 - np.median(p0, 0), axis=1)))
    alpha = 2.5 / (rad + 1e-9)
    p_q = segments_to_plucker(q1 * alpha, q2 * alpha)
    p_r = segments_to_plucker(r1 * alpha, r2 * alpha)
    std = float(p_q[:, :3].std()) + 1e-6
    nrm = lambda x: np.concatenate([x[:, :3] / std, x[:, 3:]], 1)
    pr_t = torch.tensor(nrm(p_r)[None], dtype=torch.float32, device=dev)
    pq_t = torch.tensor(nrm(p_q)[None], dtype=torch.float32, device=dev)
    C = torch.zeros(1, len(r1), len(q1), device=dev)
    C[0, corr[:, 1], corr[:, 0]] = 1.0            # (ref, query)
    gt_pairs = {(int(a), int(b)) for a, b in corr}   # (query, ref)
    return pr_t, pq_t, C, gt_pairs


def p_at_200(model, pr_t, pq_t, gt_pairs):
    with torch.no_grad():
        prob, _, _ = model(pr_t, pq_t)
    pt = prob[0]
    k = min(200, pt.numel())
    _, flat = torch.topk(pt.flatten(), k)
    ir = (flat // pt.size(-1)).cpu().numpy()
    iq = (flat % pt.size(-1)).cpu().numpy()
    return sum((int(q), int(r)) in gt_pairs
               for q, r in zip(iq, ir)) / k * 100


def main():
    ckpt = (sys.argv[1] if len(sys.argv) > 1 else
            'third_party/ScalePluckerNet/output/synthetic_v7/synthetic_v7/'
            'best_val_checkpoint.pth')
    model = load_network(ckpt, dev)
    model.train()
    for p in model.parameters():
        p.requires_grad_(True)

    pairs = {}
    for f in sorted(glob.glob(os.path.join(GTC, '*.npz'))):
        name = os.path.basename(f)[:-4]
        if name in DROP:
            continue
        pairs[name.replace('_', '/', 1)] = build_pair(f)

    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    loss_fn = TotalLoss().to(dev)
    names = list(pairs)

    def report(ep):
        model.eval()
        blind = {n: p_at_200(model, *pairs[n][:2], pairs[n][3])
                 for n in BLIND}
        allp = np.mean([p_at_200(model, *pairs[n][:2], pairs[n][3])
                        for n in names])
        model.train()
        print(f'  ep{ep:>3}: blind ' +
              '  '.join(f'{n.split("/")[1]}={v:.1f}'
                        for n, v in blind.items()) +
              f'   | mean-all P@200={allp:.1f}', flush=True)

    print(f'capacity probe, ckpt={os.path.basename(ckpt)}, {len(names)} pairs')
    report(0)
    rng = np.random.default_rng(0)
    for ep in range(1, 121):
        opt.zero_grad()
        for n in rng.permutation(names):
            pr_t, pq_t, C, _ = pairs[n]
            prob, _, _ = model(pr_t, pq_t)
            loss = loss_fn(prob, C)
            if not torch.isnan(loss).any():
                (loss / len(names)).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if ep in (2, 5, 10, 20, 40, 70, 120):
            report(ep)


if __name__ == '__main__':
    main()
