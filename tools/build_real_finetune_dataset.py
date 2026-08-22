#!/usr/bin/env python3
"""
build_real_finetune_dataset.py — real-pair fine-tuning dataset (v23) from the
drift-corrected GT correspondences (test_data/*/gt_corr/*.npz).

Scene-held-out split (eval stays interpretable):
  TRAIN : 7-Scenes chess/fire/office/redkitchen + KITTI mono_best 05,06,10
          + camlines 06
  VALID : 7-Scenes heads/pumpkin/stairs + KITTI mono_best 03,07 + camlines 07

Each source pair is emitted N times with a random Sim(3) scramble of the
query (angle U[0,180] deg, scale LogU[0.5,2] about the query centroid) so
the fine-tune preserves frame-invariance, plus independent query/ref
subsampling (query <=400, ref <=2048; correspondences remapped). Both maps
are pre-scaled by alpha = 1/median ref foot-point radius — exactly the
eval-time preprocessing — and the GT Sim(3) is composed accordingly.

Trainer pkl format: matches (2,K) [ref_idx; query_idx], plucker1 = REF,
plucker2 = QUERY, R_gt/t_gt/s_gt mapping query -> ref.

Usage: build_real_finetune_dataset.py [--n_aug_7s 100] [--n_aug_kitti 200]
           [--n_aug_valid 25] [--name real_ft] [--seed 0]
"""
import argparse
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_BASE = os.path.join(ROOT, 'third_party', 'ScalePluckerNet', 'dataset')

TRAIN_7S = ['chess', 'fire', 'office', 'redkitchen']
VALID_7S = ['heads', 'pumpkin', 'stairs']
TRAIN_KITTI = [('05', 'mono_best'), ('06', 'mono_best'), ('10', 'mono_best'),
               ('06', 'camlines')]
VALID_KITTI = [('03', 'mono_best'), ('07', 'mono_best'), ('07', 'camlines')]


def to_plucker(p1, p2):
    d = p2 - p1
    d = d / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-12)
    m = np.cross((p1 + p2) * 0.5, d)
    return np.concatenate([m, d], 1).astype(np.float32)


def subsample(n, cap, rng):
    if n <= cap:
        return np.arange(n)
    return np.sort(rng.choice(n, cap, replace=False))


def emit(g, n_aug, rng, out):
    """g: npz with q1,q2,r1,r2,s_gt,R_gt,t_gt,corr [query_idx, ref_idx]."""
    q1f, q2f = g['q1'].astype(np.float64), g['q2'].astype(np.float64)
    r1f, r2f = g['r1'].astype(np.float64), g['r2'].astype(np.float64)
    s0, R0 = float(g['s_gt']), np.asarray(g['R_gt'], np.float64)
    t0 = np.asarray(g['t_gt'], np.float64).reshape(3)
    corr = np.asarray(g['corr'], np.int64)
    if len(corr) < 8:
        return 0
    p0r = (r1f + r2f) / 2
    alpha = 1.0 / (np.median(np.linalg.norm(
        p0r - np.median(p0r, 0), axis=1)) + 1e-9)
    q1a, q2a = q1f * alpha, q2f * alpha
    r1a, r2a = r1f * alpha, r2f * alpha
    t0a = t0 * alpha
    n_out = 0
    for _ in range(n_aug):
        qs = subsample(len(q1a), 400, rng)
        rs = subsample(len(r1a), 2048, rng)
        qmap = -np.ones(len(q1a), np.int64); qmap[qs] = np.arange(len(qs))
        rmap = -np.ones(len(r1a), np.int64); rmap[rs] = np.arange(len(rs))
        m_q, m_r = qmap[corr[:, 0]], rmap[corr[:, 1]]
        keep = (m_q >= 0) & (m_r >= 0)
        if keep.sum() < 4:
            continue
        # random Sim(3) scramble of the query
        ax = rng.normal(size=3); ax /= np.linalg.norm(ax) + 1e-12
        ang = np.radians(rng.uniform(0.0, 180.0))
        K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]],
                      [-ax[1], ax[0], 0]])
        Q = np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K
        s_r = float(np.exp(rng.uniform(np.log(0.5), np.log(2.0))))
        q1s, q2s = q1a[qs], q2a[qs]
        c = ((q1s + q2s) / 2).mean(0)
        scr = lambda p: (s_r * (Q @ (p - c).T)).T
        q1o, q2o = scr(q1s), scr(q2s)
        s_n = s0 / s_r
        R_n = R0 @ Q.T
        t_n = s0 * (R0 @ c) + t0a
        out['plucker1'].append(to_plucker(r1a[rs], r2a[rs]))
        out['plucker2'].append(to_plucker(q1o, q2o))
        out['matches'].append(np.stack([m_r[keep], m_q[keep]], 0)
                              .astype(np.int32))
        out['R_gt'].append(R_n.astype(np.float32))
        out['t_gt'].append(t_n.reshape(3, 1).astype(np.float32))
        out['s_gt'].append(np.float32(s_n))
        n_out += 1
    return n_out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n_aug_7s', type=int, default=100)
    ap.add_argument('--n_aug_kitti', type=int, default=200)
    ap.add_argument('--n_aug_valid', type=int, default=25)
    ap.add_argument('--name', default='real_ft')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    for phase, scenes_7s, kitti, n7, nk in [
            ('train', TRAIN_7S, TRAIN_KITTI, args.n_aug_7s, args.n_aug_kitti),
            ('valid', VALID_7S, VALID_KITTI, args.n_aug_valid,
             args.n_aug_valid)]:
        out = {k: [] for k in ['matches', 'plucker1', 'plucker2',
                               'R_gt', 't_gt', 's_gt']}
        n_pairs = 0
        gtc = os.path.join(ROOT, 'test_data', '7scenes', 'gt_corr')
        for f in sorted(os.listdir(gtc)):
            if not f.endswith('.npz'):
                continue
            scene = f.split('_')[0]
            if scene not in scenes_7s:
                continue
            n = emit(np.load(os.path.join(gtc, f)), n7, rng, out)
            if n:
                n_pairs += 1
                print(f'  {phase} 7s/{f}: {n} augments', flush=True)
        gtk = os.path.join(ROOT, 'test_data', 'kitti', 'gt_corr')
        for seq, query in kitti:
            f = os.path.join(gtk, f'{seq}_{query}.npz')
            if not os.path.exists(f):
                continue
            n = emit(np.load(f), nk, rng, out)
            if n:
                n_pairs += 1
                print(f'  {phase} kitti/{seq}_{query}: {n} augments',
                      flush=True)
        d = os.path.join(OUT_BASE, f'{args.name}_{phase}')
        os.makedirs(d, exist_ok=True)
        for k, v in out.items():
            with open(os.path.join(d, f'{k}.pkl'), 'wb') as fh:
                pickle.dump(v, fh, protocol=4)
        print(f'{phase}: {len(out["s_gt"])} samples from {n_pairs} pairs '
              f'-> {d}')


if __name__ == '__main__':
    main()
