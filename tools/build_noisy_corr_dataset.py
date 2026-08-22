"""Build fixed X%-inlier correspondence test sets from real GT correspondences:
for each pair x seed, take N true GT matches + the right number of random
outliers, save the mixed correspondences + inlier mask + GT pose. Reproducible,
GPU-free; lets solver studies load fixed sets instead of regenerating.
Generalized 2026-08-16 from the fixed 20%/7-Scenes script (same core loop and
seeding — --dataset 7scenes --inlier 0.20 reproduces the original sets).

Usage:
  build_noisy_corr_dataset.py --dataset 7scenes      --inlier 0.10
  build_noisy_corr_dataset.py --dataset kitti        --inlier 0.10
  build_noisy_corr_dataset.py --dataset kitti_submap --inlier 0.10
"""
import argparse
import glob
import os

import numpy as np

DATASETS = {
    '7scenes':      ('test_data/7scenes/gt_corr/*.npz',
                     'test_data/7scenes/noisy_corr_{pct}'),
    'kitti':        ('test_data/kitti/gt_corr/*_camlines.npz',
                     'test_data/kitti/noisy_corr_{pct}'),
    'kitti_mono':   ('test_data/kitti/gt_corr/*_mono_best.npz',
                     'test_data/kitti/mono_noisy_corr_{pct}'),
    'kitti_submap': ('test_data/kitti/submap_gt_corr/*_Q*.npz',
                     'test_data/kitti/submap_noisy_corr_{pct}'),
}

ap = argparse.ArgumentParser()
ap.add_argument('--dataset', required=True, choices=sorted(DATASETS))
ap.add_argument('--inlier', type=float, default=0.20)
ap.add_argument('--seeds', type=int, default=5)
ap.add_argument('--n_true', type=int, default=40, help='cap on true matches per case')
ap.add_argument('--out', default=None)
args = ap.parse_args()

INL = args.inlier
pat, out_tpl = DATASETS[args.dataset]
OUT = args.out or out_tpl.format(pct=int(round(INL * 100)))
os.makedirs(OUT, exist_ok=True)
files = sorted(glob.glob(pat)); n_written = 0
for f in files:
    d = np.load(f); q1, q2, r1, r2 = d['q1'], d['q2'], d['r1'], d['r2']
    R_gt, s_gt, t_gt, corr = d['R_gt'], float(d['s_gt']), d['t_gt'], d['corr']
    lab = os.path.basename(f).replace('.npz', '')
    nq, nr = len(q1), len(r1)
    n_true = min(args.n_true, len(corr))
    n_out = int(round(n_true * (1 - INL) / INL))
    if n_true < 8:
        continue
    for seed in range(args.seeds):
        rng = np.random.default_rng(seed)
        ti = corr[rng.choice(len(corr), n_true, replace=False)]
        tset = set(map(tuple, ti)); outs = []
        while len(outs) < n_out:
            a, b = int(rng.integers(0, nq)), int(rng.integers(0, nr))
            if (a, b) not in tset: outs.append((a, b))
        mix = np.vstack([ti, np.array(outs)])
        inl = np.zeros(len(mix), bool); inl[:n_true] = True
        perm = rng.permutation(len(mix)); mix = mix[perm]; inl = inl[perm]  # shuffle
        np.savez(os.path.join(OUT, f'{lab}_s{seed}.npz'),
                 q1=q1, q2=q2, r1=r1, r2=r2, R_gt=R_gt, s_gt=s_gt, t_gt=t_gt,
                 corr=mix, inlier=inl, inlier_frac=INL, n_true=n_true, n_out=n_out)
        n_written += 1
print(f"wrote {n_written} cases ({len(files)} pairs x {args.seeds} seeds) to {OUT}/")
print(f"  each: {INL:.0%} inlier (n_true<={args.n_true} + outliers), shuffled, with GT pose")
