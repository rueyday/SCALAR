#!/usr/bin/env python3
"""qc_7scenes_trajectories.py — evo-style trajectory QC figures for every
7-Scenes SLAM map (37 mono + 7 RGBD reference maps).

For each map: Umeyama-Sim(3)-align the SLAM keyframe centres onto gt_tum.txt
(same procedure as gt_alignment in eval_registration_gt.py, but with NO rmse
cutoff) and plot GT vs aligned keyframes, coloured by per-keyframe APE.

Output: results/traj_qc_7scenes/<rmse_mm>mm_<scene>_<seq>_<kind>.png
        results/traj_qc_7scenes/index.csv   (sorted worst-first)

Purpose: the user wants to filter benchmark pairs by trajectory accuracy but
verify the "bad" ones qualitatively first.
"""
import glob
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, 'tools')
from analyze_real_noise import (load_gt_tum, load_keyframes, read_db,
                                umeyama_sim3)

OUT = 'results/traj_qc_7scenes'
os.makedirs(OUT, exist_ok=True)


def align(db, gt_path):
    """gt_alignment without the max_rmse gate; returns per-kf errors too."""
    kf_ts, kf_c = load_keyframes(db)
    if len(kf_ts) < 8:
        return None, f'only {len(kf_ts)} keyframes'
    gt_ts, gt_p = load_gt_tum(gt_path)
    idx = np.searchsorted(gt_ts, kf_ts).clip(0, len(gt_ts) - 1)
    idx_lo = (idx - 1).clip(0)
    pick = np.where(np.abs(gt_ts[idx_lo] - kf_ts)
                    < np.abs(gt_ts[idx] - kf_ts), idx_lo, idx)
    ok = np.abs(gt_ts[pick] - kf_ts) < 0.02
    if ok.sum() < 8:
        return None, f'only {ok.sum()} timestamp matches'
    s, R, t = umeyama_sim3(kf_c[ok], gt_p[pick][ok])
    aligned = (s * (R @ kf_c[ok].T)).T + t
    gtm = gt_p[pick][ok]
    ape = np.linalg.norm(aligned - gtm, axis=1)
    return dict(aligned=aligned, gt_matched=gtm, gt_full=gt_p, ape=ape,
                rmse=float(np.sqrt((ape ** 2).mean())), n_kf=int(ok.sum()),
                n_kf_total=len(kf_ts)), None


def plot_map(label, kind, res, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, (i, j, name) in zip(axes, [(0, 2, 'x-z (top-down)'),
                                       (0, 1, 'x-y')]):
        ax.plot(res['gt_full'][:, i], res['gt_full'][:, j], '-',
                color='0.75', lw=1, label='GT (all frames)', zorder=1)
        sc = ax.scatter(res['aligned'][:, i], res['aligned'][:, j],
                        c=res['ape'], cmap='turbo', s=14, zorder=3,
                        label='SLAM keyframes (Sim3-aligned)')
        for a, g in zip(res['aligned'][::5], res['gt_matched'][::5]):
            ax.plot([a[i], g[i]], [a[j], g[j]], '-', color='r', lw=0.4,
                    alpha=0.4, zorder=2)
        ax.set_title(name)
        ax.set_aspect('equal')
        ax.legend(fontsize=7, loc='best')
    fig.colorbar(sc, ax=axes, label='APE (m)', shrink=0.85)
    fig.suptitle(f'{label} [{kind}]   align RMSE {res["rmse"]*100:.1f} cm   '
                 f'median APE {np.median(res["ape"])*100:.1f} cm   '
                 f'{res["n_kf"]}/{res["n_kf_total"]} keyframes matched')
    fig.savefig(path, dpi=110, bbox_inches='tight')
    plt.close(fig)


rows = []
for scene in ['chess', 'fire', 'heads', 'office', 'pumpkin',
              'redkitchen', 'stairs']:
    sd = f'test_data/7scenes/{scene}'
    for dbp in sorted(glob.glob(os.path.join(sd, '*_mono.db')) +
                      glob.glob(os.path.join(sd, '*_rgbd.db'))):
        base = os.path.basename(dbp)
        seq = base.split('_')[0]
        kind = 'mono' if base.endswith('_mono.db') else 'rgbd'
        gt = os.path.join(sd, seq, 'gt_tum.txt')
        res, err = align(read_db(dbp), gt)
        label = f'{scene}/{seq}'
        if res is None:
            print(f'{label:<22}{kind:<6}ALIGN FAILED: {err}')
            rows.append((label, kind, np.inf, 0, err))
            continue
        fn = f'{res["rmse"]*1000:05.0f}mm_{scene}_{seq}_{kind}.png'
        plot_map(label, kind, res, os.path.join(OUT, fn))
        rows.append((label, kind, res['rmse'], res['n_kf'], fn))
        print(f'{label:<22}{kind:<6}rmse={res["rmse"]*100:6.1f} cm  '
              f'kf={res["n_kf"]:4d}  -> {fn}')

rows.sort(key=lambda r: -r[2] if np.isfinite(r[2]) else -1e9)
with open(os.path.join(OUT, 'index.csv'), 'w') as f:
    f.write('label,kind,align_rmse_m,n_keyframes,figure\n')
    for label, kind, rmse, nkf, fn in rows:
        f.write(f'{label},{kind},{rmse:.4f},{nkf},{fn}\n')
print(f'\n{len(rows)} maps -> {OUT}/ (index.csv sorted worst-first)')
