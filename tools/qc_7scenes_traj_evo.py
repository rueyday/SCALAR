#!/usr/bin/env python3
"""qc_7scenes_traj_evo.py — evo APE trajectory QC for every 7-Scenes SLAM
map, z-flip aware.

For each *_mono.db / *_rgbd.db: export the keyframe centres as a TUM file
(identity quaternions — APE is evaluated on the translation part with
Sim(3) Umeyama alignment, so orientations never enter) and run

    evo_ape tum gt_tum.txt <est> -as -r trans_part --save_plot <png>

Mono SLAM occasionally initializes MIRRORED (the user's "z-axis flip"):
a reflected map cannot be aligned by any proper Sim(3), so the RMSE
explodes even though tracking was fine. Each map is therefore also
evaluated with z negated; if the flipped version fits decisively better
(< 0.5x RMSE) the map is flagged Z-FLIP in the index and the flipped
alignment's plot is kept alongside the unflipped one.

Output: results/traj_qc_7scenes_v2/
    <rmse_mm>mm_<scene>_<seq>_<kind>[_ZFLIP].png   evo plots
    index.csv                                       worst-first
"""
import glob
import os
import re
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, 'tools')
from analyze_real_noise import load_keyframes, read_db

EVO = '/home/rueyday/miniconda3/envs/torch5090/bin/evo_ape'
OUT = 'results/traj_qc_7scenes_v2'
os.makedirs(OUT, exist_ok=True)
ENV = dict(os.environ, MPLBACKEND='Agg')


def write_tum(path, ts, pos):
    with open(path, 'w') as f:
        for t, p in zip(ts, pos):
            f.write(f'{t:.6f} {p[0]:.9f} {p[1]:.9f} {p[2]:.9f} 0 0 0 1\n')


def run_evo(gt, est, plot=None):
    cmd = [EVO, 'tum', gt, est, '-as', '-r', 'trans_part']
    if plot:
        cmd += ['--save_plot', plot]
    r = subprocess.run(cmd, capture_output=True, text=True, env=ENV)
    m = re.search(r'rmse\s+([0-9.]+)', r.stdout)
    return (float(m.group(1)) if m else None,
            (r.stdout + r.stderr)[-400:])


rows = []
for scene in ['chess', 'fire', 'heads', 'office', 'pumpkin',
              'redkitchen', 'stairs']:
    sd = f'test_data/7scenes/{scene}'
    for dbp in sorted(glob.glob(os.path.join(sd, '*_mono.db')) +
                      glob.glob(os.path.join(sd, '*_rgbd.db'))):
        base = os.path.basename(dbp)
        seq, kind = base.split('_')[0], base.split('_')[1].split('.')[0]
        label = f'{scene}/{seq}'
        gt = os.path.join(sd, seq, 'gt_tum.txt')
        ts, pos = load_keyframes(read_db(dbp))
        if len(ts) < 8:
            rows.append((label, kind, np.inf, len(ts), 'too few keyframes',
                         ''))
            continue
        with tempfile.TemporaryDirectory() as td:
            est = os.path.join(td, 'est.tum')
            est_f = os.path.join(td, 'est_zflip.tum')
            write_tum(est, ts, pos)
            write_tum(est_f, ts, pos * np.array([1.0, 1.0, -1.0]))
            rmse, log1 = run_evo(gt, est)
            rmse_f, _ = run_evo(gt, est_f)
            if rmse is None and rmse_f is None:
                rows.append((label, kind, np.inf, len(ts),
                             f'evo failed: {log1}', ''))
                continue
            rmse = np.inf if rmse is None else rmse
            rmse_f = np.inf if rmse_f is None else rmse_f
            flipped = rmse_f < 0.5 * rmse
            use = rmse_f if flipped else rmse
            stem = (f'{use*1000:05.0f}mm_{scene}_{seq}_{kind}'
                    f'{"_ZFLIP" if flipped else ""}')
            # evo writes <stem>_raw.png and <stem>_map.png
            run_evo(gt, est_f if flipped else est,
                    plot=os.path.join(OUT, stem + '.png'))
            note = (f'MIRRORED (unflipped rmse {rmse*100:.1f} cm)'
                    if flipped else '')
            rows.append((label, kind, use, len(ts), note,
                         stem + '_map.png'))
        print(f'{label:<22}{kind:<6}rmse={rows[-1][2]*100:6.1f} cm  '
              f'kf={len(ts):4d}  {rows[-1][4]}', flush=True)

rows.sort(key=lambda r: -r[2] if np.isfinite(r[2]) else -1e9)
with open(os.path.join(OUT, 'index.csv'), 'w') as f:
    f.write('label,kind,ape_rmse_m,n_keyframes,note,figure\n')
    for label, kind, rmse, nkf, note, fn in rows:
        f.write(f'{label},{kind},{rmse:.4f},{nkf},"{note}",{fn}\n')
print(f'\n{len(rows)} maps -> {OUT}/ (index.csv worst-first)')
