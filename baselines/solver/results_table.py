#!/usr/bin/env python3
"""Write evaluation/baselines/RESULTS.md: the baseline set per cell, each method at its best grid config on that cell (strict, then rot<5).
Columns: rot<5 / rot<10 / rot<15 / strict; median / mean of rotation, scale and translation error over all returned estimates and
over the pairs with rotation error < TH (10 deg; failed cases discarded).
    python baselines/solver/results_table.py"""
import glob, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_baselines import METHODS, LABEL, key, OUT
CELLS = ['ScanNet++', 'spires_submap', 'space_cad', 'space_flash_same', 'space_flash_cross']
N = {'ScanNet++': 1129, 'spires_submap': 84, 'space_cad': 156, 'space_flash_same': 157, 'space_flash_cross': 471}
ORDER = ['ours_cell', 'ours', 'ransac', 'teaser_fpfh', 'line_icp_pca']   # point_icp_pca dropped 2026-12-04, kiss_fpfh removed 2026-12-11 (SE(3) only) (Ruey)
TH = 10.0   # "within a reasonable threshold": pairs with rotation error < TH deg; the rest are discarded as failed
mm = lambda x, f='.2f': '-' if len(x) == 0 else f'{np.median(x):{f}} / {np.mean(x):{f}}'
L = [f'# Baseline results (generated {time.strftime("%F %T")} by baselines/solver/results_table.py)', '',
     'Matcher = shipped v124; cells = evaluator defaults (ScanNet++ q3200 cap 3200; Spires q3200; space cap 4000). Each method at its best',
     'config per cell (grid in run_baselines.METHODS; best = most strict, then rot<5). strict = rot<5 & scale err < 10%.',
     'Errors: e_R rotation (deg), e_s = |s/s_gt - 1| (%), e_t = |t - t_gt| (reference units: m on ScanNet++ / Spires). Each cell "median / mean".',
     '"all" = every RETURNED estimate (a non-returned / invalid estimate -- nothing, non-finite, s <= 0 -- is counted in "returned", not averaged);',
     f'"succ" = only pairs with e_R < {TH:g} deg (failed cases discarded), n_succ = their count. Per pair the median-rotation seed (ours 5 seeds, RANSAC 3).',
     'Ours = solve_sim3 old shipped defaults; Ours (per-cell) = registration.CELL_PRESET (evaluator default since 2026-11-17).',
     'RANSAC = PlueckerNet RANSAC (hemisphere d_x > 0, 2-line samples, SVD rotation, 6D L2 inliers, refit) + Bartoli Sim(3) (t, s) solve;',
     'a negative-scale output is scored as (|s|, R, -t) (= the pose when the sampled partners are sign-flipped; algorithm untouched).', '']
for cell in CELLS:
    L += [f'## {cell} (n = {N[cell]})', '',
          '| method | config | done | returned | rot<5 | rot<10 | rot<15 | strict | e_R all | e_s % all | e_t all | n_succ | e_R succ | e_s % succ | e_t succ |',
          '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for m in ORDER:
        per = [json.load(open(f)) for f in glob.glob(f'{OUT}/runs/{m}/{cell}/*.json')]
        if not per:
            L.append(f'| {LABEL[m]} | not run |' + ' |' * 13); continue
        best = None
        for cfg in METHODS[m]:
            k = key(cfg); rows = [r[k] for r in per if k in r]
            if len(rows) < len(per): continue
            A = np.array([[r['eR'], r['es'], r['dt']] for r in rows])
            sc = (int(((A[:, 0] < 5) & (A[:, 1] < 10)).sum()), int((A[:, 0] < 5).sum()))
            if best is None or sc > best[0]: best = (sc, k, A)
        if best is None:
            L.append(f'| {LABEL[m]} | incomplete | {len(per)}/{N[cell]} |' + ' |' * 12); continue
        sc, k, A = best
        ret = A[:, 1] < 1e8; S = ret & (A[:, 0] < TH); R_ = A[ret]
        L.append(f'| {LABEL[m]} | {k} | {len(A)}/{N[cell]} | {ret.sum()} | {(A[:, 0] < 5).sum()} | {(A[:, 0] < 10).sum()} | {(A[:, 0] < 15).sum()} | {sc[0]} | '
                 f'{mm(R_[:, 0], ".1f")} | {mm(R_[:, 1], ".1f")} | {mm(R_[:, 2], ".3g")} | {S.sum()} | {mm(A[S, 0])} | {mm(A[S, 1])} | {mm(A[S, 2], ".3g")} |')
    L.append('')
open(f'{OUT}/RESULTS.md', 'w').write('\n'.join(L)); print('\n'.join(L))
