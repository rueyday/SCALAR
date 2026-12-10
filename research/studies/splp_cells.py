#!/usr/bin/env python3
"""splp_cells.py -- the three evaluation cells, loaded from the SELECTED
Structure-PLP-SLAM maps.

One loader shared by the benchmark and the matcher cache, so a cell is defined
in exactly one place. Each cell yields
    (cell, pair_id, M(query lines n,6), L(reference lines m,6), s_gt, R_gt, t_gt)
with the Sim(3) taken from the map's OWN keyframe poses against GT -- there is
no separate trajectory file to drift out of sync with the map.
"""
import glob, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import sys
import os
sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), d) for d in ('data_prep/indoor',)]   # repo layout 2026-11-06
from validate_splp_maps import read_db, align_to_gt

R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MAPS = os.environ.get('SPLP_MAPS', f'{R}/evaluation/mono_maps/SPLP')

SPEC = {
    'scannetpp': dict(ref=lambda n: f'{R}/evaluation/lidar_maps_scannetpp/{n}__crease.npz',
                      gt=lambda n: f'/mnt/crucial/scannetpp_seq/{n}/gt_tum.txt', tau=4.0),
    'nclt': dict(ref=lambda n: f'{R}/evaluation/lidar_maps_nclt/{n}__loam.npz',
                 gt=lambda n: f'/mnt/crucial/nclt_seq/{n}/gt_tum.txt', tau=4.0),
}


def longest(X, cap):
    if len(X) <= cap:
        return X
    ln = np.linalg.norm(X[:, 3:6] - X[:, :3], axis=1)
    return X[np.argsort(-ln)[:cap]]


def splp_pairs(which='all', cap=1500, seed=1):
    rng = np.random.default_rng(seed)
    for cell, cfg in SPEC.items():
        if which not in ('all', cell):
            continue
        for db in sorted(glob.glob(f'{MAPS}/{cell}/*.db')):
            nm = os.path.basename(db)[:-3]
            ref, gt = cfg['ref'](nm), cfg['gt'](nm)
            if not (os.path.exists(ref) and os.path.exists(gt)):
                continue
            M, ts, C, Rwc = read_db(db, with_rot=True)
            if len(M) < 20:
                continue
            al = align_to_gt(ts, C, gt, Rwc=Rwc)
            if al is None:
                continue
            s, Rm, t, ate, _ = al
            L = np.load(ref)['lines']
            if len(L) < 8:
                continue
            # SUBSAMPLE BY LENGTH, NEVER RANDOMLY. Every NCLT LOAM reference is
            # 1958-6865 lines against a 1500 cap, so a random draw discarded up
            # to 78% of the reference AND most of its GT correspondences
            # (span0 146 -> 33), which is a large part of why that cell read 0%
            # for every checkpoint. Keeping the longest lines is both
            # deterministic and the protocol already used everywhere else
            # (len_percentile=40 -- long lines are the repeatable ones).
            M = longest(M, cap)
            L = longest(L, cap)
            yield f'{cell} mono->LiDAR', nm, M, L, float(s), np.asarray(Rm), \
                np.asarray(t).reshape(3), cfg['tau']
