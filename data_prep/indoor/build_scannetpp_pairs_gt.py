#!/usr/bin/env python3
"""build_scannetpp_pairs_gt.py -- the ScanNet++ cell, included by GT POSE validity only (Ruey 2026-11-01).

    python data_prep/indoor/build_scannetpp_pairs_gt.py [--procs 8]   -> evaluation/pairs_gt/scannetpp/<scene>.npz

Why: the old 809-pair cell was screened on the MAP (alignment-vs-null ratio > 2 and >= 12 GT correspondences,
validate_splp_maps.py), i.e. on whether a correspondence-based method could possibly work -- a selection on the
outcome.  Now a scene is in when its GT transformation is valid, judged from poses alone:
  * the SLAM map has >= 10 keyframes matched (50 ms) to ScanNet++ iPhone `aligned_pose`s  (align_to_gt succeeds),
  * keyframe ORIENTATIONS agree with GT after the fitted rotation: median residual <= MAX_ROT_RES deg,
  * keyframe CENTRES agree after the fitted Sim(3): median error <= MAX_ATE_REL x GT trajectory extent.
A map whose trajectory fits no single Sim(3) (scale drift, broken tracking) has no meaningful GT and is out.
Lines and correspondences play no part; GT correspondences are still stored (qi, ri) for the oracle tools.

Maps: the first of MAP_DIRS whose GT pose is valid (the stock maps of 28 scenes were empty -- SLAM lost tracking right after
initialising; re-run 2026-11-01 with tolerant initialisers and at 30 fps).
Layout = pairs_cap4000_all (every raw segment; the evaluator caps): q1 q2 r1 r2 s_gt R_gt t_gt qi ri perp usable,
plus map, ate, ate_rel, rot_res_med, n_kf.  Funnel (2026-11-01): 1018 downloaded -> 956 with a laser mesh -> 952 SLAM
maps -> 919 valid with the stock maps; 948 with the tolerant / 30 fps retries (799 of the old 809 byte-identical,
the other 10 had invalid GT).  8 scenes fail under every config (see the funnel jsonl).
"""
import argparse, glob, json, os, sys
from multiprocessing import Pool
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from validate_splp_maps import read_db, align_to_gt, load_gt
import sys
import os
sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), d) for d in ('data_prep/common',)]   # repo layout 2026-11-06
from space_common import apply, gt_corr

R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MAPS = f'{R}/evaluation/mono_maps'
# FIXED fallback order, judged by GT-pose validity only: stock 15 fps maps, then the tolerant-initialiser configs, then
# 30 fps (stride 2, frames re-extracted to ext4 and deleted after mapping) where fast handheld motion lost tracking at 15 fps.
MAP_DIRS = ['SPLP', 'SPLP_redo_base', 'SPLP_easyinit', 'SPLP_redo_easyinit', 'SPLP_lowtex',
            'SPLP_tune_easyinit_s2', 'SPLP_tune_lowtex_s2']
OUT = f'{R}/evaluation/pairs_gt/scannetpp'
SEQ = '/mnt/crucial/scannetpp_seq'
MAX_ROT_RES, MAX_ATE_REL, PERP = 10.0, 0.10, 0.15


def validate(db, gtp):
    """-> (status, fields): the GT Sim(3) of one SLAM map and its pose-only validity."""
    M, ts, C, Rwc = read_db(db, with_rot=True)
    if not len(ts):
        return 'no SLAM map', {}
    al = align_to_gt(ts, C, gtp, Rwc=Rwc)
    if al is None:
        return 'not aligned (<10 keyframes matched)', {}
    s, Rm, t, ate, _ = al
    gts, gpos, gR = load_gt(gtp)
    i = np.clip(np.searchsorted(gts, ts), 1, len(gts) - 1)
    i = np.where(np.abs(gts[i - 1] - ts) <= np.abs(gts[i] - ts), i - 1, i)
    ok = np.abs(gts[i] - ts) < 0.05
    res = [np.degrees(np.arccos(np.clip((np.trace((Rm @ A).T @ B) - 1) / 2, -1, 1))) for A, B in zip(Rwc[ok], gR[i[ok]])]
    rot_res = float(np.median(res))
    ate_rel = ate / max(float(np.linalg.norm(gpos.max(0) - gpos.min(0))), 1e-9)
    f = dict(M=M, ts=ts, s=s, Rm=Rm, t=t, ate=ate, rot_res_med=rot_res, ate_rel=ate_rel)
    if rot_res > MAX_ROT_RES or ate_rel > MAX_ATE_REL:
        return 'invalid GT (trajectory fits no single Sim(3))', f
    if len(M) == 0:
        return 'map has no lines', f
    return 'ok', f


def build(sc):
    rec = dict(scene=sc)
    ref, gtp = f'{R}/evaluation/lidar_maps_scannetpp/{sc}__crease.npz', f'{SEQ}/{sc}/gt_tum.txt'
    status, tried = 'no SLAM map', []
    for d in MAP_DIRS:                                       # first map with a VALID GT pose wins
        db = f'{MAPS}/{d}/scannetpp/{sc}.db'
        if not os.path.exists(db):
            continue
        status, f = validate(db, gtp)
        tried.append(f'{d}: {status}')
        if status == 'ok':
            break
    rec.update(tried=tried)
    if status != 'ok':
        return dict(rec, status=status)
    M, ts, s, Rm, t, ate, rot_res, ate_rel = (f[k] for k in ('M', 'ts', 's', 'Rm', 't', 'ate', 'rot_res_med', 'ate_rel'))
    rec.update(map=d, rot_res_med=rot_res, ate_rel=ate_rel, n_lines=len(M))
    L = np.load(ref)['lines'].astype(float)
    M = M.astype(float)
    Mt = apply(M, s, Rm, t)
    qs, rs = [], []
    for k in range(0, len(Mt), 1000):                       # blocked: identical to one call, bounded memory
        q, r = gt_corr(Mt[k:k + 1000], L, perp=PERP)
        qs.append(q + k); rs.append(r)
    qi, ri = np.concatenate(qs).astype(int), np.concatenate(rs).astype(int)
    np.savez_compressed(f'{OUT}/{sc}.npz', q1=M[:, :3], q2=M[:, 3:6], r1=L[:, :3], r2=L[:, 3:6], s_gt=s, R_gt=Rm,
                        t_gt=t, qi=qi, ri=ri, perp=PERP, usable=True, map=d, ate=ate, ate_rel=ate_rel,
                        rot_res_med=rot_res, n_kf=len(ts))
    return dict(rec, status='ok', gt_corr=len(qi))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--procs', type=int, default=8)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    scenes = sorted(os.path.basename(f).split('__')[0] for f in glob.glob(f'{R}/evaluation/lidar_maps_scannetpp/*__crease.npz'))
    with Pool(a.procs) as p:
        recs = p.map(build, scenes, chunksize=4)
    with open(f'{OUT}/../scannetpp_funnel.jsonl', 'w') as f:
        for r in recs:
            f.write(json.dumps(r) + '\n')
    from collections import Counter
    print(f'{len(scenes)} scenes with a laser reference:', dict(Counter(r['status'] for r in recs)))


if __name__ == '__main__':
    main()
