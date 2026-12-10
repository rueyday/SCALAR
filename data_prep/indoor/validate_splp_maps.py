#!/usr/bin/env python3
"""validate_splp_maps.py -- is a Structure-PLP-SLAM line map good enough to use?

WHY THIS EXISTS: a SLAM front-end can win a TRAJECTORY bake-off and still emit a
useless MAP. PL-SLAM did exactly that (best ATE of three candidates, but its
native line map is 67% zero-length, and the triangulated replacement gave 0-3
true correspondences against the LiDAR reference and 0.0% matcher P@200).
Trajectory metrics cannot see that, so every mono map is screened HERE, on the
map, before it is allowed into a benchmark.

Four numbers per sequence, none of them circular:
  ATE    Umeyama-aligned keyframe-centre error against GT  (front-end sanity)
  align  median |perpendicular distance| from a GT-transformed query line to its
         nearest reference line
  null   the SAME statistic after rotating the GT pose by a random rotation
  ratio  null / align  -- >1 means the map genuinely agrees with the reference
         at the GT pose and not merely because both clouds fill the same room.
  corr   count of same-infinite-line GT correspondences (the quantity a matcher
         can possibly recover) and its share of the query lines (q-ovl).

A map is USABLE when ATE is small, ratio > MIN_RATIO and corr >= MIN_CORR.
"""
import argparse, glob, os, sys, warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'baselines'))
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
warnings.filterwarnings('ignore')
import numpy as np
import msgpack
import sys
import os
sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), d) for d in ('data_prep/common',)]   # repo layout 2026-11-06
from space_common import gt_corr, umeyama_sim3  # noqa: E402

R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MIN_RATIO, MIN_CORR, MIN_LINES = 2.0, 12, 20


def quat_to_R(q):
    """OpenVSLAM msgpack rot_cw quaternion [x, y, z, w] -> R."""
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def read_db(path, min_len=0.05, with_rot=False):
    """-> (segments (n,6), keyframe timestamps, keyframe centres[, rotations])."""
    with open(path, 'rb') as f:
        d = msgpack.unpack(f, raw=False, strict_map_key=False)
    P = np.array([v['pos_w'] for v in d.get('landmarks_line', {}).values()], float)
    if len(P):
        P = P[np.linalg.norm(P[:, 3:6] - P[:, :3], axis=1) > min_len]
    kfs = sorted(d['keyframes'].values(), key=lambda k: k['ts'])
    ts = np.array([k['ts'] for k in kfs], float)
    Rcw = [quat_to_R(k['rot_cw']) for k in kfs]
    C = np.array([-Rc.T @ np.asarray(k['trans_cw'], float) for Rc, k in zip(Rcw, kfs)])
    if with_rot:
        return P, ts, C, np.array([Rc.T for Rc in Rcw])
    return P, ts, C


def load_gt(path):
    """-> (timestamps, positions, rotations). TUM: t tx ty tz qx qy qz qw."""
    a = np.loadtxt(path, comments='#')
    Rs = np.array([quat_to_R(q) for q in a[:, 4:8]]) if a.shape[1] >= 8 else None
    return a[:, 0], a[:, 1:4], Rs


def _rot_procrustes(Ra, Rb):
    """The single rotation taking Ra -> Rb, chordal L2 mean on SO(3)."""
    M = np.zeros((3, 3))
    for A, B in zip(Ra, Rb):
        M += B @ A.T
    U, _, Vt = np.linalg.svd(M)
    D = np.eye(3)
    D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    return U @ D @ Vt


def align_to_gt(ts, C, gt_path, tol=0.05, Rwc=None, rot_aware=True):
    """Sim(3) taking SLAM world -> metric world, from GT POSES ONLY.

    ROTATION-AWARE BY DEFAULT (2026-09-10). Umeyama on keyframe CENTRES alone
    discards the camera ORIENTATIONS, which are independent ground truth and
    constrain rotation far better than a short, often near-planar centre track.
    That matters because this Sim(3) is the benchmark's GT, so any error in it
    is charged to the methods. MEASURED on the 29 ScanNet++ scenes, disagreement
    with a Sim(3) refitted on the line correspondences (i.e. what the MAP says):
        centres-only   rot med 3.09 deg, p90 8.32, 116 correspondences
        rotation-aware rot med 2.21 deg, p90 5.93, 127 correspondences
    against a 5 deg success threshold -- so centres-only put a large part of the
    error budget into GT noise. The remaining ~2 deg is an irreducible GT floor
    and must be quoted as such: for a MONOCULAR map there is no non-trajectory
    ground truth, since the map's frame is defined only by its own poses, and
    fitting to the reference map instead would be circular.
    `rot_aware=False` restores the pre-2026-09-10 behaviour.
    """
    g = load_gt(gt_path)
    gts, gtp, gtR = g if len(g) == 3 else (g[0], g[1], None)
    if len(ts) < 10 or len(gts) < 10:
        return None
    i = np.clip(np.searchsorted(gts, ts), 1, len(gts) - 1)
    i = np.where(np.abs(gts[i - 1] - ts) <= np.abs(gts[i] - ts), i - 1, i)
    ok = np.abs(gts[i] - ts) < tol
    if ok.sum() < 10:
        return None
    A, B = C[ok], gtp[i[ok]]
    if rot_aware and Rwc is not None and gtR is not None:
        Rm = _rot_procrustes(Rwc[ok], gtR[i[ok]])
        Aa = (Rm @ A.T).T
        s = float(np.sqrt(((B - B.mean(0)) ** 2).sum()
                          / max(((Aa - Aa.mean(0)) ** 2).sum(), 1e-12)))
        t = B.mean(0) - s * Aa.mean(0)
    else:
        s, Rm, t = umeyama_sim3(A, B)
    ate = float(np.median(np.linalg.norm((s * (Rm @ A.T).T + t) - B, axis=1)))
    return s, Rm, t, ate, int(ok.sum())


def nn_perp(Q, L):
    """Median distance from each query endpoint-pair to the nearest ref line."""
    c = L[:, :3]; dl = L[:, 3:6] - L[:, :3]
    dq = dl / (np.linalg.norm(dl, axis=1, keepdims=True) + 1e-9)
    out = []
    for a, b in ((Q[:, :3], Q[:, 3:6]),):
        pa = np.linalg.norm(np.cross(a[:, None, :] - c[None], dq[None]), axis=2)
        pb = np.linalg.norm(np.cross(b[:, None, :] - c[None], dq[None]), axis=2)
        out.append(np.maximum(pa, pb).min(1))
    return float(np.median(out[0]))


def rand_rot(rng):
    A = rng.normal(size=(3, 3)); U, _, Vt = np.linalg.svd(A); Rm = U @ Vt
    return Rm * np.sign(np.linalg.det(Rm))


def apply(Q, s, Rm, t):
    return np.hstack([s * (Rm @ Q[:, :3].T).T + t, s * (Rm @ Q[:, 3:6].T).T + t])


def evaluate(db, ref, gt, perp=0.15, nnull=8, seed=0):
    P, ts, C, Rwc = read_db(db, with_rot=True)
    if len(P) < MIN_LINES:
        return dict(status='too few lines', lines=len(P))
    al = align_to_gt(ts, C, gt, Rwc=Rwc)
    if al is None:
        return dict(status='no GT overlap', lines=len(P))
    s, Rm, t, ate, nkf = al
    L = np.load(ref)['lines']
    Qt = apply(P, s, Rm, t)
    align = nn_perp(Qt, L)
    rng = np.random.default_rng(seed)
    ctr = Qt[:, :3].mean(0)
    null = float(np.median([nn_perp(
        np.hstack([(rand_rot(rng) @ (Qt[:, :3] - ctr).T).T + ctr,
                   (rand_rot(rng) @ (Qt[:, 3:6] - ctr).T).T + ctr]), L) for _ in range(nnull)]))
    qi, _ = gt_corr(Qt, L, perp=perp)
    ratio = null / max(align, 1e-9)
    ok = ratio > MIN_RATIO and len(qi) >= MIN_CORR
    return dict(status='OK' if ok else 'REJECT', lines=len(P), kf=len(ts), nkf=nkf,
                ate=ate, align=align, null=null, ratio=ratio,
                corr=len(qi), qovl=100.0 * len(qi) / len(P))


ROOT = os.environ.get('SPLP_MAPS', f'{R}/evaluation/mono_maps/SPLP')

CELLS = {
    'scannetpp': dict(db=f'{ROOT}/scannetpp/*.db',
                      ref=lambda n: f'{R}/evaluation/lidar_maps_scannetpp/{n}__crease.npz',
                      gt=lambda n: f'/mnt/crucial/scannetpp_seq/{n}/gt_tum.txt', perp=0.15),
    'nclt': dict(db=f'{ROOT}/nclt/*.db',
                 ref=lambda n: f'{R}/evaluation/lidar_maps_nclt/{n}__loam.npz',
                 gt=lambda n: f'/mnt/crucial/nclt_seq/{n}/gt_tum.txt', perp=0.5),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cell', default='all', choices=['all'] + list(CELLS))
    ap.add_argument('--only', default=None, help='comma-separated sequence names')
    ap.add_argument('--glob', default=None, help='override the map glob')
    ap.add_argument('--csv', default=None, help='also write machine-readable rows here')
    ap.add_argument('--tag', default='', help='variant label written into the csv')
    a = ap.parse_args()
    rows = []
    keep = set(a.only.split(',')) if a.only else None
    for cell, cfg in CELLS.items():
        if a.cell not in ('all', cell):
            continue
        print(f'\n=== {cell} ===')
        print(f'{"pair":<28}{"lines":>7}{"ate":>8}{"align":>8}{"null":>8}'
              f'{"ratio":>7}{"corr":>7}{"q-ovl":>8}  status')
        n_ok = n_tot = 0
        for db in sorted(glob.glob(a.glob or cfg['db'])):
            nm = os.path.basename(db)[:-3]
            if keep and nm not in keep:
                continue
            ref, gt = cfg['ref'](nm), cfg['gt'](nm)
            if not (os.path.exists(ref) and os.path.exists(gt)):
                print(f'  {nm:<26}  -- no reference/GT --'); continue
            n_tot += 1
            r = evaluate(db, ref, gt, perp=cfg['perp'])
            if 'ate' not in r:
                print(f'  {nm:<26}{r.get("lines", 0):>7}   {r["status"]}')
                rows.append((a.tag, cell, nm, r.get('lines', 0), '', '', '', '', 0, '', r['status']))
                continue
            n_ok += r['status'] == 'OK'
            rows.append((a.tag, cell, nm, r['lines'], f'{r["ate"]:.4f}', f'{r["align"]:.4f}',
                         f'{r["null"]:.4f}', f'{r["ratio"]:.3f}', r['corr'],
                         f'{r["qovl"]:.2f}', r['status']))
            print(f'  {nm:<26}{r["lines"]:>7}{r["ate"]:>8.3f}{r["align"]:>8.3f}'
                  f'{r["null"]:>8.2f}{r["ratio"]:>7.1f}{r["corr"]:>7}'
                  f'{r["qovl"]:>7.1f}%  {r["status"]}')
        print(f'  -> {cell}: {n_ok}/{n_tot} usable')
    if a.csv:
        new = not os.path.exists(a.csv)
        with open(a.csv, 'a') as fh:
            if new:
                fh.write('variant,cell,seq,lines,ate,align,null,ratio,corr,qovl,status\n')
            for r in rows:
                fh.write(','.join(str(x) for x in r) + '\n')


if __name__ == '__main__':
    main()
