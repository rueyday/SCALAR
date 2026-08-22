#!/usr/bin/env python3
"""
modality_study.py — WHICH CROSS-MODAL SENSOR PAIR should a line-based Sim(3)
registration method target?  (paper: modality analysis section)

SCALAR's claim is CROSS-MODALITY registration; lines are the representation we
picked.  That makes "which pair of sensors" a question the paper has to answer,
and it must NOT be answered with "the pair our solver scores highest on" — that
is circular.  This harness therefore ranks modality pairs on MATCHER-FREE and
SOLVER-FREE statistics only: how many ground-truth line correspondences the pair
admits, how much of the query map is matchable at all, how ambiguous those
matches are, and what the cross-modal geometric noise floor is.  Our own solver
appears only behind --oracle, as an explicitly labelled SECONDARY column.

WHAT IS MEASURED (per benchmark pair, all under the GT Sim(3))
  n_q, n_r        line counts of the two maps (len_pct-40 filtered, as in eval)
  radius_r        reference scene radius (median |mid - centroid|), metres
  perp_gate       positional gate actually used = perp_frac * radius_r unless
                  --perp is given.  RELATIVE by default so that indoor and
                  outdoor cells are compared on equal terms — a fixed 0.15 m
                  gate is generous indoors and punitive on a 300 m street.
  n_corr          GT correspondences: |dir angle| < --ang AND perpendicular
                  distance of the query midpoint to the reference INFINITE line
                  < perp_gate.  Endpoint-free and many-to-many (cross-modal
                  fragments of one physical edge have different extents).
  cov_q_ov  <<<   PRIMARY RANKING STATISTIC.  Fraction of the query lines that
                  LIE IN THE OVERLAP (GT-transformed midpoint inside the
                  reference bounding box, dilated by perp_gate) and have at
                  least one GT partner.  Overlap-normalised so a pair is not
                  penalised for a query map that simply extends further.
  cov_q, cov_r    the un-normalised coverages, for transparency
  amb             median number of reference partners per matched query line
                  (fragmentation + local aliasing; high = the matcher is asked
                  to resolve a choice the geometry does not determine)
  alias           median number of reference lines passing the DIRECTION gate
                  anywhere in the map, per matched query line.  amb/alias is
                  the positional selectivity of the pair.
  ang_med         median GT-correspondence direction residual (deg) = the
                  cross-modal noise floor the solver's tau must sit above
  perp_rel        median GT perpendicular residual / radius_r (scale-free)
  len_r/len_q     median segment lengths, and len_ratio = len_r / len_q
                  (cross-modal fragmentation)
  s_gt            GT scale ratio.  NOTE for the paper: s_gt != 1 only when one
                  side is a MONOCULAR map.  metric-vs-metric pairs (LiDAR vs
                  depth-camera, LiDAR vs RGB-D) are Sim(3)-trivial, so the
                  Sim(3) contribution lives specifically in mono-vs-metric.

MANIFEST — the single extension point.  A JSON list of pair records; new
datasets (ScanNet++, Hilti, ...) plug in WITHOUT touching this file by emitting
either a gt_corr npz or a pair of map DBs plus an alignment spec:

  {"dataset":"scannetpp", "scene":"8b5caf3398", "pair":"iphone",
   "query_mod":"rgb_mono",  "query_frontend":"online",
   "ref_mod":"lidar_tls",   "ref_frontend":"offline",
   "npz": "test_data/scannetpp/gt_corr/8b5caf3398_iphone.npz"}

  ... or, instead of "npz":
   "query_db": "...db", "query_align": {"type":"gt_tum","path":".../gt_tum.txt"},
   "ref_db":   "...db", "ref_align":   {"type":"identity"}

  alignment types:  "gt_tum"   Umeyama of the map's keyframe centres onto a
                               TUM-format GT trajectory (SLAM maps)
                    "identity" the map is already in the GT metric world frame
                               (offline meshes, LiDAR maps, laser scans)

USAGE
  python tools/modality_study.py --auto                       # everything on disk
  python tools/modality_study.py --auto --manifest extra.json # + new datasets
  python tools/modality_study.py --auto --oracle              # + biased column
  python tools/modality_study.py --auto --csv out/modality.csv
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    'third_party', 'ScalePluckerNet'))
from analyze_real_noise import load_segments, read_db          # noqa: E402
from eval_registration_gt import compose_gt, gt_alignment      # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ── modality taxonomy ────────────────────────────────────────────────────────
# What the paper compares.  "frontend" is the online/offline axis: whether the
# 3D line map came out of a real-time SLAM system or an offline reconstruction.
# THE THREE MODALITIES UNDER STUDY (user decision 2026-08-21): RGB, depth-only,
# LiDAR.  These are the HARD, mutually-exclusive sensing principles — passive
# photometric, active range imaging, active time-of-flight ranging.
MODALITIES = {
    'rgb_mono':   'RGB camera (monocular, unknown scale)',
    'depth_only': 'depth camera only (no photometric channel)',
    'lidar_mob':  'LiDAR, mobile / spinning (KITTI-, NCLT-, Hilti-like)',
    'lidar_tls':  'LiDAR, terrestrial static scan (ScanNet++/ETH3D-like)',
}
# CROSS-SECTIONS, excluded from the ranking by default (--include-hybrid shows
# them).  RGB-D is not a fourth modality, it is RGB *and* depth on one rig; a
# result there cannot be attributed to either sensing principle.  Stereo is the
# same argument (RGB plus passive geometry) — this one is a judgement call,
# flip it by moving the entry into MODALITIES.
HYBRID = {
    'rgbd':       'RGB-D camera (RGB + active depth) — cross-section',
    'rgb_stereo': 'RGB stereo (RGB + passive depth) — cross-section',
}
FRONTENDS = {'online': 'real-time line SLAM', 'offline': 'offline line mapping'}


# ── geometry ─────────────────────────────────────────────────────────────────
def _unit(v):
    return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-12)


def scene_radius(p1, p2):
    """Median distance of a map's segment midpoints from their centroid."""
    mid = (p1 + p2) / 2
    return float(np.median(np.linalg.norm(mid - mid.mean(0), axis=1)))


def pair_metrics(q1, q2, r1, r2, s, R, t, ang_deg=10.0, gate='len',
                 gate_frac=0.5, perp_abs=None, block=256):
    """All matcher-free / solver-free statistics for one benchmark pair."""
    t = np.asarray(t).reshape(3)
    a1 = (s * (R @ q1.T)).T + t
    a2 = (s * (R @ q2.T)).T + t
    qd, qm = _unit(a2 - a1), (a1 + a2) / 2
    rd, rm = _unit(r2 - r1), (r1 + r2) / 2
    qlen = np.linalg.norm(a2 - a1, axis=1)
    rlen = np.linalg.norm(r2 - r1, axis=1)

    radius = scene_radius(r1, r2)
    len_r_med = float(np.median(rlen))
    if gate == 'abs':
        perp_gate = float(perp_abs)
    elif gate == 'len':
        # DEFAULT: gate relative to the reference map's median segment length,
        # i.e. to the scale of the STRUCTURE, not of the map.  frac 0.5
        # reproduces the gates the two benchmark builders picked by hand
        # (0.15 m on 7-Scenes, ~1.0 m on KITTI), so indoor and outdoor cells
        # are compared at equal positional strictness.
        perp_gate = gate_frac * len_r_med
    elif gate == 'radius':
        perp_gate = gate_frac * radius
    else:
        raise ValueError(f'unknown gate {gate!r}')
    cth = np.cos(np.deg2rad(ang_deg))

    # overlap mask: query midpoints inside the reference bbox, dilated by gate
    ref_pts = np.vstack([r1, r2])
    lo, hi = ref_pts.min(0) - perp_gate, ref_pts.max(0) + perp_gate
    inside = np.all((qm >= lo) & (qm <= hi), axis=1)

    n_q, n_r = len(q1), len(r1)
    partners = np.zeros(n_q, np.int64)      # GT partners per query line
    aliases = np.zeros(n_q, np.int64)       # direction-gate candidates, global
    matched_r = np.zeros(n_r, bool)
    angs, perps = [], []
    for b in range(0, n_q, block):
        e = min(b + block, n_q)
        cos = np.abs(qd[b:e] @ rd.T).clip(0, 1)
        ok_ang = cos > cth
        aliases[b:e] = ok_ang.sum(1)
        v = qm[b:e, None, :] - r1[None, :, :]
        perp = np.linalg.norm(np.cross(v, rd[None, :, :]), axis=-1)
        ok = ok_ang & (perp < perp_gate)
        partners[b:e] = ok.sum(1)
        matched_r |= ok.any(0)
        i, j = np.where(ok)
        angs.append(np.degrees(np.arccos(cos[i, j])))
        perps.append(perp[i, j])
    angs = np.concatenate(angs) if angs else np.zeros(0)
    perps = np.concatenate(perps) if perps else np.zeros(0)

    m_q = partners > 0
    n_ov = int(inside.sum())
    med = lambda a: float(np.median(a)) if len(a) else float('nan')  # noqa: E731
    return dict(
        n_q=n_q, n_r=n_r, n_q_ov=n_ov, radius_r=radius, perp_gate=perp_gate,
        dens_r=n_r / radius ** 2 if radius else float('nan'),
        n_corr=int(partners.sum()),
        cov_q_ov=float((m_q & inside).sum() / n_ov) if n_ov else float('nan'),
        cov_q=float(m_q.sum() / n_q) if n_q else float('nan'),
        cov_r=float(matched_r.sum() / n_r) if n_r else float('nan'),
        amb=med(partners[m_q]), alias=med(aliases[m_q]),
        ang_med=med(angs), perp_med=med(perps),
        perp_rel=med(perps) / radius if radius else float('nan'),
        len_q=med(qlen), len_r=med(rlen),
        len_ratio=med(rlen) / med(qlen) if len(qlen) else float('nan'),
        s_gt=float(s),
    )


# ── pair loading ─────────────────────────────────────────────────────────────
def _align(spec, db):
    """-> (s, R, t) taking this map's frame into the GT metric world frame."""
    kind = spec.get('type', 'identity')
    if kind == 'identity':
        return 1.0, np.eye(3), np.zeros(3)
    if kind == 'gt_tum':
        al, why = gt_alignment(db, spec['path'], spec.get('max_rmse', 0.3))
        if al is None:
            raise RuntimeError(f"gt_tum alignment failed: {why}")
        return al[0], al[1], np.asarray(al[2]).reshape(3)
    raise ValueError(f"unknown alignment type {kind!r}")


def subsample(p1, p2, n, seed=1):
    """Deterministic uniform subsample to n segments (the benchmark protocol
    already draws 400 query lines with rng(1); applying the same budget to the
    REFERENCE too is what stops a denser front-end from winning the coverage
    metric on line count alone)."""
    if n <= 0 or len(p1) <= n:
        return p1, p2
    idx = np.random.default_rng(seed).choice(len(p1), n, replace=False)
    idx.sort()
    return p1[idx], p2[idx]


def load_pair(rec, len_percentile=40):
    """-> q1, q2, r1, r2, s, R, t  for one manifest record."""
    if 'npz' in rec:
        d = np.load(os.path.join(ROOT, rec['npz']))
        return (d['q1'].astype(float), d['q2'].astype(float),
                d['r1'].astype(float), d['r2'].astype(float),
                float(d['s_gt']), np.asarray(d['R_gt'], float),
                np.asarray(d['t_gt'], float).reshape(3))
    qdb = read_db(os.path.join(ROOT, rec['query_db']))
    rdb = read_db(os.path.join(ROOT, rec['ref_db']))
    qal = _align(rec.get('query_align', {}), qdb)
    ral = _align(rec.get('ref_align', {}), rdb)
    s, R, t = compose_gt(qal, ral)
    q1, q2 = load_segments(qdb, len_percentile=len_percentile)
    r1, r2 = load_segments(rdb, len_percentile=len_percentile)
    return q1, q2, r1, r2, s, R, np.asarray(t).reshape(3)


# ── the manifest of what already exists in this repo ─────────────────────────
def auto_manifest():
    """Every modality pair currently reachable from test_data/."""
    recs = []
    S7 = os.path.join('test_data', '7scenes')
    scenes = ['chess', 'fire', 'heads', 'office', 'pumpkin', 'redkitchen',
              'stairs']

    # (a) 7-Scenes: RGB-D SLAM reference  <-  mono RGB SLAM query
    #     (the shipped benchmark; precomputed npz, both maps online SLAM)
    for f in sorted(glob.glob(os.path.join(ROOT, S7, 'gt_corr', '*.npz'))):
        scene, seq = os.path.basename(f)[:-4].split('_', 1)
        recs.append(dict(dataset='7scenes', scene=scene, pair=seq,
                         query_mod='rgb_mono', query_frontend='online',
                         ref_mod='rgbd', ref_frontend='online',
                         npz=os.path.relpath(f, ROOT)))

    # (b) 7-Scenes: OFFLINE depth-fusion mesh reference  <-  mono RGB SLAM
    #     the depth-only / offline cell indoors: the mesh map is built from the
    #     Kinect depth stream alone under GT poses, no photometric channel.
    for scene in scenes:
        mesh = os.path.join(S7, 'mesh', f'{scene}_mesh.db')
        if not os.path.exists(os.path.join(ROOT, mesh)):
            continue
        for mp in sorted(glob.glob(os.path.join(ROOT, S7, scene,
                                                '*_mono.db'))):
            seq = os.path.basename(mp)[:-8]
            gt = os.path.join(S7, scene, seq, 'gt_tum.txt')
            if not os.path.exists(os.path.join(ROOT, gt)):
                continue
            recs.append(dict(
                dataset='7scenes', scene=scene, pair=f'{seq}_mesh',
                query_mod='rgb_mono', query_frontend='online',
                ref_mod='depth_only', ref_frontend='offline',
                query_db=os.path.relpath(mp, ROOT),
                query_align=dict(type='gt_tum', path=gt),
                ref_db=mesh, ref_align=dict(type='identity')))

    # (c) 7-Scenes: offline depth mesh reference  <-  RGB-D SLAM query
    #     online-vs-offline control at (almost) fixed sensor.
    for scene in scenes:
        mesh = os.path.join(S7, 'mesh', f'{scene}_mesh.db')
        rgbds = sorted(glob.glob(os.path.join(ROOT, S7, scene, '*_rgbd.db')))
        if not rgbds or not os.path.exists(os.path.join(ROOT, mesh)):
            continue
        seq = os.path.basename(rgbds[0])[:-8]
        gt = os.path.join(S7, scene, seq, 'gt_tum.txt')
        recs.append(dict(
            dataset='7scenes', scene=scene, pair=f'{seq}_rgbd_mesh',
            query_mod='rgbd', query_frontend='online',
            ref_mod='depth_only', ref_frontend='offline',
            query_db=os.path.relpath(rgbds[0], ROOT),
            query_align=dict(type='gt_tum', path=gt),
            ref_db=mesh, ref_align=dict(type='identity')))

    # (d) KITTI: offline LiDAR reference  <-  {mono, camlines, GT-depth RGB-D}
    KQ = {'mono_best': ('rgb_mono', 'online'),
          'mono_cam3': ('rgb_mono', 'online'),
          'camlines': ('rgb_stereo', 'online'),
          'rgbgt': ('rgbd', 'online'),
          'stereo_lines': ('rgb_stereo', 'online')}
    for f in sorted(glob.glob(os.path.join(ROOT, 'test_data', 'kitti',
                                           'gt_corr', '*.npz'))):
        seq, q = os.path.basename(f)[:-4].split('_', 1)
        if q not in KQ:
            continue
        mod, fe = KQ[q]
        recs.append(dict(dataset='kitti', scene=seq, pair=q,
                         query_mod=mod, query_frontend=fe,
                         ref_mod='lidar_mob', ref_frontend='offline',
                         npz=os.path.relpath(f, ROOT)))

    # (e) KITTI submaps: the hard partial-overlap regime, same modality pair
    for f in sorted(glob.glob(os.path.join(ROOT, 'test_data', 'kitti',
                                           'submap_gt_corr', '*.npz'))):
        seq, q = os.path.basename(f)[:-4].split('_', 1)
        recs.append(dict(dataset='kitti_submap', scene=seq, pair=q,
                         query_mod='rgb_mono', query_frontend='online',
                         ref_mod='lidar_mob', ref_frontend='offline',
                         npz=os.path.relpath(f, ROOT)))
    return recs


# ── optional SECONDARY column: our own solver (BIASED — see docstring) ───────
def oracle_success(q1, q2, r1, r2, s, R, t, corr_gate, seed=0):
    from lib.sim3_solver import Sim3Solver, solve_sim3
    um = np.unique(corr_gate, axis=0)
    if len(um) < 8:
        return None
    solver = Sim3Solver((q1, q2), (r1, r2))
    prob = np.zeros((len(r1), len(q1)), np.float32)
    prob[um[:, 1], um[:, 0]] = 1.0
    Re, te, se = solve_sim3(solver, prob, topk=len(um), seed=seed)
    e_s = abs(se - s) / s * 100
    c = (np.trace(Re @ np.asarray(R).T) - 1) / 2
    e_R = float(np.degrees(np.arccos(np.clip(c, -1, 1))))
    return dict(e_s=e_s, e_R=e_R, ok=bool(e_s < 10 and e_R < 5))


def gt_corr_pairs(q1, q2, r1, r2, s, R, t, ang_deg, perp_gate):
    """(K,2) [query_idx, ref_idx] under an explicit gate — for --oracle."""
    t = np.asarray(t).reshape(3)
    a1 = (s * (R @ q1.T)).T + t
    a2 = (s * (R @ q2.T)).T + t
    qd, qm = _unit(a2 - a1), (a1 + a2) / 2
    rd = _unit(r2 - r1)
    cos = np.abs(qd @ rd.T)
    v = qm[:, None, :] - r1[None, :, :]
    perp = np.linalg.norm(np.cross(v, rd[None, :, :]), axis=-1)
    i, j = np.where((cos > np.cos(np.deg2rad(ang_deg))) & (perp < perp_gate))
    return np.stack([i, j], 1).astype(np.int32)


# ── reporting ────────────────────────────────────────────────────────────────
COLS = ['n_q', 'n_r', 'n_q_ov', 'radius_r', 'perp_gate', 'dens_r', 'n_corr',
        'cov_q_ov', 'cov_full', 'cov_q', 'cov_r', 'amb', 'alias', 'ang_med',
        'perp_med', 'perp_rel', 'len_q', 'len_r', 'len_ratio', 's_gt']


def aggregate(rows, keys):
    groups = {}
    for r in rows:
        groups.setdefault(tuple(r[k] for k in keys), []).append(r)
    out = []
    for g, rs in groups.items():
        a = dict(zip(keys, g))
        a['n_pairs'] = len(rs)
        for c in COLS:
            v = np.array([r.get(c, float('nan')) for r in rs], float)
            v = v[np.isfinite(v)]
            a[c] = float(np.median(v)) if len(v) else float('nan')
        if 'oracle_ok' in rs[0]:
            ok = [r['oracle_ok'] for r in rs if r['oracle_ok'] is not None]
            a['oracle'] = f"{int(sum(ok))}/{len(ok)}" if ok else '-'
        out.append(a)
    return sorted(out, key=lambda a: -a['cov_q_ov'])


def print_table(agg, title, oracle, show_dataset=False):
    ds = f"{'dataset':<13} " if show_dataset else ''
    hdr = (ds + f"{'ref modality':<11} {'query modality':<11} {'r/q':<8} "
           f"{'N':>3} {'n_q':>6} {'n_r':>6} {'n_corr':>7} {'cov_q_ov':>8} "
           f"{'cov_full':>8} {'cov_r':>6} {'amb':>5} {'alias':>6} {'ang':>5} {'perp_rel':>8} "
           f"{'len_r/q':>8} {'s_gt':>8}")
    if oracle:
        hdr += f" {'[biased] ours':>13}"
    print(f"\n{title}\n" + "-" * len(hdr))
    print(hdr)
    print("-" * len(hdr))
    for a in agg:
        pre = f"{a.get('dataset', ''):<13} " if show_dataset else ''
        line = (pre + f"{a['ref_mod']:<11} {a['query_mod']:<11} "
                f"{a['ref_frontend'][:3]+'/'+a['query_frontend'][:3]:<8} "
                f"{a['n_pairs']:>3} {a['n_q']:>6.0f} {a['n_r']:>6.0f} "
                f"{a['n_corr']:>7.0f} {a['cov_q_ov']:>8.3f} "
                f"{a['cov_full']:>8.3f} {a['cov_r']:>6.3f} {a['amb']:>5.1f} {a['alias']:>6.1f} "
                f"{a['ang_med']:>5.2f} {a['perp_rel']:>8.4f} "
                f"{a['len_ratio']:>8.2f} {a['s_gt']:>8.3f}")
        if oracle:
            line += f" {a.get('oracle', '-'):>13}"
        print(line)
    print("-" * len(hdr))
    print("cov_q_ov = PRIMARY metric: budget-controlled, overlap-normalised GT\n"
          "  correspondence coverage — fraction of query lines inside the "
          "reference volume\n  with >=1 GT partner, both maps subsampled to "
          "--budget segments so that a denser\n  front-end cannot win on line "
          "count. Matcher-free and solver-free by construction.\n"
          "  cov_full = the same coverage with no budget. amb/alias = "
          "positional selectivity.\n  ang = cross-modal direction noise floor "
          "(deg). s_gt != 1 only for mono queries.")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--auto', action='store_true',
                    help='include every modality pair found in test_data/')
    ap.add_argument('--manifest', help='extra pair records (JSON list)')
    ap.add_argument('--ang', type=float, default=10.0,
                    help='direction gate, deg. DEFAULT 10 (user, 2026-08-22): '
                         'stricter than the 15 deg the gt_corr builders used, '
                         'so a GT correspondence means the two fragments really '
                         'are the same physical edge')
    ap.add_argument('--gate', choices=['len', 'radius', 'abs'], default='len',
                    help="positional gate basis: 'len' = frac * median "
                         "reference SEGMENT LENGTH (default, structure-scale, "
                         "fair across indoor/outdoor); 'radius' = frac * "
                         "reference scene radius; 'abs' = --perp metres")
    ap.add_argument('--gate-frac', type=float, default=0.5)
    ap.add_argument('--perp', type=float, default=None,
                    help='absolute gate in metres, with --gate abs')
    ap.add_argument('--len-percentile', type=int, default=40)
    ap.add_argument('--oracle', action='store_true',
                    help='add the BIASED our-solver column (secondary only)')
    ap.add_argument('--csv', help='write the per-pair table here')
    ap.add_argument('--budget', type=int, default=400,
                    help='subsample BOTH maps to this many segments before '
                         'measuring, so line density cannot inflate coverage '
                         '(0 = off; 400 matches the benchmark query protocol)')
    ap.add_argument('--include-hybrid', action='store_true',
                    help='also rank the RGB-D / stereo cross-sections')
    ap.add_argument('--datasets', help='comma-separated dataset filter')
    ap.add_argument('--per-pair', action='store_true')
    args = ap.parse_args()

    recs = auto_manifest() if args.auto else []
    if args.manifest:
        with open(args.manifest) as f:
            recs += json.load(f)
    if not args.include_hybrid:
        n0 = len(recs)
        recs = [r for r in recs
                if r['query_mod'] not in HYBRID and r['ref_mod'] not in HYBRID]
        print(f'excluded {n0 - len(recs)} cross-section (RGB-D / stereo) pairs '
              f'— --include-hybrid to keep them')
    if args.datasets:
        keep = set(args.datasets.split(','))
        recs = [r for r in recs if r['dataset'] in keep]
    if not recs:
        sys.exit('no pairs — pass --auto and/or --manifest')

    rows = []
    for rec in recs:
        tag = f"{rec['dataset']}/{rec['scene']}/{rec['pair']}"
        try:
            q1, q2, r1, r2, s, R, t = load_pair(rec, args.len_percentile)
        except Exception as e:                                  # noqa: BLE001
            print(f"  SKIP {tag}: {e}", flush=True)
            continue
        if len(q1) < 8 or len(r1) < 8:
            print(f"  SKIP {tag}: {len(q1)}/{len(r1)} lines", flush=True)
            continue
        q1b, q2b = subsample(q1, q2, args.budget)
        r1b, r2b = subsample(r1, r2, args.budget)
        m = pair_metrics(q1b, q2b, r1b, r2b, s, R, t, args.ang, args.gate,
                         args.gate_frac, args.perp)
        if args.budget:      # secondary: the same coverage with no budget
            m['cov_full'] = pair_metrics(q1, q2, r1, r2, s, R, t, args.ang,
                                         args.gate, args.gate_frac,
                                         args.perp)['cov_q_ov']
        row = {k: rec[k] for k in ('dataset', 'scene', 'pair', 'query_mod',
                                   'query_frontend', 'ref_mod',
                                   'ref_frontend')}
        row.update(m)
        if args.oracle:
            corr = gt_corr_pairs(q1, q2, r1, r2, s, R, t, args.ang,
                                 m['perp_gate'])
            o = oracle_success(q1, q2, r1, r2, s, R, t, corr)
            row['oracle_ok'] = None if o is None else o['ok']
        rows.append(row)
        if args.per_pair:
            print(f"  {tag:<34} n_corr={m['n_corr']:>6} "
                  f"cov_q_ov={m['cov_q_ov']:.3f} amb={m['amb']:.1f} "
                  f"ang={m['ang_med']:.2f} s_gt={m['s_gt']:.3f}", flush=True)

    if not rows:
        sys.exit('no pairs survived loading')

    if args.csv:
        os.makedirs(os.path.dirname(os.path.abspath(args.csv)), exist_ok=True)
        keys = list(rows[0].keys())
        with open(args.csv, 'w') as f:
            f.write(','.join(keys) + '\n')
            for r in rows:
                f.write(','.join(str(r.get(k, '')) for k in keys) + '\n')
        print(f"\nwrote {args.csv}  ({len(rows)} pairs)")

    print_table(aggregate(rows, ['ref_mod', 'query_mod', 'ref_frontend',
                                 'query_frontend']),
                'MODALITY PAIR RANKING (median over pairs)', args.oracle)
    print_table(aggregate(rows, ['dataset', 'ref_mod', 'query_mod',
                                 'ref_frontend', 'query_frontend']),
                'SAME, SPLIT BY DATASET', args.oracle, show_dataset=True)


if __name__ == '__main__':
    main()
