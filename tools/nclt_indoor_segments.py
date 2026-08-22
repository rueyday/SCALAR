#!/usr/bin/env python3
"""
nclt_indoor_segments.py — find the INDOOR stretches of an NCLT session.

NCLT (Michigan North Campus Long-Term) is the one indoor mobile-LiDAR source
already on this machine (/mnt/crucial/NCLT): a Segway with a Velodyne HDL-32E,
a 6-camera Ladybug3, and 100+ Hz ground-truth poses, driven repeatedly through
campus buildings.  It fills the indoor `lidar_mob` cell of the modality study
(docs/modality_study_plan.md) with no download and no access paperwork.

Only part of each session is indoors, so the spans have to be found before any
line map is built.  Detection is geometric, from the scans themselves — no
labels needed: indoors the sensor sees a CEILING, i.e. a large fraction of
close-range returns ABOVE it, and the median return range collapses.

  ceiling_frac = #{r < near_m  and  z < -ceil_m} / #{r > 0.5}
                 (NCLT body frame is NED — z is DOWN, so z < 0 is above)

Verified on 2012-01-08 (stride 50, 563 sampled scans): ceiling_frac p50 0.039
outdoors vs runs of 0.33-0.52 indoors, median range 13.2 m vs 3.5-5.9 m,
39% of sampled scans indoors, longest contiguous run ~200 s.  Indoor imagery is
well exposed and line-rich (1255-1598 LSD segments/frame vs 539-597 outdoors).

Sessions with BOTH imagery and LiDAR locally: 2012-01-08 (28176 frames/cam,
28127 scans) and 2013-01-10 (10355 frames/cam, 5120 scans).

Usage:
  python tools/nclt_indoor_segments.py --session 2012-01-08 --stride 50 \
      --out output/nclt_indoor_2012-01-08.json
"""
import argparse
import glob
import json
import os

import numpy as np

NCLT = '/mnt/crucial/NCLT'


def load_scan(path):
    """NCLT velodyne_sync .bin -> (N,3) metres in the body frame (z DOWN)."""
    d = np.fromfile(path, dtype=np.uint8)
    d = d[:len(d) // 8 * 8].reshape(-1, 8)          # x,y,z uint16 LE + i,l u8
    return d[:, :6].copy().view('<u2').astype(np.float32) * 0.005 - 100.0


def load_gt(session):
    """groundtruth_<session>.csv -> (ts_us, x, y, z, r, p, y), NaN rows dropped."""
    gt = np.loadtxt(os.path.join(NCLT, session, f'groundtruth_{session}.csv'),
                    delimiter=',')
    return gt[np.isfinite(gt).all(1)]


def scan_stats(pts, near_m, ceil_m):
    r = np.linalg.norm(pts[:, :2], axis=1)
    valid = r > 0.5
    n = max(int(valid.sum()), 1)
    near = valid & (r < near_m)
    return (float((near & (pts[:, 2] < -ceil_m)).sum() / n),
            float(np.median(r[valid])) if valid.any() else float('nan'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--session', default='2012-01-08')
    ap.add_argument('--stride', type=int, default=50,
                    help='sample every Nth scan (scans are ~10 Hz)')
    ap.add_argument('--near', type=float, default=6.0,
                    help='horizontal range defining a "close" return, m')
    ap.add_argument('--ceil', type=float, default=1.2,
                    help='height above the sensor counting as ceiling, m')
    ap.add_argument('--thresh', type=float, default=0.10,
                    help='ceiling_frac above which a scan is called indoor')
    ap.add_argument('--min-samples', type=int, default=2,
                    help='shortest run kept, in samples')
    ap.add_argument('--out', help='write the span list here as JSON')
    args = ap.parse_args()

    sd = os.path.join(NCLT, args.session, args.session)
    files = sorted(glob.glob(os.path.join(sd, 'velodyne_sync', '*.bin')))
    if not files:
        raise SystemExit(f'no scans under {sd}/velodyne_sync')
    sel = files[::args.stride]
    gt = load_gt(args.session)
    gts = gt[:, 0]

    ts, cf, rng, pos = [], [], [], []
    for p in sel:
        pts = load_scan(p)
        if len(pts) < 500:
            continue
        c, m = scan_stats(pts, args.near, args.ceil)
        t = int(os.path.basename(p)[:-4])
        j = min(int(np.searchsorted(gts, t)), len(gts) - 1)
        ts.append(t); cf.append(c); rng.append(m)
        pos.append(gt[j, 1:4] if abs(gts[j] - t) < 5e5 else np.full(3, np.nan))
    ts = np.array(ts); cf = np.array(cf); rng = np.array(rng)
    pos = np.array(pos)
    ind = cf > args.thresh

    print(f'{args.session}: {len(ts)} sampled scans of {len(files)} '
          f'(stride {args.stride})')
    print(f'  ceiling_frac p50 {np.median(cf):.3f}  p90 '
          f'{np.percentile(cf, 90):.3f}  max {cf.max():.3f}')
    print(f'  indoor scans {int(ind.sum())}/{len(ts)} ({100 * ind.mean():.1f}%)'
          f'   median range: outdoor {np.median(rng[~ind]):.1f} m | '
          f'indoor {np.median(rng[ind]) if ind.any() else float("nan"):.1f} m')

    runs, s = [], None
    for i, v in enumerate(list(ind) + [False]):
        if v and s is None:
            s = i
        elif not v and s is not None:
            if i - s >= args.min_samples:
                runs.append((s, i))
            s = None

    spans = []
    for s0, e0 in runs:
        spans.append(dict(
            ts_start=int(ts[s0]), ts_end=int(ts[e0 - 1]),
            duration_s=float((ts[e0 - 1] - ts[s0]) / 1e6),
            scan_first=int(s0 * args.stride), scan_last=int((e0 - 1) * args.stride),
            ceiling_frac=float(cf[s0:e0].mean()),
            median_range_m=float(np.median(rng[s0:e0])),
            xy_start=[float(pos[s0, 0]), float(pos[s0, 1])],
            xy_end=[float(pos[e0 - 1, 0]), float(pos[e0 - 1, 1])]))
    spans.sort(key=lambda s: -s['duration_s'])

    print(f'\n  {len(spans)} indoor runs, longest first:')
    for s in spans[:15]:
        print(f"    {s['duration_s']:6.1f}s  scans[{s['scan_first']:6d}:"
              f"{s['scan_last']:6d}]  ceil {s['ceiling_frac']:.2f}  "
              f"range {s['median_range_m']:5.1f}m  "
              f"xy ({s['xy_start'][0]:7.1f},{s['xy_start'][1]:7.1f}) -> "
              f"({s['xy_end'][0]:7.1f},{s['xy_end'][1]:7.1f})")
    tot = sum(s['duration_s'] for s in spans)
    print(f'  total indoor time {tot:.0f} s across {len(spans)} runs')

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, 'w') as f:
            json.dump(dict(session=args.session, params=vars(args),
                           n_scans=len(files), n_sampled=len(ts),
                           indoor_fraction=float(ind.mean()),
                           total_indoor_s=tot, spans=spans), f, indent=1)
        print(f'\nwrote {args.out}')


if __name__ == '__main__':
    main()
