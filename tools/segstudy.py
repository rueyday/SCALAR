#!/usr/bin/env python3
"""
segstudy.py — collect the data for SELECTING the line-extraction method, per
modality.  (docs/segmentation_study_checklist.md, docs/modality_study_plan.md)

Design constraints this script was written under:
  * RESUMABLE.  Every stage writes one file per (source, method) and skips work
    whose output already exists, so it can be killed and relaunched, and so the
    whole study can simply be re-run when ScanNet++ lands (`--force` to redo).
  * CPU BY DEFAULT.  The GPU on this machine is normally occupied by training.
    `--device cuda` is an explicit opt-in and REFUSES to run unless the GPU has
    `--min-gpu-free` MiB free, so it can never OOM someone else's job.
  * BOUNDED.  `--workers` processes, each pinned to `--threads` torch threads.

STAGES
  detect2d   2D line detectors over sampled frames of every image source, incl.
             the NORMAL MAP rendered from depth — the "same detector, different
             image channel" control that isolates modality from algorithm.
             Per frame: segment count, length distribution, and REPEATABILITY
             under a random homography (the standard SOLD2/DeepLSD protocol:
             detect, warp, re-detect, count lines that survive).
  score      re-run the modality metric (tools/modality_study.py).

Not yet implemented (they need the map builders — see the checklist):
  lidar_lines, depth_lines, lift3d.

USAGE
  python tools/segstudy.py --stage detect2d                  # CPU, resumable
  python tools/segstudy.py --stage detect2d --force          # redo everything
  python tools/segstudy.py --stage detect2d --sources 7scenes_rgb --methods lsd
  python tools/segstudy.py --report                          # print the table
"""
import argparse
import glob
import json
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'output', 'segstudy')
NCLT = '/mnt/crucial/NCLT'
KITTI = '/mnt/crucial/kitti'
SEVEN = os.path.join(ROOT, 'test_data', '7scenes')

K7 = dict(fx=525.0, fy=525.0, cx=320.0, cy=240.0)   # configs/7scenes_mono.yaml


def _pick(files, n):
    if not files or n <= 0 or len(files) <= n:
        return list(files)
    idx = np.linspace(0, len(files) - 1, n).astype(int)   # deterministic spread
    return [files[i] for i in idx]


def src_7scenes_rgb(n):
    return _pick(sorted(glob.glob(os.path.join(
        SEVEN, '*', 'seq*', 'color', '*.png'))), n), 'rgb'


def src_7scenes_normal(n):
    return _pick(sorted(glob.glob(os.path.join(
        SEVEN, '*', 'seq*', 'depth', '*.png'))), n), 'normal'


def src_kitti_rgb(n):
    f = []
    for s in ('06', '07'):
        f += sorted(glob.glob(os.path.join(KITTI, 'sequences', s, 'image_2',
                                           '*.png')))
    return _pick(f, n), 'rgb'


def _nclt_frames(indoor):
    """Ladybug Cam1 frames inside (or outside) the detected indoor spans —
    see tools/nclt_indoor_segments.py."""
    sess = '2012-01-08'
    js = os.path.join(ROOT, 'output', f'nclt_indoor_{sess}.json')
    if not os.path.exists(js):
        return []
    spans = [(s['ts_start'], s['ts_end']) for s in json.load(open(js))['spans']]
    files = sorted(glob.glob(f'{NCLT}/{sess}/{sess}/lb3/Cam1/*.tiff'))
    ts = np.array([int(os.path.basename(p)[:-5]) for p in files])
    inside = np.zeros(len(ts), bool)
    for a, b in spans:
        inside |= (ts >= a) & (ts <= b)
    keep = inside if indoor else ~inside
    return [f for f, k in zip(files, keep) if k]


def src_nclt_rgb_indoor(n):
    return _pick(_nclt_frames(True), n), 'rgb'


def src_nclt_rgb_outdoor(n):
    return _pick(_nclt_frames(False), n), 'rgb'


SOURCES = {
    '7scenes_rgb': src_7scenes_rgb,            # RGB modality, indoor
    '7scenes_normal': src_7scenes_normal,      # depth-only modality, indoor
    'kitti_rgb': src_kitti_rgb,                # RGB modality, outdoor
    'nclt_rgb_indoor': src_nclt_rgb_indoor,    # RGB modality, indoor mobile
    'nclt_rgb_outdoor': src_nclt_rgb_outdoor,  # contrast row
}


def load_gray(path, kind):
    """-> uint8 single-channel image the detectors consume."""
    import cv2
    if kind == 'normal':
        d = cv2.imread(path, cv2.IMREAD_UNCHANGED).astype(np.float32)
        d[(d == 0) | (d == 65535)] = np.nan
        d /= 1000.0                                        # mm -> m
        h, w = d.shape
        u, v = np.meshgrid(np.arange(w, dtype=np.float32),
                           np.arange(h, dtype=np.float32))
        P = np.stack([(u - K7['cx']) / K7['fx'] * d,
                      (v - K7['cy']) / K7['fy'] * d, d], -1)
        nrm = np.cross(np.gradient(P, axis=1), np.gradient(P, axis=0))
        ln = np.linalg.norm(nrm, axis=-1, keepdims=True)
        nrm = np.divide(nrm, ln, out=np.zeros_like(nrm), where=ln > 1e-9)
        img = (nrm + 1.0) * 127.5
        img[~np.isfinite(img)] = 0
        return cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_BGR2GRAY)
    im = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if im is None:
        raise RuntimeError(f'unreadable: {path}')
    if im.ndim == 3:
        im = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    if im.dtype != np.uint8:
        im = cv2.convertScaleAbs(im, alpha=255.0 / max(int(im.max()), 1))
    return im


class Detector:
    """Uniform interface: __call__(gray uint8) -> (N,4) [x1,y1,x2,y2]."""

    def __init__(self, name, device='cpu', threads=2):
        self.name, self.device = name, device
        if name == 'lsd':
            import pytlsd
            self._f = lambda g: np.asarray(
                pytlsd.lsd(g.astype(np.float64)), np.float32)[:, :4]
        elif name == 'deeplsd':
            import torch
            torch.set_num_threads(threads)
            from deeplsd.models.deeplsd_inference import DeepLSD
            ck = os.path.join(ROOT, 'weights', 'deeplsd_md.tar')
            if not os.path.exists(ck):
                raise RuntimeError(f'missing DeepLSD weights: {ck}')
            sd = torch.load(ck, map_location='cpu', weights_only=False)
            net = DeepLSD(dict(detect_lines=True,
                               line_detection_params=dict(
                                   merge=False, filtering=True,
                                   grad_thresh=3, grad_nfa=True)))
            net.load_state_dict(sd['model'], strict=False)
            self.net = net.eval().to(device)
            self.torch = torch

            def _f(g):
                with self.torch.no_grad():
                    t = self.torch.tensor(g[None, None] / 255.0,
                                          dtype=self.torch.float32,
                                          device=self.device)
                    out = self.net({'image': t})
                return np.asarray(out['lines'][0], np.float32).reshape(-1, 4)
            self._f = _f
        elif name == 'scalelsd':
            raise RuntimeError('scalelsd weights not fetched yet — see the '
                               'checklist (HuggingFace cherubicxn/scalelsd)')
        else:
            raise ValueError(f'unknown detector {name}')

    def __call__(self, gray):
        return self._f(gray)


def random_homography(h, w, rng):
    """Modest viewpoint change: rotation, scale, slight perspective."""
    ang = rng.uniform(-20, 20) * np.pi / 180
    sc = rng.uniform(0.8, 1.2)
    c, s = np.cos(ang) * sc, np.sin(ang) * sc
    cx, cy = w / 2, h / 2
    A = np.array([[c, -s, cx - c * cx + s * cy],
                  [s, c, cy - s * cx - c * cy],
                  [0, 0, 1]], np.float64)
    P = np.eye(3)
    P[2, 0] = rng.uniform(-1, 1) * 1e-4
    P[2, 1] = rng.uniform(-1, 1) * 1e-4
    return P @ A


def _apply_h(H, pts):
    p = np.concatenate([pts, np.ones((len(pts), 1))], 1) @ H.T
    return p[:, :2] / p[:, 2:3]


def repeatability(l1, l2, H, shape, ang_tol=5.0, dist_tol=5.0):
    """Fraction of image-1 lines that survive into image 2: warp l1 by H, match
    to l2 on direction angle + perpendicular midpoint distance — the same
    endpoint-free criterion the 3D GT builder uses, in 2D."""
    if len(l1) == 0 or len(l2) == 0:
        return float('nan'), 0
    h, w = shape
    a, b = _apply_h(H, l1[:, :2]), _apply_h(H, l1[:, 2:4])
    inside = (np.all((a >= 0) & (a < [w, h]), 1) &
              np.all((b >= 0) & (b < [w, h]), 1))
    a, b = a[inside], b[inside]
    if len(a) == 0:
        return float('nan'), 0
    d1 = b - a
    d1 /= np.linalg.norm(d1, axis=1, keepdims=True) + 1e-9
    m1 = (a + b) / 2
    p2 = l2[:, :2]
    d2 = l2[:, 2:4] - p2
    d2 /= np.linalg.norm(d2, axis=1, keepdims=True) + 1e-9
    cos = np.abs(d1 @ d2.T).clip(0, 1)
    v = m1[:, None, :] - p2[None, :, :]
    perp = np.abs(v[..., 0] * d2[None, :, 1] - v[..., 1] * d2[None, :, 0])
    ok = (cos > np.cos(np.deg2rad(ang_tol))) & (perp < dist_tol)
    return float(ok.any(1).mean()), int(inside.sum())


def run_combo(source, method, n_frames, device, threads, seed):
    import cv2
    cv2.setNumThreads(threads)
    files, kind = SOURCES[source](n_frames)
    if not files:
        return source, method, None, 'no frames for this source'
    det = Detector(method, device=device, threads=threads)
    rng = np.random.default_rng(seed)
    rows = []
    t0 = time.perf_counter()
    for p in files:
        try:
            g = load_gray(p, kind)
            l1 = det(g)
            H = random_homography(*g.shape, rng)
            gw = cv2.warpPerspective(g, H, (g.shape[1], g.shape[0]))
            l2 = det(gw)
            rep, n_in = repeatability(l1, l2, H, g.shape)
            ln = (np.linalg.norm(l1[:, 2:4] - l1[:, :2], axis=1)
                  if len(l1) else np.zeros(0))
            rows.append((len(l1), float(np.median(ln)) if len(ln) else np.nan,
                         rep, n_in))
        except Exception as e:                                    # noqa: BLE001
            rows.append((np.nan, np.nan, np.nan, 0))
            print(f'  [{source}/{method}] FRAME FAIL '
                  f'{os.path.basename(p)}: {e}', flush=True)
    a = np.array(rows, float)
    dt = time.perf_counter() - t0
    res = dict(source=source, method=method, kind=kind, n_frames=len(files),
               n_lines_med=float(np.nanmedian(a[:, 0])),
               len_px_med=float(np.nanmedian(a[:, 1])),
               repeatability=float(np.nanmedian(a[:, 2])),
               n_failed=int(np.isnan(a[:, 0]).sum()),
               sec_per_frame=dt / max(len(files), 1))
    np.savez_compressed(
        os.path.join(OUT, 'detect2d', f'{source}__{method}.npz'),
        per_frame=a, meta=json.dumps(res))
    return source, method, res, None


def stage_detect2d(args):
    os.makedirs(os.path.join(OUT, 'detect2d'), exist_ok=True)
    combos = []
    for s in args.sources:
        for m in args.methods:
            if os.path.exists(os.path.join(OUT, 'detect2d', f'{s}__{m}.npz')) \
                    and not args.force:
                print(f'  skip {s}/{m} (done)', flush=True)
                continue
            combos.append((s, m))
    if not combos:
        print('nothing to do — all outputs present (--force to redo)')
        return
    print(f'{len(combos)} combos, {args.workers} workers, device={args.device}',
          flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(run_combo, s, m, args.frames, args.device,
                          args.threads, args.seed): (s, m) for s, m in combos}
        for fu in as_completed(futs):
            s, m = futs[fu]
            try:
                _, _, res, err = fu.result()
            except Exception:                                     # noqa: BLE001
                print(f'FAILED {s}/{m}\n{traceback.format_exc()}', flush=True)
                continue
            if err:
                print(f'SKIP {s}/{m}: {err}', flush=True)
            else:
                print(f'DONE {s}/{m}: lines={res["n_lines_med"]:.0f} '
                      f'len={res["len_px_med"]:.1f}px '
                      f'rep={res["repeatability"]:.3f} '
                      f'{res["sec_per_frame"]:.2f}s/frame '
                      f'({res["n_failed"]} frame failures)', flush=True)


def report():
    fs = sorted(glob.glob(os.path.join(OUT, 'detect2d', '*.npz')))
    if not fs:
        print('no detect2d results yet')
        return
    print(f"\n{'source':<20}{'method':<10}{'kind':<8}{'N':>5}{'lines':>8}"
          f"{'len_px':>8}{'repeat':>8}{'s/frame':>9}{'fail':>6}")
    print('-' * 82)
    for f in fs:
        m = json.loads(str(np.load(f, allow_pickle=True)['meta']))
        print(f"{m['source']:<20}{m['method']:<10}{m['kind']:<8}"
              f"{m['n_frames']:>5}{m['n_lines_med']:>8.0f}"
              f"{m['len_px_med']:>8.1f}{m['repeatability']:>8.3f}"
              f"{m['sec_per_frame']:>9.2f}{m['n_failed']:>6}")
    print('-' * 82)
    print('repeat = median fraction of detected lines surviving a random '
          'homography\n  (rotation +-20 deg, scale 0.8-1.2, slight '
          'perspective); higher is better.')


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--stage', default='detect2d', choices=['detect2d', 'score'])
    ap.add_argument('--sources', default=','.join(SOURCES))
    ap.add_argument('--methods', default='lsd,deeplsd')
    ap.add_argument('--frames', type=int, default=150)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--min-gpu-free', type=int, default=8000)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--threads', type=int, default=2)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--report', action='store_true')
    args = ap.parse_args()
    args.sources = [s for s in args.sources.split(',') if s]
    args.methods = [m for m in args.methods.split(',') if m]

    if args.report:
        report()
        return

    if args.device.startswith('cuda'):
        try:
            import subprocess
            free = int(subprocess.check_output(
                ['nvidia-smi', '--query-gpu=memory.free',
                 '--format=csv,noheader,nounits']).split()[0])
        except Exception:                                         # noqa: BLE001
            sys.exit('could not query the GPU; refusing --device cuda')
        if free < args.min_gpu_free:
            sys.exit(f'GPU has only {free} MiB free (< {args.min_gpu_free}) — '
                     f"refusing to run so someone else's job is not OOM-ed. "
                     f'Use --device cpu.')

    os.makedirs(OUT, exist_ok=True)
    print(f'=== segstudy stage={args.stage} '
          f'{time.strftime("%Y-%m-%d %H:%M:%S")} ===', flush=True)
    if args.stage == 'detect2d':
        stage_detect2d(args)
        report()
    elif args.stage == 'score':
        os.system(f'{sys.executable} {ROOT}/tools/modality_study.py --auto '
                  f'--csv {OUT}/modality_study.csv')


if __name__ == '__main__':
    main()
