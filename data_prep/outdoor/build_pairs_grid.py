#!/usr/bin/env python3
"""build_pairs_grid.py -- Oxford Spires submap cell with a reference cut into fixed D x D m windows, each built
directly from the site's TLS cloud.

    python data_prep/outdoor/build_pairs_grid.py --size 60 --out test_data/spires/pairs_grid60      # first build (original detector, v1m merge)
    python data_prep/outdoor/build_pairs_grid.py --planar_r 0.06 --k 32 --cells_only                # extract cells, print window sizes
    python data_prep/outdoor/build_pairs_grid.py --planar_r 0.06 --k 32 --size 30 --merge none      # -> pairs_grid30_pr6k32_none

2026-11-06 (2): lines are extracted once per 15 m CELL (+ halo) and cached (test_data/spires/ref_cells_<tag>_c15/); a window
is a union of cells, merged per window (--merge v1m) or not (--merge none). --planar_r/--k select the cloud_edges
variant (planar_r 0.06, k 32 recovers window frames / reveals / doors that the original detector drops).

Ruey 2026-11-06: "constructed directly from inputs (don't use a strict line count, a rough distance is good enough)".
1. Windows: per site, a square XY grid of --size m anchored at the min corner of the union of the site's walk areas
   (pipeline.walk_area = GT trajectory box + 30 m, the region the per-walk references already covered); a window is
   built when it intersects some walk area. z = the union's z range.
2. Lines per window = exactly the per-walk reference recipe, applied to the window: the 2 cm site TLS cache cropped to
   the window + --halo m (pipeline.tls_site), cloud_edges crease + boundary at 3 cm, grow_lines (>= 0.4 m)
   (= pipeline.ref_tls), then the reference merge of ref_v1m (merge_study.Merger, ang 10, seed, median) with the SAME
   absolute tol / gap as the per-walk merge (1% / 2% of the site's median walk extent). Lines are kept when their
   midpoint is inside the window (the halo only stops edges being cut at the border). No line count anywhere;
   D = 60 m was chosen from the line density (47 windows over the pooled site maps: median ~900 lines, p90 ~2300,
   2 above 4000).
3. Pairs: as build_pairs_tiles.py -- every usable quarter query map (77) with every window holding >= --min_cover
   of its GT-aligned segment midpoints (default 10%); query maps are NOT split (a map over 4000 is subsampled by the
   evaluator as everywhere else).
Output: <out>/tiles/<site>.npz (lines, tile, boxes: same format as build_pairs_tiles), <out>/spires_submap/
<quarter>__t<k>.npz, <out>/summary.json.
"""
import argparse, glob, json, os, sys
from multiprocessing import Pool
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [f'{R}/data_prep/common', f'{R}/data_prep/outdoor']
import numpy as np
from line_prep import segments_to_plucker, extent
from merge_study import Merger
import build_pairs_tiles as BT

SP = f'{R}/test_data/spires'
MERGE = BT.MERGE


def walks_of(site):
    return sorted(os.path.basename(d) for d in glob.glob(f'{SP}/seq/2024-*{site}*')
                  if '__q' not in d and os.path.exists(f'{d}/gt_tum.txt'))


def walk_area(seq, margin=30.0):                      # = pipeline.walk_area
    g = np.loadtxt(f'{SP}/seq/{seq}/gt_tum.txt')[:, 1:4]
    return g.min(0) - margin, g.max(0) + margin


def cell_job(task):
    """Raw lines (no merge) of one CELL x CELL m cell: TLS crop + halo -> cloud_edges -> grow_lines, midpoints in cell."""
    site, key, box, zlo, zhi, halo, planar_r, k = task
    from cloud_edges import cloud_edges, edge_set, grow_lines
    X = np.load(f'{SP}/tls/{site}_2cm.npy', mmap_mode='r')
    lo, hi = box[0] - halo, box[1] + halo
    keep = np.zeros(len(X), bool)
    for i in range(0, len(X), 20_000_000):            # chunked crop of the memory-mapped cloud
        c = np.asarray(X[i:i + 20_000_000])
        keep[i:i + len(c)] = ((c[:, 0] > lo[0]) & (c[:, 0] < hi[0]) & (c[:, 1] > lo[1]) & (c[:, 1] < hi[1]) &
                              (c[:, 2] > zlo) & (c[:, 2] < zhi))
    P = np.asarray(X[keep], np.float64)
    if len(P) < 1000:
        return key, np.zeros((0, 6)), int(len(P))
    Xv, E = cloud_edges(P, None, voxel=0.03, planar_r=planar_r, k=k)
    L = grow_lines(edge_set(Xv, E, ('crease', 'boundary')), 0.03, 1.0, min_len=0.4).astype(float)
    mid = (L[:, :2] + L[:, 3:5]) / 2
    return key, L[np.all((mid >= box[0]) & (mid < box[1]), 1)], int(len(P))


def merge_window(L, tol_abs, gap_abs):
    """ref_v1m merge (ang 10, seed, median) at the per-walk merge's ABSOLUTE tol / gap."""
    if len(L) < 2:
        return L
    m = Merger(L[:, :3], L[:, 3:], {'m': None})
    v = dict(MERGE, tol=tol_abs / m.ext, gap=gap_abs / m.ext)
    A, B = Merger(L[:, :3], L[:, 3:], {'m': v})(v)
    return np.hstack([A, B])


def site_cells(site, a, cdir):
    """Cached raw cell lines for a site: lines (N,6), cell (N,2) integer cell index, origin (2,), z range."""
    f = f'{cdir}/{site}.npz'
    if os.path.exists(f):
        return dict(np.load(f))
    walks = walks_of(site)
    areas = [walk_area(w) for w in walks]
    ulo = np.min([lo for lo, _ in areas], 0); uhi = np.max([hi for _, hi in areas], 0)
    nx, ny = np.ceil((uhi[:2] - ulo[:2]) / a.cell).astype(int)
    tasks = []
    for ix in range(nx):
        for iy in range(ny):
            b = np.stack([ulo[:2] + a.cell * np.array([ix, iy]), ulo[:2] + a.cell * np.array([ix + 1, iy + 1])])
            if any(np.all(b[0] < hi[:2]) and np.all(b[1] > lo[:2]) for lo, hi in areas):
                tasks.append((site, (ix, iy), b, ulo[2], uhi[2], a.halo, a.planar_r, a.k))
    Ls, Cs = [], []
    with Pool(a.procs) as p:
        for key, L, npts in p.imap_unordered(cell_job, tasks):
            Ls.append(L); Cs.append(np.tile(key, (len(L), 1)))
            print(site, key, npts, len(L), flush=True)
    ext_walk = float(np.median([extent(segments_to_plucker(L[:, :3], L[:, 3:]))
                                for L in [np.load(f'{SP}/ref/{w}__tls.npz')['lines'].astype(float) for w in walks]]))
    d = dict(lines=np.concatenate(Ls), cell=np.concatenate(Cs).astype(int), origin=ulo[:2], ext_walk=ext_walk,
             n_cells=len(tasks))
    np.savez_compressed(f, **d)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--size', type=float, default=60.0, help='window size (m), a multiple of --cell')
    ap.add_argument('--cell', type=float, default=15.0, help='extraction cell (m); windows are unions of cells')
    ap.add_argument('--halo', type=float, default=2.0)
    ap.add_argument('--planar_r', type=float, default=None, help='cloud_edges planar_r (None = original detector)')
    ap.add_argument('--k', type=int, default=16, help='cloud_edges k')
    ap.add_argument('--merge', choices=['v1m', 'none'], default='v1m')
    ap.add_argument('--out', default=None)
    ap.add_argument('--cells_dir', default=None, help='cache of raw cell lines (shared by size / merge arms)')
    ap.add_argument('--min_cover', type=float, default=0.10)
    ap.add_argument('--procs', type=int, default=3)
    ap.add_argument('--cells_only', action='store_true', help='extract the cells and print window line counts')
    a = ap.parse_args()
    tag = 'orig' if a.planar_r is None else f'pr{int(round(a.planar_r * 100))}k{a.k}'
    cdir = a.cells_dir or f'{SP}/ref_cells_{tag}_c{int(a.cell)}'
    os.makedirs(cdir, exist_ok=True)
    if a.cells_only:
        for site in BT.SITES:
            d = site_cells(site, a, cdir)
            for D in (30, 45, 60):
                w = np.floor(d['cell'] * a.cell / D).astype(int)
                _, n = np.unique(w, axis=0, return_counts=True)
                print(f'{site} D={D}: windows {len(n)} lines med {np.median(n):.0f} p90 {np.percentile(n, 90):.0f} '
                      f'max {n.max()} >4000 {(n > 4000).sum()}', flush=True)
        return
    out = a.out or f'{SP}/pairs_grid{int(a.size)}_{tag}_{a.merge}'
    os.makedirs(f'{out}/tiles', exist_ok=True); os.makedirs(f'{out}/spires_submap', exist_ok=True)
    summary = dict(size=a.size, cell=a.cell, halo=a.halo, planar_r=a.planar_r, k=a.k, merge=a.merge,
                   min_cover=a.min_cover, sites={}, queries=[])
    for site in BT.SITES:
        tf = f'{out}/tiles/{site}.npz'
        if not os.path.exists(tf):
            d = site_cells(site, a, cdir)
            w = np.floor(d['cell'] * a.cell / a.size).astype(int)
            keys = np.unique(w, axis=0)
            lines, tile, boxes = [], [], []
            for j, key in enumerate(keys):
                L = d['lines'][np.all(w == key, 1)]
                if a.merge == 'v1m':
                    L = merge_window(L, MERGE['tol'] * float(d['ext_walk']), MERGE['gap'] * float(d['ext_walk']))
                lines.append(L); tile.append(np.full(len(L), j))
                boxes.append(np.stack([d['origin'] + a.size * key, d['origin'] + a.size * (key + 1)]))
            np.savez_compressed(tf, lines=np.concatenate(lines), tile=np.concatenate(tile).astype(int), boxes=np.stack(boxes))
        T = np.load(tf); n = np.bincount(T['tile'])
        summary['sites'][site] = dict(n_windows=int(len(n)), lines=[int(n.min()), int(np.median(n)), int(n.max())],
                                      n_lines=int(n.sum()))
        print(site, summary['sites'][site], flush=True)
    files = [f for f in sorted(glob.glob(f'{BT.SRC}/*.npz')) if bool(np.load(f)['usable'])]
    tasks = [(f, f'{out}/tiles/{BT.site_of(f)}.npz', out, a.min_cover, 10 ** 9) for f in files]   # no query split
    with Pool(4) as p:
        for rs in p.imap(BT.pair_job, tasks):
            for r in rs:
                summary['queries'].append(r)
                print(r['pid'], r['n_q'], 'windows', [(x['tile'], round(x['cover'], 2), x['n_ref'], x['gt_corr']) for x in r['pairs']], flush=True)
    json.dump(summary, open(f'{out}/summary.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
