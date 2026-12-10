#!/usr/bin/env python3
"""build_pairs_tiles.py -- Oxford Spires submap cell with a TILED reference that never exceeds the 4000-line cap.

    python data_prep/outdoor/build_pairs_tiles.py --ref test_data/spires/ref_v1m --out test_data/spires/pairs_tiles4k

Ruey 2026-11-06: separate the reference from the walks completely.
1. Site map: per site (keble-college, observatory-quarter, blenheim-palace, bodleian-library, christ-church) the
   walks' reference lines (<ref>/<walk>__tls.npz, all in the site's TLS frame) are pooled and de-duplicated with the
   reference merge rule of ref_v1m (merge_study.Merger, ang 10, seed linkage, median representative). The rule's
   tol / gap are fractions of a WALK's extent (1% / 2%); here they are applied as the same absolute distances
   (fractions of the median walk extent of that site), so pooling does not loosen the merge.
2. Tiles: the site map is split top-down (XY, at the median midpoint along the longer side of the cell) until every
   tile holds <= --max_lines lines; a line belongs to the tile containing its midpoint. Tiles partition the site and
   do not depend on any query.
3. Pairs: every usable time-quarter query map (the 77 of pairs_best_cap4000_all/spires_submap; full walks are not
   used) is paired with every tile that holds >= --min_cover of the query's footprint = the fraction of its
   GT-aligned segment midpoints inside the tile's XY cell (default 10%, Ruey 2026-11-06). A query map over
   --max_lines (4 of 77) is first split the same way in its own frame (3D midpoints, no GT) into pieces
   <quarter>__p<j>, so NO map of the cell exceeds the cap (Ruey 2026-11-06). Query map, GT Sim(3), perp
   and usable are copied; r1/r2 = the tile's lines; qi/ri recomputed with space_common.gt_corr.
Output: <out>/tiles/<site>.npz (lines, tile, boxes), <out>/spires_submap/<quarter>__t<k>.npz (+ tile, cover),
<out>/summary.json (every query x tile coverage, so other thresholds can be read off without a rebuild).
"""
import argparse, glob, json, os, sys
from multiprocessing import Pool
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [f'{R}/data_prep/common', f'{R}/data_prep/outdoor']
import numpy as np
from space_common import apply, gt_corr
from line_prep import segments_to_plucker, extent
from merge_study import Merger

SRC = f'{R}/test_data/spires/pairs_best_cap4000_all/spires_submap'
SITES = ('keble-college', 'observatory-quarter', 'blenheim-palace', 'bodleian-library', 'christ-church')
MERGE = dict(ang=10, tol=0.01, gap=0.02, link='seed', rep='median')   # = outdoor_refs.MERGE (arm v1m)


def site_of(name):
    return next(s for s in SITES if s in name)


def site_map(site, ref):
    walks = sorted(glob.glob(f'{ref}/*{site}*__tls.npz'))
    Ls = [np.load(w)['lines'].astype(float) for w in walks]
    ext_walk = float(np.median([extent(segments_to_plucker(L[:, :3], L[:, 3:])) for L in Ls]))
    L = np.concatenate(Ls)
    m = Merger(L[:, :3], L[:, 3:], {'m': None})          # extent only; candidates are built below with the site radius
    v = dict(MERGE, tol=MERGE['tol'] * ext_walk / m.ext, gap=MERGE['gap'] * ext_walk / m.ext)
    A, B = Merger(L[:, :3], L[:, 3:], {'m': v})(v)
    return np.hstack([A, B]), dict(walks=[os.path.basename(w) for w in walks], n_pooled=int(len(L)),
                                   n_site=int(len(A)), ext_walk=ext_walk)


def split(mid, idx, box, cap, out):
    if len(idx) <= cap:
        out.append((idx, box)); return
    ax = int(np.argmax(box[1] - box[0]))
    c = float(np.median(mid[idx, ax]))
    lo = idx[mid[idx, ax] < c]; hi = idx[mid[idx, ax] >= c]
    if len(lo) == 0 or len(hi) == 0:                       # identical coordinates: cannot split further
        out.append((idx, box)); return
    b1, b2 = box.copy(), box.copy(); b1[1, ax] = c; b2[0, ax] = c
    split(mid, lo, b1, cap, out); split(mid, hi, b2, cap, out)


def tiles_of(L, cap):
    mid = (L[:, :2] + L[:, 3:5]) / 2
    box = np.stack([mid.min(0) - 1e-6, mid.max(0) + 1e-6])
    out = []
    split(mid, np.arange(len(L)), box, cap, out)
    tile = np.empty(len(L), int)
    for k, (idx, _) in enumerate(out):
        tile[idx] = k
    return tile, np.stack([b for _, b in out])            # (T, 2, 2) XY boxes


def query_pieces(Q, cap):
    """A query map over the cap is split the same way, in its OWN frame (3D midpoints, no GT): index sets <= cap."""
    if len(Q) <= cap:
        return [np.arange(len(Q))]
    mid = (Q[:, :3] + Q[:, 3:6]) / 2
    out = []

    def rec(idx):
        if len(idx) <= cap:
            out.append(np.sort(idx)); return
        ext = mid[idx].max(0) - mid[idx].min(0)
        ax = int(np.argmax(ext)); c = float(np.median(mid[idx, ax]))
        lo, hi = idx[mid[idx, ax] < c], idx[mid[idx, ax] >= c]
        if len(lo) == 0 or len(hi) == 0:
            out.append(np.sort(idx)); return
        rec(lo); rec(hi)
    rec(np.arange(len(Q)))
    return out


def pair_job(task):
    f, tf, out, min_cover, cap = task
    g0 = dict(np.load(f, allow_pickle=True))
    pid0 = os.path.basename(f)[:-4]
    Q = np.c_[g0['q1'], g0['q2']].astype(float)
    pieces = query_pieces(Q, cap)
    res = []
    for j, ix in enumerate(pieces):
        g = dict(g0, q1=g0['q1'][ix], q2=g0['q2'][ix])
        res.append(_pair_one(g, pid0 if len(pieces) == 1 else f'{pid0}__p{j}', tf, out, min_cover))
    return res


def _pair_one(g, pid, tf, out, min_cover):
    T = np.load(tf)
    L, tile, boxes = T['lines'], T['tile'], T['boxes']
    Mt = apply(np.c_[g['q1'], g['q2']].astype(float), float(g['s_gt']), np.asarray(g['R_gt']),
               np.asarray(g['t_gt']).reshape(3))
    mid = (Mt[:, :2] + Mt[:, 3:5]) / 2
    cover = [float(np.mean(np.all((mid >= b[0]) & (mid < b[1]), 1))) for b in boxes]
    rows = []
    for k, c in enumerate(cover):
        if c < min_cover:
            continue
        Lk = L[tile == k]
        qs, rs = [], []
        for i in range(0, len(Mt), 256):
            q, r = gt_corr(Mt[i:i + 256], Lk, perp=float(g['perp']))
            qs.append(q + i); rs.append(r)
        h = dict(g, r1=Lk[:, :3], r2=Lk[:, 3:6], qi=np.concatenate(qs).astype(int), ri=np.concatenate(rs).astype(int),
                 tile=k, cover=c)
        np.savez_compressed(f'{out}/spires_submap/{pid}__t{k}.npz', **h)
        rows.append(dict(tile=k, cover=c, n_ref=int(len(Lk)), n_q=int(len(Mt)), gt_corr=int(len(h['qi'])),
                         gt_q_lines=int(len(np.unique(h['qi'])))))
    return dict(pid=pid, site=site_of(pid), usable=bool(g['usable']), n_q=int(len(Mt)), cover=cover, pairs=rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ref', default=f'{R}/test_data/spires/ref_v1m')
    ap.add_argument('--out', default=f'{R}/test_data/spires/pairs_tiles4k')
    ap.add_argument('--max_lines', type=int, default=4000)
    ap.add_argument('--min_cover', type=float, default=0.10)
    ap.add_argument('--procs', type=int, default=4)
    a = ap.parse_args()
    os.makedirs(f'{a.out}/tiles', exist_ok=True); os.makedirs(f'{a.out}/spires_submap', exist_ok=True)
    summary = dict(max_lines=a.max_lines, min_cover=a.min_cover, ref=a.ref, sites={}, queries=[])
    for site in SITES:
        tf = f'{a.out}/tiles/{site}.npz'
        if not os.path.exists(tf):
            L, info = site_map(site, a.ref)
            tile, boxes = tiles_of(L, a.max_lines)
            np.savez_compressed(tf, lines=L, tile=tile, boxes=boxes, **{k: v for k, v in info.items() if k != 'walks'})
            json.dump(info, open(tf[:-4] + '.json', 'w'))
        T = np.load(tf); n = np.bincount(T['tile'])
        summary['sites'][site] = dict(json.load(open(tf[:-4] + '.json')), n_tiles=int(len(n)),
                                      tile_lines=[int(n.min()), int(np.median(n)), int(n.max())])
        print(site, summary['sites'][site], flush=True)
    files = [f for f in sorted(glob.glob(f'{SRC}/*.npz')) if bool(np.load(f)['usable'])]
    tasks = [(f, f'{a.out}/tiles/{site_of(f)}.npz', a.out, a.min_cover, a.max_lines) for f in files]
    with Pool(a.procs) as p:
        for rs in p.imap(pair_job, tasks):
            for r in rs:
                summary['queries'].append(r)
                print(r['pid'], r['n_q'], 'tiles', [(x['tile'], round(x['cover'], 2), x['gt_corr']) for x in r['pairs']], flush=True)
    json.dump(summary, open(f'{a.out}/summary.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
