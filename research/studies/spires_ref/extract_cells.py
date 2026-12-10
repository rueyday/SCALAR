"""Re-extract the Spires TLS reference per 15 m cell (as data_prep/outdoor/build_pairs_grid.py site_cells) with a cloud_edges
VARIANT, for the reference-segmentation study. Output test_data/spires/variants_src/<tag>/<site>.npz (`lines`), the same
layout build_variant.py reads as a site cache.
    python research/studies/spires_ref/extract_cells.py <tag> --planar_r 0.06 --k 32 --crease_deg 20 [--min_len 0.4] [--procs 3]"""
import argparse, os, sys, glob, time
from multiprocessing import Pool
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np
R = "/home/rueyday/scale-aware-cross-modal-registration"
sys.path[:0] = [f'{R}/data_prep/common', f'{R}/data_prep/outdoor']
from build_pairs_grid import walks_of, walk_area, SP

def cell_job(task):
    site, key, box, zlo, zhi, a = task
    from cloud_edges import cloud_edges, edge_set, grow_lines
    X = np.load(f'{SP}/tls/{site}_2cm.npy', mmap_mode='r')
    lo, hi = box[0] - 2.0, box[1] + 2.0
    keep = np.zeros(len(X), bool)
    for i in range(0, len(X), 20_000_000):
        c = np.asarray(X[i:i + 20_000_000])
        keep[i:i + len(c)] = ((c[:, 0] > lo[0]) & (c[:, 0] < hi[0]) & (c[:, 1] > lo[1]) & (c[:, 1] < hi[1]) & (c[:, 2] > zlo) & (c[:, 2] < zhi))
    P = np.asarray(X[keep], np.float64)
    if len(P) < 1000:
        return key, np.zeros((0, 6))
    Xv, E = cloud_edges(P, None, voxel=a.voxel, planar_r=a.planar_r, k=a.k, crease_deg=a.crease_deg, planar_thr=a.planar_thr)
    L = grow_lines(edge_set(Xv, E, tuple(a.edges.split(','))), a.voxel, a.voxel / 0.03, min_len=a.min_len).astype(float)
    mid = (L[:, :2] + L[:, 3:5]) / 2
    return key, L[np.all((mid >= box[0]) & (mid < box[1]), 1)]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument('tag'); ap.add_argument('--planar_r', type=float, default=0.06); ap.add_argument('--k', type=int, default=32)
    ap.add_argument('--crease_deg', type=float, default=35.0); ap.add_argument('--planar_thr', type=float, default=0.02)
    ap.add_argument('--voxel', type=float, default=0.03); ap.add_argument('--min_len', type=float, default=0.4)
    ap.add_argument('--edges', default='crease,boundary'); ap.add_argument('--procs', type=int, default=3)
    a = ap.parse_args()
    out = f'{SP}/variants_src/{a.tag}'; os.makedirs(out, exist_ok=True)
    for site in ('keble-college', 'observatory-quarter', 'blenheim-palace', 'christ-church', 'bodleian-library'):
        if os.path.exists(f'{out}/{site}.npz'): continue
        t0 = time.time()
        areas = [walk_area(w) for w in walks_of(site)]
        ulo = np.min([lo for lo, _ in areas], 0); uhi = np.max([hi for _, hi in areas], 0)
        nx, ny = np.ceil((uhi[:2] - ulo[:2]) / 15.0).astype(int)
        tasks = []
        for ix in range(nx):
            for iy in range(ny):
                b = np.stack([ulo[:2] + 15.0 * np.array([ix, iy]), ulo[:2] + 15.0 * np.array([ix + 1, iy + 1])])
                if any(np.all(b[0] < hi[:2]) and np.all(b[1] > lo[:2]) for lo, hi in areas):
                    tasks.append((site, (ix, iy), b, ulo[2], uhi[2], a))
        Ls = []
        with Pool(a.procs) as p:
            for key, L in p.imap_unordered(cell_job, tasks):
                Ls.append(L)
        L = np.concatenate(Ls) if Ls else np.zeros((0, 6))
        np.savez_compressed(f'{out}/{site}.npz', lines=L.astype(np.float32))
        print(site, len(tasks), 'cells', len(L), 'lines', f'{time.time() - t0:.0f}s', flush=True)
