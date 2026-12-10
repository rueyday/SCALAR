#!/usr/bin/env python3
"""UNIFIED REFERENCE EXTRACTOR study (2026-11-24, Ruey: "more easy to explain if we have a consistent way of segmenting lines
for query and reference for the three cells with different parameters", "see if it's possible without quality cost").

One recipe for every reference = the Spires one: surface point cloud -> data_prep/outdoor/cloud_edges.py (tiled, crease +
boundary on planar patches) -> grow_lines (data_prep/common/build_lidar_maps_scannetpp_crease.grow) -> segments >= min_len.
Mesh references (ScanNet++ laser mesh, space CAD) are first sampled uniformly into a point cloud.  Only parameters differ
per cell (voxel, planar_r, k, crease_deg, min_len).

    python extract.py scannetpp --arm A --scenes s1,s2,... --out DIR [--procs 6]
"""
import argparse, os, sys, time
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np
from multiprocessing import Pool
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path[:0] = [f'{R}/data_prep/outdoor', f'{R}/data_prep/common']
SCANNET = '/mnt/crucial/scannetpp/data'

# per-arm parameters (Spires shipped = voxel 0.03 (2 cm cache, cells), planar_r 0.06, k 32, crease 35, min_len 0.4)
ARMS = {
    'A': dict(voxel=0.02, planar_r=0.04, k=32, crease_deg=35.0, min_len=0.25),   # Spires recipe scaled to 2 cm
    'B': dict(voxel=0.02, planar_r=None, k=16, crease_deg=35.0, min_len=0.25),   # original planarity
    'C': dict(voxel=0.02, planar_r=0.04, k=32, crease_deg=25.0, min_len=0.25),   # render's crease angle
    'D': dict(voxel=0.03, planar_r=0.06, k=32, crease_deg=35.0, min_len=0.25),   # Spires parameters unscaled
}


def mesh_points(path, voxel, seed=0):
    import open3d as o3d
    m = o3d.io.read_triangle_mesh(path)
    n = int(min(2.5e7, 4.0 * m.get_surface_area() / voxel ** 2))      # ~4 samples per voxel face
    o3d.utility.random.seed(seed)
    return np.asarray(m.sample_points_uniformly(n).points)


def lines_from_points(X, p):
    from cloud_edges import cloud_edges, edge_set, grow_lines
    Xv, E = cloud_edges(X, None, voxel=p['voxel'], planar_r=p['planar_r'], k=p['k'], crease_deg=p['crease_deg'])
    L = grow_lines(edge_set(Xv, E, ('crease', 'boundary')), p['voxel'], p['voxel'] / 0.03, min_len=p['min_len'])
    return L.astype(np.float32), dict(n_vox=int(len(Xv)), n_crease=int(E['crease'].sum()), n_boundary=int(E['boundary'].sum()))


def job(t):
    cell, arm, sc, out = t
    f = f'{out}/{sc}.npz'
    if os.path.exists(f):
        return sc, 'exists'
    t0 = time.time(); p = ARMS[arm]
    if cell == 'scannetpp':
        X = mesh_points(f'{SCANNET}/{sc}/scans/mesh_aligned_0.05.ply', p['voxel'])
    L, st = lines_from_points(X, p)
    np.savez_compressed(f, lines=L, arm=arm, **{k: str(v) for k, v in p.items()}, **st)
    return sc, f'{len(L)} lines {st} {time.time() - t0:.0f}s'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cell', choices=['scannetpp'])
    ap.add_argument('--arm', required=True)
    ap.add_argument('--scenes', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--procs', type=int, default=6)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    sc = open(a.scenes).read().split() if os.path.exists(a.scenes) else a.scenes.split(',')
    with Pool(a.procs) as pool:
        for s, msg in pool.imap_unordered(job, [(a.cell, a.arm, s, a.out) for s in sc]):
            print(s, msg, flush=True)


if __name__ == '__main__':
    main()
