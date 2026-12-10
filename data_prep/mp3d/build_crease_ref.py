#!/usr/bin/env python3
"""MP3D reference = mesh CREASE lines, the ScanNet++ recipe (build_lidar_maps_scannetpp_crease.py: dihedral > 35 deg -> voxel 3 cm
-> PCA seed + grow, >= 0.25 m), on the house mesh with duplicate vertices merged (the habitat GLB is split per material).
    python build_crease_ref.py --houses a,b [--procs 4]  -> evaluation/mp3d/ref/<house>__crease.npz
"""
import argparse, os, sys
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '2')
import numpy as np
from multiprocessing import Pool
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, f'{R}/data_prep/common')
from build_lidar_maps_scannetpp_crease import grow


def crease_points(V, F, dihedral):
    """Vectorised build_lidar_maps_scannetpp_crease.crease_points (same rule: manifold edges, |n1.n2| < cos(dihedral)); the dict version
    OOM-killed 4 parallel MP3D houses (millions of faces)."""
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    E = np.sort(np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], axis=1); fi = np.tile(np.arange(len(F)), 3)
    o = np.lexsort((E[:, 1], E[:, 0])); E, fi = E[o], fi[o]
    same = np.all(E[1:] == E[:-1], axis=1)
    start = np.r_[True, ~same]; grp = np.cumsum(start) - 1; cnt = np.bincount(grp)
    first = np.flatnonzero(start); two = first[cnt == 2]
    keep = np.abs((n[fi[two]] * n[fi[two + 1]]).sum(1)) < np.cos(np.deg2rad(dihedral))
    A, B = V[E[two[keep], 0]], V[E[two[keep], 1]]
    # MP3D habitat meshes are decimated (edges up to metres): sample each crease edge every STEP (ScanNet++ Faro edges are ~6 mm, where
    # endpoints + midpoint already were this dense)
    k = np.maximum(2, np.ceil(np.linalg.norm(B - A, axis=1) / STEP).astype(int) + 1)
    t = np.concatenate([np.linspace(0, 1, x) for x in k]); e = np.repeat(np.arange(len(A)), k)
    return A[e] + t[:, None] * (B[e] - A[e])
OUT = f'{R}/evaluation/mp3d/ref'
STEP = 0.03
MAX_PTS = 1500000   # ScanNet++ uses 250k for one room; MP3D houses are up to ~80 m across


DIH = float(os.environ.get('CREASE_DEG', '35'))   # 35 = the ScanNet++ recipe; other angles -> <house>__crease<deg>.npz (diverse set)


def one(h):
    import trimesh, open3d as o3d
    out = f'{OUT}/{h}__crease.npz' if DIH == 35 else f'{OUT}/{h}__crease{DIH:g}.npz'
    if os.path.exists(out):
        return h, 'exists'
    m = trimesh.load(os.path.expanduser(f'~/mp3d_tex/{h}/{h}.glb'), skip_materials=True).to_geometry()   # textured to_geometry builds a huge atlas
    m = trimesh.Trimesh(m.vertices, m.faces, process=False); m.merge_vertices(merge_tex=True, merge_norm=True, digits_vertex=4)
    P = crease_points(np.asarray(m.vertices, float), np.asarray(m.faces), DIH)
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P)).voxel_down_sample(0.03); P = np.asarray(pc.points)
    if len(P) > MAX_PTS:
        P = P[np.random.default_rng(0).choice(len(P), MAX_PTS, replace=False)]
    S = grow(P, 0.12, 12, 3.0, 0.04, 0.15, 0.25, 12.0)
    np.savez_compressed(out, lines=S, n_points=len(P), method='crease', scene=h)
    return h, f'{len(P)} pts -> {len(S)} lines'


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--houses', required=True); ap.add_argument('--procs', type=int, default=4)
    a = ap.parse_args(); os.makedirs(OUT, exist_ok=True)
    with Pool(a.procs) as p:
        for h, r in p.imap_unordered(one, a.houses.split(',')):
            print(h, r, flush=True)
