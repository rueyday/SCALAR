"""The ScanNet++ MESH-CREASE reference (data_prep/common/build_lidar_maps_scannetpp_crease.py: crease edges of the laser mesh,
dihedral > 35 deg -> voxel 3 cm -> PCA seed + grow + colinear extension) applied OUTDOORS (Ruey 2026-11-27: "the crease is
reasonable, can you show me how good this method is outdoor"). Spires has no mesh, only the TLS cloud, so each 15 m cell
(+2 m halo, as extract_cells.py) is meshed first: TLS 2 cm cache -> voxel MESH_VOX -> normals (kNN 30) -> Poisson (depth from the
cell size so the grid is ~MESH_VOX) -> vertices farther than 2*MESH_VOX from any input point removed (no hallucinated surface).
Then crease_points + grow with the ScanNet++ defaults unchanged. Output test_data/spires/variants_src/<tag>/<site>.npz (`lines`).
    python research/studies/spires_ref/extract_cells_mesh.py <tag> [--mesh_vox 0.04] [--procs 3] [--sites a,b] [--cells N]"""
import argparse, os, sys, time
from multiprocessing import Pool
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np
R = "/home/rueyday/scale-aware-cross-modal-registration"
sys.path[:0] = [f'{R}/data_prep/common', f'{R}/data_prep/outdoor']
from build_pairs_grid import walks_of, walk_area, SP
import build_lidar_maps_scannetpp_crease as C
SITES = ('keble-college', 'observatory-quarter', 'blenheim-palace', 'christ-church', 'bodleian-library')


def cell_job(task):
    site, key, box, zlo, zhi, a = task
    import open3d as o3d
    t0 = time.time()
    X = np.load(f'{SP}/tls/{site}_2cm.npy', mmap_mode='r')
    lo, hi = box[0] - 2.0, box[1] + 2.0
    keep = np.zeros(len(X), bool)
    for i in range(0, len(X), 20_000_000):
        c = np.asarray(X[i:i + 20_000_000])
        keep[i:i + len(c)] = ((c[:, 0] > lo[0]) & (c[:, 0] < hi[0]) & (c[:, 1] > lo[1]) & (c[:, 1] < hi[1]) & (c[:, 2] > zlo) & (c[:, 2] < zhi))
    P = np.asarray(X[keep][:, :3], np.float64)
    if len(P) < 1000:
        return key, np.zeros((0, 6)), {}
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P)).voxel_down_sample(a.mesh_vox)
    pc.estimate_normals(o3d.geometry.KDTreeSearchParamKNN(30))
    pc.orient_normals_consistent_tangent_plane(10) if a.orient else None
    ext = float(np.max(np.asarray(pc.points).max(0) - np.asarray(pc.points).min(0)))
    depth = int(np.clip(np.ceil(np.log2(ext / a.mesh_vox)), 6, 11))
    m, _ = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pc, depth=depth)
    V = np.asarray(m.vertices)
    d = np.asarray(pc.compute_point_cloud_distance(o3d.geometry.PointCloud(o3d.utility.Vector3dVector(V)))) if False else None
    from scipy.spatial import cKDTree
    far = cKDTree(np.asarray(pc.points)).query(V, distance_upper_bound=2 * a.mesh_vox)[0] > 2 * a.mesh_vox
    m.remove_vertices_by_mask(far); m.remove_degenerate_triangles(); m.remove_unreferenced_vertices()
    Q = C.crease_points(m, a.dihedral, a.voxel)
    info = dict(pts=len(pc.points), depth=depth, tris=len(m.triangles), crease=len(Q))
    if len(Q) < 100:
        return key, np.zeros((0, 6)), info
    Q = np.asarray(o3d.geometry.PointCloud(o3d.utility.Vector3dVector(Q)).voxel_down_sample(a.voxel).points)
    L = C.grow(Q, 0.12, 12, 3.0, 0.04, 0.15, 0.25, a.max_len).astype(float)
    mid = (L[:, :2] + L[:, 3:5]) / 2
    L = L[np.all((mid >= box[0]) & (mid < box[1]), 1)]
    info.update(lines=len(L), s=round(time.time() - t0))
    return key, L, info


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument('tag'); ap.add_argument('--mesh_vox', type=float, default=0.04)
    ap.add_argument('--dihedral', type=float, default=35.0); ap.add_argument('--voxel', type=float, default=0.03)
    ap.add_argument('--max_len', type=float, default=12.0); ap.add_argument('--orient', type=int, default=0)
    ap.add_argument('--procs', type=int, default=3); ap.add_argument('--sites', default=','.join(SITES))
    ap.add_argument('--cells', type=int, default=0, help='test: only the first N cells of the first site, print info')
    a = ap.parse_args()
    out = f'{SP}/variants_src/{a.tag}'; os.makedirs(out, exist_ok=True)
    for site in a.sites.split(','):
        if os.path.exists(f'{out}/{site}.npz') and not a.cells: continue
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
        if a.cells:
            tasks = tasks[len(tasks) // 2: len(tasks) // 2 + a.cells]
        Ls = []
        with Pool(a.procs) as p:
            for key, L, info in p.imap_unordered(cell_job, tasks):
                Ls.append(L)
                if a.cells: print(key, info, flush=True)
        if a.cells:
            np.savez_compressed(f'{out}/test_{site}.npz', lines=np.concatenate(Ls).astype(np.float32)); break
        L = np.concatenate(Ls) if Ls else np.zeros((0, 6))
        np.savez_compressed(f'{out}/{site}.npz', lines=L.astype(np.float32))
        print(site, len(tasks), 'cells', len(L), 'lines', f'{time.time() - t0:.0f}s', flush=True)
