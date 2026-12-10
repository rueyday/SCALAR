"""External 3D line extractors on the ScanNet++ laser mesh, for research/studies/scannetpp_ref_study.py (stage 4 arms).

    OMP_NUM_THREADS=4 python research/studies/scannetpp_ext_lines.py --arm f3d [--only <scene>]

Each arm writes evaluation/scannetpp_ref_study/ext/<arm>/<scene>.npz: lines (N,6) [A;B] in the mesh frame, sec.
  f3d        plane contours: Lu et al. 2019 "Fast 3D line segment detection from unorganized point cloud"
             (github.com/xiaohulugo/3DLineDetection, built in ~/linetools; main() takes argv); final merged lines
  f3d_raw    the same run, per-plane lines BEFORE its post-processing merge (planes.obj)
  hough_c20  iterative 3D Hough (Dalitz et al. 2017, github.com/cdalitz/hough-3d-lines) on the crease-20 edge points;
             infinite lines -> segments by splitting the nearest-assigned points at gaps > GAP
Input cloud for f3d = mesh vertices at 2 cm (the 0.05 mesh is ~1 cm-dense on edges).
"""
import argparse
import os
import subprocess
import sys
import tempfile
import time

import numpy as np

R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXT = f"{R}/evaluation/scannetpp_ref_study/ext"
MESH = "/mnt/crucial/scannetpp/data/{}/scans/mesh_aligned_0.05.ply"
F3D = "/home/rueyday/linetools/3DLineDetection/build/src/LineFromPointCloud"
HOUGH = "/home/rueyday/linetools/hough-3d-lines/hough3dlines"
MIN_LEN, GAP = 0.25, 0.3


def read_obj_lines(path):
    V = [list(map(float, l.split()[1:4])) for l in open(path) if l.startswith("v ")]
    V = np.asarray(V, float).reshape(-1, 6) if V else np.zeros((0, 6))
    return V


def keep_long(L):
    return L[np.linalg.norm(L[:, 3:] - L[:, :3], axis=1) >= MIN_LEN]


def run_f3d(sc, tmp):
    import open3d as o3d
    m = o3d.io.read_triangle_mesh(MESH.format(sc))
    pc = o3d.geometry.PointCloud(m.vertices).voxel_down_sample(0.02)
    np.savetxt(f"{tmp}/pts.txt", np.asarray(pc.points), fmt="%.4f")
    subprocess.run([F3D, f"{tmp}/pts.txt", f"{tmp}/out_", "20"], check=True, stdout=subprocess.DEVNULL)
    return {"f3d": keep_long(read_obj_lines(f"{tmp}/out_lines.obj")),
            "f3d_raw": keep_long(read_obj_lines(f"{tmp}/out_planes.obj"))}


def run_hough(sc, tmp):
    import open3d as o3d
    from scannetpp_ref_study import edge_points
    P = edge_points(sc, "c20")
    P = np.asarray(o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P)).voxel_down_sample(0.03).points)
    np.savetxt(f"{tmp}/pts.csv", P, fmt="%.4f", delimiter=",")
    out = subprocess.run([HOUGH, "-raw", "-dx", "0.06", "-minvotes", "12", f"{tmp}/pts.csv"], check=True,
                         capture_output=True, text=True).stdout
    H = np.array([list(map(float, l.split()[:6])) for l in out.splitlines() if len(l.split()) >= 7 and l[0] != "#"])
    if not len(H):
        return {"hough_c20": np.zeros((0, 6))}
    a, b = H[:, :3], H[:, 3:6] / np.linalg.norm(H[:, 3:6], axis=1, keepdims=True)
    # nearest line per point (within 2 cm-voxel tolerance), then split each line's points at gaps
    own, dmin = np.zeros(len(P), int), np.full(len(P), np.inf)
    for k in range(len(a)):         # running argmin: a points x lines matrix OOMs on large scenes
        d = np.linalg.norm(np.cross(P - a[k], b[k]), axis=1)
        own[d < dmin] = k; dmin = np.minimum(dmin, d)
    ok = dmin < 0.06
    segs = []
    for k in range(len(a)):
        t = np.sort((P[ok & (own == k)] - a[k]) @ b[k])
        if len(t) < 12:
            continue
        cut = np.nonzero(np.diff(t) > GAP)[0]
        for lo, hi in zip(np.r_[0, cut + 1], np.r_[cut, len(t) - 1]):
            if hi - lo + 1 >= 8:
                segs.append(np.r_[a[k] + t[lo] * b[k], a[k] + t[hi] * b[k]])
    return {"hough_c20": keep_long(np.asarray(segs).reshape(-1, 6))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["f3d", "hough"], required=True)
    ap.add_argument("--only", default="")
    ap.add_argument("--shard", default="0/1", help="k/n: every n-th scene from k")
    a = ap.parse_args()
    k, n = map(int, a.shard.split("/"))
    scenes = [a.only] if a.only else open(f"{EXT}/scenes158.txt").read().split()[k::n]
    outs = ["f3d", "f3d_raw"] if a.arm == "f3d" else ["hough_c20"]
    for sc in scenes:
        if all(os.path.exists(f"{EXT}/{o}/{sc}.npz") for o in outs):
            continue
        t0 = time.time()
        with tempfile.TemporaryDirectory(dir="/home/rueyday/linetools") as tmp:
            res = (run_f3d if a.arm == "f3d" else run_hough)(sc, tmp)
        sec = time.time() - t0
        for o, L in res.items():
            os.makedirs(f"{EXT}/{o}", exist_ok=True)
            np.savez(f"{EXT}/{o}/{sc}.npz", lines=L.astype(np.float32), sec=sec)
        print(sc, {o: len(L) for o, L in res.items()}, f"{sec:.0f}s", flush=True)


if __name__ == "__main__":
    main()
