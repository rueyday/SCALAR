#!/usr/bin/env python3
"""Real point clouds for the point baselines (TEASER++ FPFH, 3D point ICP) on the current cells (2026-11-06).

    python baselines/solver/build_clouds.py [--procs 4] [--cells ScanNet++,spires_submap,...]
    python baselines/solver/build_clouds.py report

Point methods get genuine clouds, never our lines reduced to points (baselines/PROTOCOL.md):
  query      the SLAM map's own point landmarks, from the SAME map as the pair's lines -- the .db is identified by
             its line count (segments > 5 cm, as data_prep/space/space_common.read_db) equalling the pair's raw query
  reference  the reference sensor's own geometry, used directly (Ruey 2026-11-06): ScanNet++ laser mesh vertices |
             space CAD mesh vertices or the flash LiDAR cloud of the pass | Spires TLS site cloud (2 cm cache)
Both stay in their line maps' frames, so the pair's GT Sim(3) applies unchanged.  Every reference is cropped to the
bounding box of the pair's reference lines (+5% of its diagonal) -- the area the line reference covers -- and
voxelised at 1/400 of that diagonal, capped at MAX_REF points (uniform, seeded).
Sanity per pair: median distance of the GT-mapped query points to the reference cloud / reference diagonal.
Writes evaluation/baseline_clouds/<cell>/<pid>.npz (q, r float32 + db, voxel, sanity); resumable.
"""
import argparse
import glob
import json
import os
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np

R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = f"{R}/evaluation/baseline_clouds"
MAX_REF = 300_000
SPN_MAP_DIRS = ["SPLP", "SPLP_redo_base", "SPLP_easyinit", "SPLP_redo_easyinit", "SPLP_lowtex",
                "SPLP_tune_easyinit_s2", "SPLP_tune_lowtex_s2",          # data_prep/indoor/build_scannetpp_pairs_gt.py
                "SPLP_lm_half", "SPLP_lm_pieces"]                         # q3200 halves / pieces (<scene>h0, <scene>p30, ...)


def read_db(path):
    import msgpack
    with open(path, "rb") as f:
        d = msgpack.unpack(f, raw=False, strict_map_key=False)
    L = np.array([v["pos_w"] for v in d.get("landmarks_line", {}).values()], float).reshape(-1, 6)
    n_lines = int((np.linalg.norm(L[:, 3:] - L[:, :3], axis=1) > 0.05).sum()) if len(L) else 0
    P = np.array([v["pos_w"] for v in d.get("landmarks", {}).values()], float).reshape(-1, 3)
    return P, n_lines


def db_candidates(cell, pid):
    if cell == "ScanNet++":
        return [f"{R}/evaluation/mono_maps/{d}/scannetpp/{pid}.db" for d in SPN_MAP_DIRS]
    if cell.startswith("spires"):
        return sorted(glob.glob(f"{R}/test_data/spires/mono/*/{pid}.db") + glob.glob(f"{R}/test_data/spires/mono_tuned/*/{pid}.db"))
    seq = pid.split("__to__")[0]
    return sorted(glob.glob(f"{R}/test_data/space/mono*/{seq}.db"))


def voxel(P, v):
    k = np.floor(P / v).astype(np.int64)
    _, idx = np.unique(k, axis=0, return_index=True)
    return P[np.sort(idx)]


def crop(P, lo, hi):
    return P[np.all((P >= lo) & (P <= hi), 1)]


def ref_points(cell, pid, lo, hi):
    if cell == "ScanNet++":
        sc = pid[:10]                                         # q3200 halves / pieces (<scene>h0, <scene>p31) share the scene's mesh
        f = f"{R}/evaluation/cell_point_clouds/ref/scannetpp_{sc}.npy"
        if os.path.exists(f):
            return np.load(f)
        import trimesh
        m = trimesh.load(f"/mnt/crucial/scannetpp/data/{sc}/scans/mesh_aligned_0.05.ply", process=False)
        return np.asarray(m.vertices, float)
    if cell.startswith("spires"):
        site = pid.split("__")[0][11:].rsplit("-", 1)[0]
        X = np.load(f"{R}/test_data/spires/tls/{site}_2cm.npy", mmap_mode="r")
        v = float(np.linalg.norm(hi - lo)) / 1.1 / 400       # the final voxel (one() re-voxelises, a no-op here):
        out = []                                             # voxelise per chunk, or a whole-walk crop of the 2 cm
        for i in range(0, len(X), 2_000_000):                # cloud (tens of millions of points) runs out of memory
            c = crop(np.asarray(X[i:i + 2_000_000], float), lo, hi)
            if len(c):
                out.append(voxel(c, v))
        return voxel(np.concatenate(out), v) if out else np.zeros((0, 3))
    model = pid.split("__")[0]
    if cell == "space_cad":                                   # the CAD mesh's own vertices, as ScanNet++'s laser mesh
        return np.load(f"{R}/test_data/space/models/{model}.npz")["vertices"].astype(float)
    other = pid.split("__to__")[1]
    return np.load(f"{R}/test_data/space/ref/{model}__{other}__flash.npz")["points"].astype(float)


def one(p):
    from scipy.spatial import cKDTree
    out = f"{OUT}/{p['cell']}/{p['pid']}.npz"
    if os.path.exists(out):
        return p["cell"], p["pid"], "exists"
    n_q = len(p["M"])
    hit = None
    for db in db_candidates(p["cell"], p["pid"]):
        if os.path.exists(db):
            P, n_lines = read_db(db)
            if n_lines == n_q:
                hit = (db, P); break
    if hit is None:
        return p["cell"], p["pid"], f"no db with {n_q} lines"
    db, Q = hit
    L = p["L"]
    pts = np.vstack([L[:, :3], L[:, 3:]])
    lo, hi = pts.min(0), pts.max(0)
    diag = float(np.linalg.norm(hi - lo))
    lo, hi = lo - 0.05 * diag, hi + 0.05 * diag
    Rp = crop(ref_points(p["cell"], p["pid"], lo, hi), lo, hi)
    vox = diag / 400
    Rp = voxel(Rp, vox)
    if len(Rp) > MAX_REF:
        Rp = Rp[np.sort(np.random.default_rng(zlib.crc32(p["pid"].encode())).choice(len(Rp), MAX_REF, replace=False))]
    Qg = p["s"] * Q @ p["Rg"].T + p["t"]
    sanity = float(np.median(cKDTree(Rp).query(Qg)[0]) / diag) if len(Rp) and len(Q) else float("nan")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez(out[:-4] + ".tmp.npz", q=Q.astype(np.float32), r=Rp.astype(np.float32), db=db, voxel=vox, diag=diag,
             sanity=sanity)
    os.replace(out[:-4] + ".tmp.npz", out)
    return p["cell"], p["pid"], f"q {len(Q)} r {len(Rp)} sanity {sanity:.4f}"


def cmd_build(a):
    sys.path.insert(0, f"{R}/baselines")
    import eval_matchers_real as E
    pairs = [p for p in E._load_pairs_cap4000() if not a.cells or p["cell"] in a.cells.split(",")]
    pairs.sort(key=lambda p: not p["cell"].startswith("spires"))         # the slow, big ones first
    with ProcessPoolExecutor(a.procs) as ex:
        for cell, pid, msg in ex.map(one, pairs):
            if msg != "exists":
                print(cell, pid, msg, flush=True)
    cmd_report(a)


def cmd_report(a):
    rows = {}
    for f in glob.glob(f"{OUT}/*/*.npz"):
        z = np.load(f)
        rows.setdefault(os.path.basename(os.path.dirname(f)), []).append(
            (len(z["q"]), len(z["r"]), float(z["sanity"])))
    for c, v in sorted(rows.items()):
        v = np.array(v)
        print(f"{c:18s} n {len(v):4d}  query pts med {np.median(v[:, 0]):7.0f}  ref pts med {np.median(v[:, 1]):7.0f}  "
              f"GT sanity med {np.nanmedian(v[:, 2]):.4f}  p90 {np.nanpercentile(v[:, 2], 90):.4f}  "
              f">0.05: {(v[:, 2] > 0.05).sum()}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="build", choices=["build", "report"])
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--cells", default="")
    a = ap.parse_args()
    {"build": cmd_build, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
