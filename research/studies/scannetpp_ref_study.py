"""Which laser-reference segmentation suits ScanNet++, and its least redundant form (Ruey 2026-11-04: "do the same for
scannet, see which lidar segmentation has the best alignment, and from that what is the least redundant way of doing
it (no need to merge for scannet and space)").

    OMP_NUM_THREADS=1 python research/studies/scannetpp_ref_study.py run --stage 1 [--every 6] [--procs 4]
    python research/studies/scannetpp_ref_study.py report --stage 1

Stage 1 = the EDGE SET, all grown with the shipped grower (build_lidar_maps_scannetpp_crease.grow, its defaults):
  v1        the shipped reference (evaluation/lidar_maps_scannetpp/<sc>__crease.npz), untouched
  c35       crease edges of the Faro mesh at 35 deg, rebuilt here (reproduction check of v1)
  c10 / c15 / c20 / c25 / c50  dihedral 10 / 15 / 20 / 25 / 50 deg
  c35b      c35 + open mesh boundary edges (one adjacent face: openings, scan borders)
  cloud     the outdoor detector (data_prep/outdoor/cloud_edges: planar crease + planar boundary) on the mesh vertices, 3 cm
Stage 2 = the winner's edge set grown WITHOUT redundancy (data_prep/outdoor/ref_lines_v2: centreline thinning, strongest-
seed-first growing with gap bridging, suppression of parallel twins); no merge / no join pass.
Alignment, per pair under the GT pose (data_prep/outdoor/merge_study.evaluate, benchmark rule, the pair's perp):
  q_cov = query lines with a reference partner / query lines;  r_prec = reference lines that some query line matches /
  reference lines (indoor maps overlap fully, so unmatched reference lines are clutter or unobserved structure);
  GT count; GT-oracle strict (15% inliers, 11 seeds, cap 4000).  Redundancy census per reference: share of segments
  with a parallel (< 5 deg) overlapping twin < 5 cm / 5-15 cm away, and collinear fragments (gap < 0.5 m).
Every 6th of the 948 pairs (158) by default; one JSON per pair under evaluation/scannetpp_ref_study/.
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np

R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PAIRS = f"{R}/evaluation/pairs_gt/scannetpp"
OUT = f"{R}/evaluation/scannetpp_ref_study"
MESH = "/mnt/crucial/scannetpp/data/{}/scans/mesh_aligned_0.05.ply"
GROW = dict(seed_r=0.12, min_pts=12, linearity=3.0, perp_tol=0.04, grow_step=0.15, min_len=0.25, max_len=12.0)
STAGE2 = {}                     # name -> (edge arm, ref_lines_v2 params); filled from the stage-1 winner
EXT_ARMS = ["f3d", "f3d_raw", "hough_c20", "nerve", "render_lines", "render_virtual", "render_virtual240"]   # stage 4: research/studies/scannetpp_ext_lines.py + agents


def arms(stage):
    if stage == 1:
        return ["v1", "c35", "c20", "c50", "c35b", "c10", "c15", "c25"]   # cloud dropped after 28 scenes: q_cov 0.008
        # vs 0.10-0.12; c10/c15/c25 added 2026-11-04 to find the coverage peak below 35 deg
    if stage == 4:              # external extractors (literature), each raw and with line-level twin removal
        return [a + s for a in EXT_ARMS if glob.glob(f"{OUT}/ext/{a}/*.npz") for s in ("", "_dd")]
    return list(STAGE2)


def mesh_edge_points(mesh, dihedral, boundary=False):
    """Crease (and optionally open-boundary) mesh edges -> points (endpoints + midpoints), as crease_points."""
    tr = np.asarray(mesh.triangles); V = np.asarray(mesh.vertices)
    mesh.compute_triangle_normals(); tn = np.asarray(mesh.triangle_normals)
    E = np.sort(np.r_[tr[:, [0, 1]], tr[:, [1, 2]], tr[:, [2, 0]]], axis=1)
    F = np.tile(np.arange(len(tr)), 3)
    o = np.lexsort((E[:, 1], E[:, 0])); E, F = E[o], F[o]
    new = np.r_[True, np.any(E[1:] != E[:-1], axis=1)]
    gid = np.cumsum(new) - 1
    cnt = np.bincount(gid)
    first = np.nonzero(new)[0]
    two = cnt == 2
    f0, f1 = F[first[two]], F[first[two] + 1]
    keep = np.abs((tn[f0] * tn[f1]).sum(1)) < np.cos(np.deg2rad(dihedral))
    Ek = E[first[two]][keep]
    if boundary:
        Ek = np.r_[Ek, E[first[cnt == 1]]]
    if not len(Ek):
        return np.zeros((0, 3))
    A, B = V[Ek[:, 0]], V[Ek[:, 1]]
    return np.vstack([A, B, (A + B) / 2])


def edge_points(sc, arm):
    import open3d as o3d
    mesh = o3d.io.read_triangle_mesh(MESH.format(sc))
    if arm == "cloud":
        sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), d) for d in ('data_prep/common', 'data_prep/outdoor', 'research/studies/outdoor')]   # repo layout 2026-11-06
        from cloud_edges import cloud_edges, edge_set
        X, E = cloud_edges(np.asarray(mesh.vertices, float), None, voxel=0.03)
        return edge_set(X, E, ("crease", "boundary"))
    ang = {"c35": 35, "c20": 20, "c50": 50, "c35b": 35, "c10": 10, "c15": 15, "c25": 25}[arm]
    return mesh_edge_points(mesh, ang, boundary=arm.endswith("b"))


def shipped_grow(P):
    """build_lidar_maps_scannetpp_crease.main's grow path: 3 cm voxel, <= 250k points, grow."""
    import open3d as o3d
    from build_lidar_maps_scannetpp_crease import grow
    if len(P) < 100:
        return np.zeros((0, 6))
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P)).voxel_down_sample(0.03)
    P = np.asarray(pc.points)
    if len(P) > 250000:
        P = P[np.random.default_rng(0).choice(len(P), 250000, replace=False)]
    return grow(P, **GROW).astype(float)


def dedup(L, ang=5.0, perp=0.10):
    """Line-level twin removal (no merge): drop a segment when a longer kept one is parallel (< ang), overlaps it and
    lies within perp of it -- the line-output analogue of ref_lines_v2's point suppression."""
    from merge_study import candidates, pair_geometry
    if len(L) < 2:
        return L
    A, B = L[:, :3], L[:, 3:]
    ii, jj = candidates(A, B, 0.6, ang)
    a, p, g = pair_geometry(A, B, ii, jj)
    m = (a < ang) & (p < perp) & (g == 0)
    ii, jj = ii[m], jj[m]
    ln = np.linalg.norm(B - A, axis=1)
    nb = [[] for _ in range(len(L))]
    for i, j in zip(ii, jj):
        nb[i].append(j); nb[j].append(i)
    keep = np.zeros(len(L), bool)
    for i in np.argsort(-ln, kind="stable"):
        keep[i] = not any(keep[j] for j in nb[i])
    return L[keep]


def reference(sc, arm, stage):
    if stage == 4:
        base = arm[:-3] if arm.endswith("_dd") else arm
        f = f"{OUT}/ext/{base}/{sc}.npz"
        if not os.path.exists(f):
            return None
        L = np.load(f)["lines"].astype(float)
        return dedup(L) if arm.endswith("_dd") else L
    if arm == "v1":
        return np.load(f"{R}/evaluation/lidar_maps_scannetpp/{sc}__crease.npz")["lines"].astype(float)
    if stage == 1:
        return shipped_grow(edge_points(sc, arm))
    import open3d as o3d
    import ref_lines_v2 as V2
    earm, params = STAGE2[arm]
    P = edge_points(sc, earm)
    P = np.asarray(o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P)).voxel_down_sample(0.03).points)
    p = dict(V2.DEFAULTS, **params)
    if p["thin_iters"]:
        P = V2.thin(P, p["thin_r"], p["thin_iters"], 0.03)
    return V2.grow_suppress(P, p)


def census(L):
    from merge_study import candidates, pair_geometry
    if len(L) < 2:
        return dict(twin5=0.0, twin15=0.0, frag=0.0)
    A, B = L[:, :3], L[:, 3:]
    ii, jj = candidates(A, B, 0.6, 5)
    ang, perp, gap = pair_geometry(A, B, ii, jj)
    ov = gap == 0

    def share(m):
        x = np.zeros(len(A), bool); x[ii[m]] = True; x[jj[m]] = True
        return float(x.mean())
    return dict(twin5=share(ov & (perp < .05)), twin15=share(ov & (perp >= .05) & (perp < .15)),
                frag=share((~ov) & (perp < .05) & (gap < .5)))


def one(task):
    f, stage = task
    from merge_study import evaluate
    sc = os.path.basename(f)[:-4]
    path = f"{OUT}/stage{stage}/{sc}.json"
    done = json.load(open(path)) if os.path.exists(path) else {}
    todo = [a for a in arms(stage) if a not in done]
    if not todo:
        return
    g = np.load(f)
    s, Rg, t, perp = float(g["s_gt"]), np.asarray(g["R_gt"]), np.asarray(g["t_gt"]).reshape(3), float(g["perp"])
    for arm in todo:
        t0 = time.time()
        L = reference(sc, arm, stage)
        if L is None:           # external arm not produced for this scene (yet)
            continue
        r = dict(n_ref=int(len(L)))
        if len(L) >= 3:
            r.update(evaluate(sc, g["q1"].astype(float), g["q2"].astype(float), L[:, :3], L[:, 3:], s, Rg, t, perp))
            r.update(census(L))
            r["len_med"] = float(np.median(np.linalg.norm(L[:, 3:] - L[:, :3], axis=1)))
        r["sec"] = time.time() - t0
        done[arm] = r
        os.makedirs(os.path.dirname(path), exist_ok=True)
        json.dump(done, open(path + ".tmp", "w")); os.replace(path + ".tmp", path)
    print(sc, "done", flush=True)


def report(stage):
    import pandas as pd
    rows = []
    for p in sorted(glob.glob(f"{OUT}/stage{stage}/*.json")):
        for a, r in json.load(open(p)).items():
            rows.append(dict(sc=os.path.basename(p)[:-5], arm=a, **{k: v for k, v in r.items() if k != "len_med"},
                             lenm=r.get("len_med", np.nan)))
    d = pd.DataFrame(rows)
    full = d.groupby("sc").arm.nunique() == len(arms(stage))
    d = d[d.sc.isin(full[full].index)]
    d["q_cov"] = d.gt_q_lines / d.n.str[0]
    d["r_prec"] = d.gt_ref_lines / d.n_ref
    for k in ("shipped", "outdoor-tuned"):
        E = np.array([x if isinstance(x, list) else [180.0, 1e9] for x in d.get(k, [None] * len(d))])
        d[f"st_{k[:4]}"] = (E[:, 0] < 5) & (E[:, 1] < 10)
    T = d.groupby("arm").agg(pairs=("sc", "size"), n_ref=("n_ref", "median"), len_med=("lenm", "median"),
                             gt=("gt", "median"), q_cov=("q_cov", "mean"), r_prec=("r_prec", "mean"),
                             twin5=("twin5", "mean"), twin15=("twin15", "mean"), frag=("frag", "mean"),
                             strict_ship=("st_ship", "sum"), strict_outd=("st_outd", "sum"), sec=("sec", "median"))
    pd.set_option("display.width", 250)
    print(T.round(3).sort_values("q_cov", ascending=False).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "report"])
    ap.add_argument("--stage", type=int, default=1)
    ap.add_argument("--every", type=int, default=6)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--stage2", default="", help='JSON {name: [edge_arm, {ref_lines_v2 params}]}')
    a = ap.parse_args()
    STAGE2.update({k: tuple(v) for k, v in json.loads(a.stage2 or "{}").items()})
    if a.cmd == "report":
        return report(a.stage)
    from concurrent.futures import ProcessPoolExecutor
    tasks = [(f, a.stage) for f in sorted(glob.glob(f"{PAIRS}/*.npz"))[::a.every]]
    with ProcessPoolExecutor(a.procs) as ex:      # fork: workers inherit STAGE2
        list(ex.map(one, tasks))


if __name__ == "__main__":
    main()
