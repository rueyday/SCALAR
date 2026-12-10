"""Ground truth for Oxford Spires walks that ship WITHOUT gt-tum.txt: register the walk's own
LiDAR-SLAM (VILENS) map to the site's TLS (terrestrial LiDAR) map.

    python data_prep/outdoor/make_gt.py <walk> [--validate]

Inputs (download_spires.py --vilens): processed/vilens-slam/slam-poses.csv (keyframe BASE poses in
the SLAM frame) + undist-clouds.zip (one motion-corrected scan per keyframe, BASE frame), and the
site TLS map (data_prep/outdoor/pipeline.py 2 cm cache).

  1. SLAM-frame map from every 3rd keyframe scan, voxel 0.1 m.
  2. GLOBAL registration SLAM map -> TLS: FPFH + RANSAC at 0.5 m voxels (no initial guess is
     available: each walk's SLAM frame starts at its own first pose).
  3. ICP refine, point-to-plane, coarse-to-fine 1.0 / 0.25 / 0.1 m.
  4. PER-KEYFRAME ICP of every scan against the TLS map (0.1 m voxels, 0.3 m max correspondence),
     initialised by step 3 -- removes residual SLAM drift; a keyframe whose ICP fitness < 0.3 keeps
     its globally-aligned pose.
  5. Linear / slerp interpolation of the keyframe BASE poses to every cam0 image timestamp inside the
     keyframe span -> processed/trajectory/gt-tum-ours.txt (same format and BASE-frame convention as
     the official gt-tum.txt, so spires_to_tum.py --gt gt-tum-ours.txt consumes it unchanged).
     gt-tum-ours-icp.txt (2026-11-03, data_prep/outdoor/spires_cell_rebuild.md) keeps only the images whose two bracketing
     keyframes BOTH passed the per-keyframe ICP (fitness >= 0.3): the GT that is TLS-anchored, so walks that leave
     the scanned area (keble-01, blenheim-03/04) keep their inside segments.  Per-keyframe fitness is saved in
     gt-tum-ours-kf.txt (timestamp, fitness; -1 = no scan).

--validate: on a walk that HAS the official gt-tum.txt, also report the error of ours vs official
(translation median / p90, rotation median) -- the check that the procedure can be trusted.
"""
import argparse
import glob
import json
import os
import sys
import zipfile

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pipeline as P  # noqa: E402

DS = os.path.expanduser("~/datasets/oxford_spires")


def T_of(x):
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat(x[3:7]).as_matrix()
    T[:3, 3] = x[:3]
    return T


def load_slam(walk):
    d = f"{DS}/sequences/{walk}/processed/vilens-slam"
    rows = np.loadtxt(f"{d}/slam-poses.csv", delimiter=",", comments="#")
    sec = np.loadtxt(f"{d}/slam-poses.csv", delimiter=",", comments="#", usecols=(1, 2), dtype=np.int64)
    ts = rows[:, 1] + rows[:, 2] * 1e-9
    Ts = [T_of(r[3:10]) for r in rows]
    # cloud file names come from the INTEGER sec/nsec: rebuilding them from the float timestamp
    # loses ~200 ns at 1.7e9 s and silently missed 801 of 805 scans (2026-10-14)
    names = [f"undist-clouds/cloud_{a}_{b:09d}.pcd" for a, b in sec]
    return ts, Ts, f"{d}/undist-clouds.zip", names


def read_cloud(zf, name):
    import open3d as o3d
    try:
        raw = zf.read(name)
    except KeyError:
        return None
    tmp = f"/dev/shm/_mkgt_{os.getpid()}.pcd"
    open(tmp, "wb").write(raw)
    P_ = np.asarray(o3d.io.read_point_cloud(tmp).points)
    os.remove(tmp)
    return P_


def pcd(X, voxel, normals=True):
    import open3d as o3d
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(X)).voxel_down_sample(voxel)
    if normals:
        pc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=3 * voxel, max_nn=30))
    return pc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("walk")
    ap.add_argument("--validate", action="store_true")
    a = ap.parse_args()
    import open3d as o3d
    reg = o3d.pipelines.registration
    ts, Ts, zp, cnames = load_slam(a.walk)
    zf = zipfile.ZipFile(zp)
    # 1. SLAM map
    pts = []
    for k in range(0, len(ts), 3):
        c = read_cloud(zf, cnames[k])
        if c is None or len(c) == 0:
            continue
        c = c[::4]
        pts.append(c @ Ts[k][:3, :3].T + Ts[k][:3, 3])
    S = np.concatenate(pts)
    tls = P.tls_site(P.site_of(a.walk)).astype(np.float64)
    # 2. global registration (FPFH + RANSAC) at 0.5 m
    src, dst = pcd(S, 0.5), pcd(tls, 0.5)
    fpfh = lambda pc: reg.compute_fpfh_feature(pc, o3d.geometry.KDTreeSearchParamHybrid(radius=2.5, max_nn=100))
    best = None
    for seed in range(3):
        o3d.utility.random.seed(seed)
        r = reg.registration_ransac_based_on_feature_matching(
            src, dst, fpfh(src), fpfh(dst), True, 1.5, reg.TransformationEstimationPointToPoint(False), 3,
            [reg.CorrespondenceCheckerBasedOnEdgeLength(0.9), reg.CorrespondenceCheckerBasedOnDistance(1.5)],
            reg.RANSACConvergenceCriteria(4_000_000, 0.999))
        if best is None or r.fitness > best.fitness:
            best = r
    T = best.transformation
    # 3. coarse-to-fine ICP
    for v, md in ((1.0, 3.0), (0.25, 0.8), (0.1, 0.3)):
        r = reg.registration_icp(pcd(S, v), pcd(tls, v), md, T, reg.TransformationEstimationPointToPlane())
        T = r.transformation
    glob_fit, glob_rmse = r.fitness, r.inlier_rmse
    # 4. per-keyframe ICP against the TLS map (cropped around the walk)
    walk_pos = np.array([(T @ Tk)[:3, 3] for Tk in Ts])
    lo, hi = walk_pos.min(0) - 40, walk_pos.max(0) + 40
    tgt = pcd(tls[np.all((tls > lo) & (tls < hi), 1)], 0.1)
    out_T, fits, kf_fit = [], [], np.full(len(ts), -1.0)
    for k in range(len(ts)):
        Tk = T @ Ts[k]
        c = read_cloud(zf, cnames[k])
        if c is not None and len(c) > 500:
            r = reg.registration_icp(pcd(c, 0.1), tgt, 0.3, Tk, reg.TransformationEstimationPointToPlane())
            if r.fitness >= 0.3:
                Tk = r.transformation
            fits.append(r.fitness)
            kf_fit[k] = r.fitness
        out_T.append(Tk)
    # 5. interpolate to cam0 image timestamps
    imgs = sorted(float(os.path.basename(f)[:-4]) for f in glob.glob(f"{DS}/sequences/{a.walk}/raw/cam0/*.jpg"))
    q = np.array([t for t in imgs if ts[0] <= t <= ts[-1]])
    pos = np.array([Tk[:3, 3] for Tk in out_T])
    sl = Slerp(ts, Rotation.from_matrix(np.array([Tk[:3, :3] for Tk in out_T])))
    P_i = np.c_[[np.interp(q, ts, pos[:, j]) for j in range(3)]].T
    Q_i = sl(q).as_quat()
    od = f"{DS}/sequences/{a.walk}/processed/trajectory"
    os.makedirs(od, exist_ok=True)
    np.savetxt(f"{od}/gt-tum-ours.txt", np.c_[q, P_i, Q_i], fmt="%.9f",
               header="timestamp tx ty tz qx qy qz qw  (BASE in TLS frame; data_prep/outdoor/make_gt.py)")
    np.savetxt(f"{od}/gt-tum-ours-kf.txt", np.c_[ts, kf_fit], fmt="%.9f %.4f", header="keyframe timestamp, ICP fitness")
    k1 = np.clip(np.searchsorted(ts, q, side="right"), 1, len(ts) - 1)
    icp = (kf_fit[k1 - 1] >= 0.3) & (kf_fit[k1] >= 0.3)
    np.savetxt(f"{od}/gt-tum-ours-icp.txt", np.c_[q, P_i, Q_i][icp], fmt="%.9f",
               header="timestamp tx ty tz qx qy qz qw  (gt-tum-ours.txt, TLS-anchored images only)")
    rep = dict(walk=a.walk, keyframes=len(ts), scans_used=len(pts), global_ransac_fitness=float(best.fitness),
               global_icp_fitness=float(glob_fit), global_icp_rmse=float(glob_rmse),
               kf_icp_fitness_med=float(np.median(fits)) if fits else None,
               kf_icp_ok=float(np.mean(np.array(fits) >= 0.3)) if fits else None, n_images=int(len(q)),
               n_images_icp=int(icp.sum()))
    if a.validate:
        g = np.loadtxt(f"{od}/gt-tum.txt")
        i = np.clip(np.searchsorted(g[:, 0], q), 1, len(g) - 1)
        i = np.where(np.abs(g[i - 1, 0] - q) <= np.abs(g[i, 0] - q), i - 1, i)
        ok = np.abs(g[i, 0] - q) < 0.02
        dt = np.linalg.norm(P_i[ok] - g[i[ok], 1:4], axis=1)
        dr = (Rotation.from_quat(Q_i[ok]).inv() * Rotation.from_quat(g[i[ok], 4:8])).magnitude()
        rep.update(vs_official_t_med=float(np.median(dt)), vs_official_t_p90=float(np.percentile(dt, 90)),
                   vs_official_rot_med_deg=float(np.degrees(np.median(dr))), vs_official_n=int(ok.sum()))
    json.dump(rep, open(f"{od}/gt-tum-ours.json", "w"), indent=1)
    print(json.dumps(rep))


if __name__ == "__main__":
    main()
