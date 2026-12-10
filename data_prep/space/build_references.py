"""Reference line maps for the spacecraft cell, in the body frame G (metres).

    python data_prep/space/build_references.py cad   --models Landsat_8,...
    python data_prep/space/build_references.py flash --seq test_data/space/seq/<seq>

CAD ("model-to-map", framed like the ScanNet++ mesh creases)
    Crease edges (dihedral > 35 deg) PLUS boundary edges (a solar panel modelled
    as one sheet has no dihedral crease at all, only boundary), sampled DENSELY
    along each edge (CAD triangle edges are metres long; endpoint+midpoint
    sampling, as the ScanNet++ tool does for 6 mm Faro edges, would never grow),
    restricted to points VISIBLE from at least one of 256 exterior viewpoints
    (interior geometry no sensor can see is dropped; no query pose is used), then
    grown into segments with `build_lidar_maps_scannetpp_crease.grow`.

FLASH (sensor-to-sensor; simulated flash LiDAR co-mounted with the camera)
    256x256 px, 30 deg FOV, 2 Hz, from the camera positions of one SISIFOS pass.  The
    sensor model is what separates it from the CAD reference:
      * 3x3 sub-ray supersampling -> MIXED PIXELS at depth discontinuities
        (partial-coverage pixels return the mean of their sub-hits, i.e. a
        flying pixel, or drop with p=0.5);
      * per-PART surface class (seeded, 40% specular = MLI / solar-cell glass):
        specular parts return only near normal incidence
        p = 0.03 + 0.9 exp(-(theta/12deg)^2); diffuse parts p = 0.98 sqrt(cos theta);
        plus 1% random dropout;
      * range noise sigma = 1 cm + 0.2% of range, quantised to 1 cm.
    The NASA GLBs carry no usable reflectance (their materials are texture
    driven; Metallic/Roughness constants are defaults), so the surface class is a
    stochastic model, NOT material-derived -- say so wherever it is reported.
    The sensor sits at the camera centre and is aimed at the target (boresight
    on the body origin, i.e. a gimballed RPO sensor): 256x256 / 30 deg at 2 Hz.
    Lines: the scans STITCHED BY ICP ODOMETRY (since 2026-11-27, Ruey: "that's more realistic"; scan 0 at its pose defines
    the map frame, every later scan by scan-to-local-map point-to-plane ICP from a constant-velocity prediction -- the map
    carries real odometry drift, recorded as drift_* in the npz; odom='gt' = the earlier stitching with the GT poses), voxelised at 2.5 cm (averages the range noise), edge points =
    CREASES (normal change > 35 deg to >= 2 of 12 neighbours) + sheet/outline
    BOUNDARIES (Open3D boundary detection), grown with the same `grow`.
    Per-frame image edges were tried first and REJECTED: at 2-5% target
    coverage they gave 30 lines, 3% of them on a CAD line.
"""
import argparse
import json
import os
import sys

import numpy as np

R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), d) for d in ('data_prep/common',)]   # repo layout 2026-11-06
from build_lidar_maps_scannetpp_crease import grow  # noqa: E402

MODELS = os.path.join(R, "test_data/space/models")
REF = os.path.join(R, "test_data/space/ref")


def load_mesh(label):
    d = np.load(os.path.join(MODELS, f"{label}.npz"))
    return d["vertices"], d["faces"], d["part"]


def raycaster(V, F):
    import open3d as o3d
    sc = o3d.t.geometry.RaycastingScene()
    sc.add_triangles(o3d.core.Tensor(V.astype(np.float32)), o3d.core.Tensor(F.astype(np.uint32)))
    return sc


def cast(sc, O, D):
    import open3d as o3d
    r = sc.cast_rays(o3d.core.Tensor(np.hstack([O, D]).astype(np.float32)))
    return r["t_hit"].numpy(), r["primitive_ids"].numpy(), r["primitive_normals"].numpy()


def fib_sphere(n, radius):
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    th = np.pi * (1 + 5 ** 0.5) * i
    return radius * np.c_[np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)]


def grow_lines(pts, voxel, scale):
    """Shared growing params; `scale` multiplies every metric tolerance."""
    if len(pts) < 10:
        return np.zeros((0, 6), np.float32)
    q = np.unique(np.floor(pts / voxel).astype(np.int64), axis=0)
    P = (q + 0.5) * voxel
    return grow(P, seed_r=0.12 * scale, min_pts=8, linearity=3.0, perp_tol=0.04 * scale,
                grow_step=0.15 * scale, min_len=0.25, max_len=12.0)


# ── CAD ───────────────────────────────────────────────────────────────────────
def cad_lines(label, dihedral=35.0, spacing=0.02, voxel=0.03, n_views=256):
    V, F, _ = load_mesh(label)
    e = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    fid = np.tile(np.arange(len(F)), 3)
    o = np.lexsort((e[:, 1], e[:, 0]))
    e, fid = e[o], fid[o]
    new = np.r_[True, np.any(e[1:] != e[:-1], axis=1)]
    gid = np.cumsum(new) - 1
    cnt = np.bincount(gid)
    first = np.flatnonzero(new)
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    E = e[first]
    keep = cnt == 1                                            # boundary edges
    two = np.flatnonzero(cnt == 2)
    f0, f1 = fid[first[two]], fid[first[two] + 1]
    keep[two] = np.abs(np.sum(n[f0] * n[f1], 1)) < np.cos(np.deg2rad(dihedral))
    A, B = V[E[keep, 0]], V[E[keep, 1]]
    L = np.linalg.norm(B - A, axis=1)
    k = np.maximum(1, np.ceil(L / spacing)).astype(int)
    idx = np.repeat(np.arange(len(A)), k + 1)
    t = np.concatenate([np.linspace(0, 1, m + 1) for m in k])
    P = A[idx] + t[:, None] * (B - A)[idx]
    P = np.unique(np.round(P / (voxel / 2)).astype(np.int64), axis=0) * (voxel / 2)

    # exterior visibility: a point is kept if some viewpoint's ray reaches it
    sc = raycaster(V, F)
    rad = 3.0 * np.abs(V).max()
    vis = np.zeros(len(P), bool)
    for c in fib_sphere(n_views, rad):
        D = P - c
        dist = np.linalg.norm(D, axis=1)
        th, _, _ = cast(sc, np.broadcast_to(c, P.shape), D / dist[:, None])
        vis |= th >= dist - 0.02
    lines = grow_lines(P[vis], voxel, 1.0)
    return lines, dict(n_edge_pts=int(len(P)), n_visible=int(vis.sum()), n_lines=int(len(lines)))


# ── flash LiDAR ───────────────────────────────────────────────────────────────
def read_tum(path):
    from scipy.spatial.transform import Rotation
    rows = [l.split() for l in open(path) if l.strip() and not l.startswith("#")]
    out = []
    for r in rows:
        x = np.array(r, float)
        T = np.eye(4)
        T[:3, :3] = Rotation.from_quat(x[4:8]).as_matrix()
        T[:3, 3] = x[1:4]
        out.append((x[0], T))
    return out


def lookat(T_cam):
    """Sensor pose at the camera centre, boresight (+z, CV) on the body origin,
    roll kept close to the camera's (its x axis projected)."""
    c = T_cam[:3, 3]
    z = -c / np.linalg.norm(c)
    x = T_cam[:3, 0] - (T_cam[:3, 0] @ z) * z
    x /= np.linalg.norm(x)
    T = np.eye(4)
    T[:3, :3] = np.c_[x, np.cross(z, x), z]
    T[:3, 3] = c
    return T


def flash_frames(V, F, part, poses, res=256, fov_deg=30.0, sub=3, seed=0):
    """Yield (ts, T_G_sensor, range image (res,res) with NaN = no return, pixel rays)."""
    import warnings
    rng = np.random.default_rng(seed)
    specular = rng.random(int(part.max()) + 1) < 0.40
    sc = raycaster(V, F)
    f = 0.5 * res / np.tan(np.deg2rad(fov_deg) / 2)
    s = (np.arange(sub) + 0.5) / sub
    u = (np.arange(res)[:, None] + s[None, :]).ravel()
    uu, vv = np.meshgrid(u, u)
    dirs = np.stack([(uu - res / 2) / f, (vv - res / 2) / f, np.ones_like(uu)], -1)
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)              # sub-rays, CV sensor frame
    pix_dir = dirs.reshape(res, sub, res, sub, 3).mean((1, 3))
    pix_dir /= np.linalg.norm(pix_dir, axis=-1, keepdims=True)
    for ts, Tc in poses:
        T = lookat(Tc)
        Dw = dirs.reshape(-1, 3) @ T[:3, :3].T
        th, pid, nrm = cast(sc, np.broadcast_to(T[:3, 3], Dw.shape), Dw)
        hit = np.isfinite(th)
        cos = np.abs(np.sum(nrm * Dw, 1))
        theta = np.degrees(np.arccos(np.clip(cos, 0, 1)))
        p_ret = np.where(specular[part[np.where(hit, pid, 0)]],
                         0.03 + 0.9 * np.exp(-(theta / 12.0) ** 2), 0.98 * np.sqrt(cos))
        ret = hit & (rng.random(len(th)) < p_ret * 0.99)
        th = np.where(ret, th, np.nan).reshape(res, sub, res, sub)
        nh = np.isfinite(th).sum((1, 3))
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            rmean = np.nanmean(th.transpose(0, 2, 1, 3).reshape(res, res, -1), axis=-1)
        full = nh == sub * sub
        valid = full | ((nh > 0) & ~full & (rng.random((res, res)) < 0.5))   # mixed pixels
        r = np.where(valid, rmean, np.nan)
        r = r + rng.normal(0, 1, r.shape) * (0.01 + 0.002 * np.nan_to_num(r))
        r = np.round(r / 0.01) * 0.01
        yield ts, T, r, pix_dir


def cloud_edges(P, voxel, radius, crease_deg=35.0):
    """Accumulated-cloud edge points: CREASES (a neighbour's normal differs by >
    crease_deg) and SHEET/OUTLINE BOUNDARIES (Open3D boundary detection)."""
    import open3d as o3d
    from scipy.spatial import cKDTree
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P)).voxel_down_sample(voxel)
    pc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=radius, max_nn=30))
    X = np.asarray(pc.points)
    N = np.asarray(pc.normals)
    _, nb = cKDTree(X).query(X, k=12, distance_upper_bound=radius)
    nbv = nb < len(X)
    Nn = N[np.where(nbv, nb, 0)]
    crease = (np.where(nbv, np.abs(np.einsum('ij,ikj->ik', N, Nn)), 1.0)
              < np.cos(np.deg2rad(crease_deg))).sum(1) >= 2
    tp = o3d.t.geometry.PointCloud(o3d.core.Tensor(X.astype(np.float32)))
    tp.point.normals = o3d.core.Tensor(N.astype(np.float32))
    _, bmask = tp.compute_boundary_points(radius, 30, 90.0)
    edge = crease | bmask.numpy().astype(bool)
    return X[edge], X, dict(n_vox=int(len(X)), n_crease=int(crease.sum()), n_boundary=int(bmask.numpy().sum()))


ICP_LOCAL = 5                     # local map = the last ICP_LOCAL stitched scans
ICP_SCALES = (0.30, 0.10, 0.04)   # max correspondence distance per pass (m), coarse to fine
ICP_VOX = 0.02


def icp_odometry(scans):
    """Scan-to-local-map ICP odometry (Ruey 2026-11-27: stitch the flash scans the way a real chaser would, not with the GT
    poses).  scans = [(T_gt, P_sensor)].  Scan 0 is placed at its pose (it DEFINES the map frame; any frame would do since the
    benchmark GT is a Sim(3) anyway); scan k starts from a constant-velocity prediction from the two previous ESTIMATED poses and
    is refined by point-to-plane ICP against the last ICP_LOCAL stitched scans, coarse to fine.  No GT after scan 0.
    -> estimated poses, per-scan stats (drift vs GT, recorded only)."""
    import open3d as o3d
    reg = o3d.pipelines.registration
    def pcd(P):
        pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P)).voxel_down_sample(ICP_VOX)
        pc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=4 * ICP_VOX, max_nn=30))
        return pc
    est, world, stats = [scans[0][0].copy()], [scans[0][1] @ scans[0][0][:3, :3].T + scans[0][0][:3, 3]], []
    for k in range(1, len(scans)):
        Tg, P = scans[k]
        T0 = est[-1] @ (np.linalg.inv(est[-2]) @ est[-1]) if k >= 2 else est[-1].copy()
        T, fit = T0, 0.0
        if len(P) >= 50:
            src, dst = pcd(P), pcd(np.concatenate(world[-ICP_LOCAL:]))
            for d in ICP_SCALES:
                r = reg.registration_icp(src, dst, d, T, reg.TransformationEstimationPointToPlane(),
                                         reg.ICPConvergenceCriteria(max_iteration=30))
                T, fit = r.transformation, r.fitness
        est.append(T); world.append(P @ T[:3, :3].T + T[:3, 3])
        dT = np.linalg.inv(Tg) @ T
        stats.append(dict(fit=float(fit), t_err=float(np.linalg.norm(dT[:3, 3])),
                          r_err=float(np.degrees(np.arccos(np.clip((np.trace(dT[:3, :3]) - 1) / 2, -1, 1))))))
    return est, world, stats


def flash_lines(seq, label, stride=5, voxel=0.025, seed=0, odom="icp"):
    """odom = 'icp' (DEFAULT since 2026-11-27: scans stitched by ICP odometry, the map carries real drift) | 'gt' (the
    earlier drift-free stitching with the GT sensor poses)."""
    V, F, part = load_mesh(label)
    poses = read_tum(os.path.join(seq, "gt_tum.txt"))[::stride]
    scans = [(T, (r[..., None] * pd)[np.isfinite(r)]) for ts, T, r, pd in flash_frames(V, F, part, poses, seed=seed)]
    st = {}
    if odom == "icp":
        _, world, ost = icp_odometry(scans)
        te = [o["t_err"] for o in ost] or [0.0]; re_ = [o["r_err"] for o in ost] or [0.0]
        st.update(odom="icp", drift_t_final=te[-1], drift_t_max=max(te), drift_r_final=re_[-1], drift_r_max=max(re_),
                  icp_fit_med=float(np.median([o["fit"] for o in ost])) if ost else 0.0)
    else:
        world = [P @ T[:3, :3].T + T[:3, 3] for T, P in scans]; st.update(odom="gt")
    cloud = np.concatenate(world)
    E, X, est = cloud_edges(cloud, voxel, radius=4 * voxel)
    lines = grow_lines(E, voxel, 1.5)
    st.update(est, n_frames=len(poses), n_points_raw=int(len(cloud)), n_edge=int(len(E)), n_lines=int(len(lines)))
    return lines, X.astype(np.float32), st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["cad", "flash"])
    ap.add_argument("--models", default="")
    ap.add_argument("--seq", default="")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    os.makedirs(REF, exist_ok=True)
    if a.mode == "cad":
        labels = a.models.split(",") if a.models else sorted(
            f[:-4] for f in os.listdir(MODELS) if f.endswith(".npz"))
        for lab in labels:
            out = os.path.join(REF, f"{lab}__cad.npz")
            if os.path.exists(out) and not a.force:
                continue
            lines, st = cad_lines(lab)
            np.savez_compressed(out, lines=lines, method="cad_crease_boundary_visible", model=lab, **st)
            print(lab, json.dumps(st), flush=True)
    else:
        meta = json.load(open(os.path.join(a.seq, "meta.json")))
        lab = meta["model"][3:]
        name = os.path.basename(a.seq.rstrip("/"))
        out = os.path.join(REF, f"{name}__flash.npz")
        if os.path.exists(out) and not a.force:
            return
        lines, cloud, st = flash_lines(a.seq, lab, seed=int.from_bytes(lab.encode()[:4], "little"))
        np.savez_compressed(out, lines=lines, points=cloud, method="flash_lidar_sim", model=lab, **st)
        print(name, json.dumps(st), flush=True)


if __name__ == "__main__":
    main()
