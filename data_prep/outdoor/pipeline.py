"""Oxford Spires outdoor cell: full-map + submap (quarter) pairs, fully automatic.

    python data_prep/outdoor/pipeline.py quarters            # split every walk into 4 time quarters
    python data_prep/outdoor/pipeline.py tune                # SLAM variant + n_fnd filter, on TUNE quarters only
    python data_prep/outdoor/pipeline.py slam                # chosen variant on every full walk + quarter
    python data_prep/outdoor/pipeline.py refs                # TLS + depth-fused reference lines per walk
    python data_prep/outdoor/pipeline.py sfm                 # SfM + LSD triangulation front-end, every quarter + walk
    python data_prep/outdoor/pipeline.py tuned               # tuned SLAM re-runs for maps without a valid GT pose
    python data_prep/outdoor/pipeline.py pairs [--frontend best|slam|sfm_lsd] [--cap 4000]   # -> pair npz
    python data_prep/outdoor/pipeline.py all                 # everything, in order

REBUILD 2026-11-03 (data_prep/outdoor/spires_cell_rebuild.md; Ruey: "use as many scenes for outdoor as possible"): the cell follows
the ScanNet++ / space rules.  `pairs --frontend best` = Structure-PLP-SLAM ONLY in the fixed fallback order
FRONTEND_ORDER (the tuned variant, then `tuned` re-runs), the first map whose pose passes the GT-pose rule (>= 10
matched keyframes, median keyframe-orientation residual <= 10 deg, median centre error <= 10% of the GT trajectory
extent); no GT-correspondence minimum, no absolute-ATE screen, no SfM and no map choice by distance to the TLS surface.
Walks without the official GT use make_gt's TLS-anchored frames only (gt-tum-ours-icp.txt), so walks that leave the
scanned area keep their inside segments.  The pre-rebuild code is in git history (selection by lines < 10 cm of TLS).

CELLS (query is always a Structure-PLP-SLAM mono line map, cam0, undistorted):
    spires_full          full-walk map      -> TLS lines of the walk's area
    spires_submap        one quarter's map  -> TLS lines of the WHOLE walk's area (partial overlap,
                                               the KITTI submap-quarter convention)

SLAM TUNING (`tune`): variants = SPLP_LINEFIX in {stock, gate, cap+obs+cull, all}
(see project memory "SPLP line-map quality": gate = mutual LBD + Hamming 30 /
200 px / 10 deg, cap = length cap 0.9x -> 3x depth, obs = counter fix, cull =
line-aware keyframe culling) x post-filter n_fnd >= {0, 3, 5, 10}.  Score per
quarter = (#lines within 10 cm of the TLS SURFACE) x (that fraction), a failed
map scores 0; the config with the best MEDIAN over the tune quarters ships.
It never looks at correspondences to the reference LINES (no selecting maps on
the number the benchmark scores), and the tune walks are flagged `tune` in the
pair index so results can be reported with and without them.

Reference lines (data_prep/outdoor/cloud_edges.py, processed in 15 m tiles so memory
is bounded): edge points where TWO PLANAR patches meet (normals differ > 35 deg
among neighbours whose surface variation < 0.02) plus boundaries of planar
patches (window frames, roof edges); TLS at 3 cm voxels, depth-fused LiDAR at
5 cm; grown with the ScanNet++ `grow`.  Restricting to planar neighbourhoods
keeps trees, hedges and gravel from producing lines.  Chosen by
data_prep/outdoor/ref_sweep.py (laser-intensity edges were tested and add nothing).
"""
import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), d) for d in ('data_prep/common',)]   # repo layout 2026-11-06
from space_common import align_to_gt as _align_to_gt, apply, gt_corr, read_db  # noqa: E402


def align_to_gt(ts, C, gt_path, tol=0.05, Rwc=None):
    """Spires GT alignment = camera CENTRES (Umeyama), NOT rotation-aware: measured 2026-10-10
    on 3 quarters x 2 front-ends, centres give lower ATE (SfM 0.116 -> 0.008 m) and MORE lines
    on the TLS surface (SfM on10 0.23 -> 0.29; SLAM 0.34 -> 0.36, 0.40 -> 0.46) every time.  The
    rotation-aware fit takes R from camera ORIENTATIONS, whose accuracy here is bounded by the
    camera->base calibration; over 30-70 m walks a fraction of a degree is ~10 cm.  (ScanNet++
    tracks are short, which is why rotation-aware wins there.)  Rwc is accepted and ignored.
    None when the unit has < 10 GT poses: a time quarter of an our-GT walk can hold no TLS-anchored frame at all
    (blenheim-palace-03__q1, 2026-11-03), and the empty gt_tum.txt crashed load_gt."""
    with open(gt_path) as f:
        if sum(1 for l in f if l.strip() and not l.startswith("#")) < 10:
            return None
    return _align_to_gt(ts, C, gt_path, tol=tol, Rwc=None)

SP = f"{R}/test_data/spires"
DS = os.path.expanduser("~/datasets/oxford_spires")
S = f"{R}/third_party/Structure-PLP-SLAM"
TUNE = ["2024-03-12-keble-college-03", "2024-03-14-blenheim-palace-02", "2024-03-13-observatory-quarter-01"]
VARIANTS = {"stock": "", "gate": "gate", "capobscull": "cap,obs,cull", "all": "1"}
NFND = [0, 3, 5, 10]
PERP = 0.25          # m, GT-correspondence gate (outdoor; ScanNet++ uses 0.15, KITTI 5.0)
MAX_ATE = 0.5        # m, legacy query-map screen (pairs --frontend slam|sfm_lsd only)
MIN_CORR, CAP = 12, 1500   # legacy gate (not used by --frontend best since 2026-11-03)
MAX_ROT_RES, MAX_ATE_REL = 10.0, 0.10      # the ScanNet++ GT-pose rule (data_prep/indoor/build_scannetpp_pairs_gt.py)
FRONTEND_ORDER = ("slam", "slam_easyinit", "slam_lowtex", "slam_retry")    # fixed fallback, SPLP only
TUNED = ("easyinit", "lowtex", "retry")    # data_prep/common/make_splp_variants.py configs on top of the chosen SPLP_LINEFIX
SITE_MAP = {"keble-college": "keble-college/merged-cloud-1cm.pcd",
            "observatory-quarter": "observatory-quarter/merged-clouds-1cm-no-colour.pcd",
            "blenheim-palace": "blenheim-palace/merged-cloud-1cm.pcd",
            "christ-church": "christ-church/merged-cloud-1cm.pcd",
            "bodleian-library": "bodleian-library/merged-cloud-1cm.e57"}


def site_of(seq):
    return next(s for s in SITE_MAP if s in seq)


def full_seqs():
    return sorted(os.path.basename(d) for d in glob.glob(f"{SP}/seq/2024-*")
                  if "__q" not in d and os.path.exists(f"{d}/meta.json"))


def quarters_of(seq):
    return sorted(os.path.basename(d) for d in glob.glob(f"{SP}/seq/{seq}__q*"))


def base(name):
    return name.split("__q")[0]


def gt_corr_blocked(Mt, L, perp, block=500):
    """gt_corr in query blocks (identical result, bounded memory at the 4000 cap)."""
    qs, rs = [], []
    for i in range(0, len(Mt), block):
        q, r = gt_corr(Mt[i:i + block], L, perp=perp)
        qs.append(q + i); rs.append(r)
    return (np.concatenate(qs), np.concatenate(rs)) if qs else (np.zeros(0, int), np.zeros(0, int))


def longest(X, cap=CAP):
    return X if len(X) <= cap else X[np.argsort(-np.linalg.norm(X[:, 3:6] - X[:, :3], axis=1))[:cap]]


# ── quarters ──────────────────────────────────────────────────────────────────
def cmd_quarters(_):
    for seq in full_seqs():
        d = f"{SP}/seq/{seq}"
        rows = [l for l in open(f"{d}/rgb.txt") if l.strip() and not l.startswith("#")]
        gts = [l for l in open(f"{d}/gt_tum.txt") if l.strip() and not l.startswith("#")]
        n = len(rows)
        for k in range(4):
            q = f"{d}__q{k}"
            if os.path.exists(f"{q}/meta.json"):
                continue
            os.makedirs(q, exist_ok=True)
            if not os.path.exists(f"{q}/rgb"):
                os.symlink(f"{d}/rgb", f"{q}/rgb")
            sl = slice(k * n // 4, (k + 1) * n // 4)
            t0, t1 = float(rows[sl][0].split()[0]), float(rows[sl][-1].split()[0])
            hdr = "# color images\n# file: oxford spires quarter\n# timestamp filename\n"
            open(f"{q}/rgb.txt", "w").write(hdr + "".join(rows[sl]))
            open(f"{q}/depth.txt", "w").write(hdr + "".join(rows[sl]))
            # by TIME, not index: gt_tum.txt may hold only the TLS-anchored frames (make_gt gt-tum-ours-icp.txt)
            open(f"{q}/gt_tum.txt", "w").write("# camera -> TLS map\n" + "".join(
                g for g in gts if t0 - 1e-6 <= float(g.split()[0]) <= t1 + 1e-6))
            shutil.copy(f"{d}/K.txt", f"{q}/K.txt")
            json.dump(dict(seq=seq, quarter=k, n_frames=len(rows[sl])), open(f"{q}/meta.json", "w"))
        print(seq, "quarters ok", flush=True)


# ── SLAM ──────────────────────────────────────────────────────────────────────
def write_cfg(name):
    import importlib.util
    from PIL import Image
    d = f"{SP}/seq/{name}"
    os.makedirs(f"{SP}/configs_splp", exist_ok=True)
    spec = importlib.util.spec_from_file_location("m", f"{R}/data_prep/indoor/make_splp_configs.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    K = np.loadtxt(f"{d}/K.txt")
    rows = [l.split() for l in open(f"{d}/rgb.txt") if l.strip() and not l.startswith("#")]
    w, h = Image.open(f"{d}/{rows[0][1]}").size
    fps = round(1.0 / np.median(np.diff([float(r[0]) for r in rows])), 1)
    cfg = f"{SP}/configs_splp/{name}.yaml"
    open(cfg, "w").write(m.TPL.format(name=name, fx=K[0, 0], fy=K[1, 1], cx=K[0, 2], cy=K[1, 2], fps=fps, w=w, h=h))
    return cfg


def slam(name, variant, tries=2):
    """Best-of-`tries` map for one sequence/quarter -> mono/<variant>/<name>.db (min ATE, >= 20 lines)."""
    out = f"{SP}/mono/{variant}/{name}.db"
    if os.path.exists(out + ".json"):
        return json.load(open(out + ".json"))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    cfg = write_cfg(name)
    env = dict(os.environ, LD_LIBRARY_PATH=f"{S}/build2/lib:" + os.environ.get("LD_LIBRARY_PATH", ""))
    if VARIANTS[variant]:
        env["SPLP_LINEFIX"] = VARIANTS[variant]
    else:
        env.pop("SPLP_LINEFIX", None)
    res = []
    for t in range(tries):
        db = f"{out[:-3]}.try{t}.db"
        with open(db[:-3] + ".log", "w") as log:
            subprocess.call(["timeout", "3600", "nice", "-n", "15", f"{S}/build2/run_tum_rgbd_slam_with_line",
                             "-v", f"{S}/orb_vocab/orb_vocab.dbow2", "-c", cfg, "-d", f"{SP}/seq/{name}",
                             "--no-sleep", "--auto-term", "--frame-skip", "1", "-p", db],
                            cwd=S, env=env, stdout=log, stderr=subprocess.STDOUT)
        r = dict(t=t, lines=0, ate=None, lost=sum("tracking lost" in l for l in open(db[:-3] + ".log")))
        if os.path.exists(db) and os.path.getsize(db):
            P, ts, C, Rwc = read_db(db, with_rot=True)
            al = align_to_gt(ts, C, f"{SP}/seq/{name}/gt_tum.txt", Rwc=Rwc) if len(P) >= 20 else None
            r.update(lines=int(len(P)), kf=int(len(ts)), ate=al[3] if al else None)
        res.append(r)
        if r["ate"] is not None and r["ate"] < 0.2 and r["lost"] == 0:
            break                                   # a clean run; no need for another try
    ok = [r for r in res if r["ate"] is not None and r["lines"] >= 20]
    best = min(ok, key=lambda r: r["ate"]) if ok else max(res, key=lambda r: r["lines"])
    src = f"{out[:-3]}.try{best['t']}"
    if os.path.exists(src + ".db"):
        shutil.copy(src + ".db", out)
        shutil.copy(src + ".log", out[:-3] + ".log")
    for f in glob.glob(f"{out[:-3]}.try*"):
        os.remove(f)
    info = dict(name=name, variant=variant, tries=res, chosen=best["t"], rule="min ATE among tries with >=20 lines")
    json.dump(info, open(out + ".json", "w"), indent=1)
    return info


# ── SfM + LSD front-end (the spacecraft finding: 10-60x more lines at equal accuracy) ──
def sfm_one(name):
    """COLMAP poses + multi-view LSD triangulation (research/studies/sfm_frontend/sfm_poses.py, triangulate_lines.py).
    Quarters: SfM on every 2nd frame (5 Hz), triangulation from every 2nd posed frame (2.5 Hz).
    Full walks: SfM on every 6th frame, triangulation from every posed frame.  LSD >= 25 px,
    window 4, <= 4 epipolar candidates per segment -- ~8x cheaper than the spacecraft setting,
    needed at ~250 segments/frame."""
    out = f"{SP}/sfm/{name}"
    os.makedirs(f"{SP}/sfm", exist_ok=True)
    lines = f"{out}/lines_lsd.npz"
    if os.path.exists(lines):
        return name, "skip"
    quarter = "__q" in name
    if not os.path.exists(f"{out}/poses_tum.txt"):
        subprocess.call([sys.executable, f"{R}/research/studies/sfm_frontend/sfm_poses.py", f"{SP}/seq/{name}", out,
                         "--stride", "2" if quarter else "6"],
                        stdout=open(f"{SP}/sfm/{name}.sfm.log", "w"), stderr=subprocess.STDOUT)
    if not os.path.exists(f"{out}/poses_tum.txt"):
        return name, "sfm failed"
    subprocess.call([sys.executable, f"{R}/research/studies/sfm_frontend/triangulate_lines.py", f"{SP}/seq/{name}",
                     f"{out}/poses_tum.txt", lines, "--detector", "lsd", "--min_px", "25", "--window", "4", "--max_cand", "4",
                     "--frame_stride", "2" if quarter else "1"],
                    stdout=open(f"{out}/tri_lsd.log", "w"), stderr=subprocess.STDOUT)
    return name, "ok" if os.path.exists(lines) else "triangulation failed"


def cmd_sfm(a):
    os.makedirs(f"{SP}/sfm", exist_ok=True)
    names = [q for s in full_seqs() for q in quarters_of(s)] + full_seqs()
    with ThreadPoolExecutor(a.jobs) as ex:
        for n, st in ex.map(sfm_one, names):
            print(n, st, flush=True)


def load_map(name, frontend):
    """-> (lines, keyframe ts, centres, Rwc, n_fnd or None) or None."""
    if frontend.startswith("slam"):
        v, _ = chosen()
        db = f"{SP}/mono/{v}/{name}.db" if frontend == "slam" else f"{SP}/mono_tuned/{frontend[5:]}/{name}.db"
        if not os.path.exists(db):
            return None
        import msgpack
        P, ts, C, Rwc = read_db(db, with_rot=True)
        with open(db, "rb") as f:
            raw = msgpack.unpack(f, raw=False, strict_map_key=False)
        nf = np.array([v_["n_fnd"] for v_ in raw.get("landmarks_line", {}).values()
                       if np.linalg.norm(np.subtract(v_["pos_w"][3:6], v_["pos_w"][:3])) > 0.05])
        return P, ts, C, Rwc, nf
    from scipy.spatial.transform import Rotation
    sub = "sfm_v2" if frontend == "sfm2" else "sfm"     # sfm2 = loop detection + GLOMAP (full walks)
    f, pz = f"{SP}/{sub}/{name}/lines_lsd.npz", f"{SP}/{sub}/{name}/poses_tum.txt"
    if not (os.path.exists(f) and os.path.exists(pz)):
        return None
    rows = np.loadtxt(pz, comments="#").reshape(-1, 8)
    return (np.load(f)["lines"].reshape(-1, 6), rows[:, 0], rows[:, 1:4],
            Rotation.from_quat(rows[:, 4:8]).as_matrix(), None)


# ── TLS ───────────────────────────────────────────────────────────────────────
_TLS = {}


def _vox_first(P, voxel):
    """One point per voxel (memory-light: int64 keys + unique, no Open3D copy)."""
    k = np.floor(P / voxel).astype(np.int64)
    k -= k.min(0)
    key = (k[:, 0] << 42) | (k[:, 1] << 21) | k[:, 2]
    _, idx = np.unique(key, return_index=True)
    return P[idx]


def tls_site(site, voxel=0.02):
    """Whole-site TLS cloud reduced to one point per 2 cm voxel, cached as float32 npy.
    Positions only, float32, voxelised in numpy: the Open3D-based loader ran out of
    memory on Christ Church's 2.7 GB map (2026-10-10)."""
    cache = f"{SP}/tls/{site}_{int(voxel * 100)}cm.npy"
    if site in _TLS:
        return _TLS[site]
    if not os.path.exists(cache):
        import open3d as o3d
        os.makedirs(f"{SP}/tls", exist_ok=True)
        path = f"{DS}/ground_truth_map/{SITE_MAP[site]}"
        if path.endswith(".e57"):
            import pye57
            e = pye57.E57(path)
            parts = []
            for i in range(e.scan_count):
                d = e.read_scan(i, ignore_missing_fields=True, transform=True)
                parts.append(_vox_first(np.c_[d["cartesianX"], d["cartesianY"], d["cartesianZ"]].astype(np.float32), voxel))
                del d
            P = _vox_first(np.concatenate(parts), voxel)
        else:
            t = o3d.t.io.read_point_cloud(path)
            P = t.point.positions.numpy().astype(np.float32, copy=False)
            del t
            P = _vox_first(P, voxel)
        np.save(cache, P.astype(np.float32))
    _TLS[site] = np.load(cache)
    return _TLS[site]


def surface_stats(Q, tree, nfnd=None, thr=(0.05, 0.10, 0.20)):
    u = np.linspace(0, 1, 9)
    Sm = Q[:, None, :3] + u[None, :, None] * (Q[:, None, 3:6] - Q[:, None, :3])
    d, _ = tree.query(Sm.reshape(-1, 3), distance_upper_bound=5.0)
    return np.median(np.minimum(d, 5.0).reshape(len(Q), 9), axis=1)


def map_quality(name, variant, trees):
    """ATE + per-line TLS-surface distance for one map; None if it failed."""
    db = f"{SP}/mono/{variant}/{name}.db"
    if not os.path.exists(db):
        return None
    P, ts, C, Rwc = read_db(db, with_rot=True)
    nf = None
    import msgpack
    with open(db, "rb") as f:
        raw = msgpack.unpack(f, raw=False, strict_map_key=False)
    lm = [v for v in raw.get("landmarks_line", {}).values()
          if np.linalg.norm(np.subtract(v["pos_w"][3:6], v["pos_w"][:3])) > 0.05]
    nf = np.array([v["n_fnd"] for v in lm])
    al = align_to_gt(ts, C, f"{SP}/seq/{name}/gt_tum.txt", Rwc=Rwc) if len(P) >= 20 else None
    if al is None:
        return dict(name=name, variant=variant, status="failed", lines=int(len(P)))
    Q = apply(P, *al[:3])
    dm = surface_stats(Q, trees[site_of(name)])
    return dict(name=name, variant=variant, status="ok", lines=int(len(P)), ate=al[3], s=al[0],
                dist=dm.tolist(), n_fnd=nf.tolist())


def tls_trees(sites):
    from scipy.spatial import cKDTree
    return {s: cKDTree(tls_site(s)) for s in sites}


# ── tune ──────────────────────────────────────────────────────────────────────
def score(q, nfnd):
    if q is None or q["status"] != "ok":
        return 0.0, 0, 0.0
    d = np.array(q["dist"])
    keep = np.array(q["n_fnd"]) >= nfnd
    if keep.sum() < 20:
        return 0.0, int(keep.sum()), 0.0
    on = d[keep] < 0.10
    return float(on.sum() * on.mean()), int(keep.sum()), float(on.mean())


def cmd_tune(a):
    out = f"{SP}/tune.json"
    if os.path.exists(out) and not a.force:
        print(open(out).read())
        return
    names = [q for s in TUNE for q in quarters_of(s)]
    jobs = [(n, v) for v in VARIANTS for n in names]
    with ThreadPoolExecutor(a.jobs) as ex:
        list(ex.map(lambda j: slam(*j), jobs))
    trees = tls_trees({site_of(n) for n in names})
    Q = {(n, v): map_quality(n, v, trees) for n, v in jobs}
    table = []
    for v in VARIANTS:
        for k in NFND:
            sc = [score(Q[(n, v)], k) for n in names]
            table.append(dict(variant=v, nfnd=k, score_median=float(np.median([x[0] for x in sc])),
                              lines_median=float(np.median([x[1] for x in sc])),
                              on10_median=float(np.median([x[2] for x in sc])),
                              ok=int(sum(Q[(n, v)] is not None and Q[(n, v)]["status"] == "ok" for n in names)),
                              ate_median=float(np.median([Q[(n, v)]["ate"] for n in names
                                                          if Q[(n, v)] and Q[(n, v)]["status"] == "ok"] or [np.nan]))))
    best = max(table, key=lambda r: r["score_median"])
    json.dump(dict(tune_walks=TUNE, n_quarters=len(names), table=table, best=best,
                   rule="max median over tune quarters of (#lines <10cm of TLS surface) x (that fraction)"),
              open(out, "w"), indent=1)
    for r in table:
        print(f"{r['variant']:11s} nfnd>={r['nfnd']:2d}  score {r['score_median']:7.1f}  lines {r['lines_median']:6.0f}  "
              f"on10 {r['on10_median']:.2f}  ok {r['ok']}/{len(names)}  ate {r['ate_median']:.2f}")
    print("BEST", best)


def chosen():
    b = json.load(open(f"{SP}/tune.json"))["best"]
    return b["variant"], b["nfnd"]


# ── SLAM everywhere ───────────────────────────────────────────────────────────
def cmd_slam(a):
    v, _ = chosen()
    names = [n for s in full_seqs() for n in [s] + quarters_of(s)]
    with ThreadPoolExecutor(a.jobs) as ex:
        for info in ex.map(lambda n: slam(n, v), names):
            b = info["tries"][info["chosen"]]
            print(f"{info['name']}: lines {b['lines']} ate {b['ate']}", flush=True)


# ── references ────────────────────────────────────────────────────────────────
def walk_area(seq, margin=30.0):
    g = np.loadtxt(f"{SP}/seq/{seq}/gt_tum.txt")[:, 1:4]
    return g.min(0) - margin, g.max(0) + margin


def ref_tls(seq, voxel=0.03):
    """TLS reference: tiled crease + boundary edges (data_prep/outdoor/cloud_edges.py), chosen by
    data_prep/outdoor/ref_sweep.py: on a 7.5 cm-ATE quarter map it gives 29 GT corr after the
    1500-line cap (74 uncapped); intensity edges add nothing (<= 3) and are left out."""
    from cloud_edges import cloud_edges, edge_set, grow_lines
    os.makedirs(f"{SP}/ref", exist_ok=True)
    out = f"{SP}/ref/{seq}__tls.npz"
    if os.path.exists(out):
        return
    lo, hi = walk_area(seq)
    X = tls_site(site_of(seq))                      # 2 cm cache
    X = X[np.all((X > lo) & (X < hi), axis=1)].astype(np.float64)
    Xv, E = cloud_edges(X, None, voxel=voxel)
    L = grow_lines(edge_set(Xv, E, ("crease", "boundary")), voxel, voxel / 0.03, min_len=0.4)
    st = dict(n_vox=int(len(Xv)), n_crease=int(E["crease"].sum()), n_boundary=int(E["boundary"].sum()))
    np.savez_compressed(out, lines=L, method="tls_tiled_planar_crease_boundary", voxel=voxel, **st, n_lines=len(L))
    print(seq, "tls", st, len(L), flush=True)


def cmd_refs(a):
    os.makedirs(f"{SP}/ref", exist_ok=True)
    for seq in full_seqs():
        ref_tls(seq)
    # the mobile-LiDAR depth reference (ref_depth) was removed 2026-10-14 with the depth cells
    # (Ruey: the TLS LiDAR is the reference); recover from git history if ever needed


# ── GT-pose rule + tuned SLAM (2026-11-03) ────────────────────────────────────
def pose_valid(name, mp):
    """-> (ok, align_to_gt result or None, rot_res_med, ate_rel): the ScanNet++ GT-pose rule for one map.  The
    alignment stays the Spires centre fit (align_to_gt above); the orientation residual is measured under it."""
    from space_common import load_gt
    P, ts, C, Rwc = mp[:4]
    gtp = f"{SP}/seq/{name}/gt_tum.txt"
    al = align_to_gt(ts, C, gtp) if len(ts) else None
    if al is None:
        return False, None, float("nan"), float("nan")
    gts, gpos, gR = load_gt(gtp)
    i = np.clip(np.searchsorted(gts, ts), 1, len(gts) - 1)
    i = np.where(np.abs(gts[i - 1] - ts) <= np.abs(gts[i] - ts), i - 1, i)
    m = np.abs(gts[i] - ts) < 0.05
    rot = float(np.median([np.degrees(np.arccos(np.clip((np.trace((al[1] @ A).T @ B) - 1) / 2, -1, 1)))
                           for A, B in zip(Rwc[m], gR[i[m]])]))
    rel = al[3] / max(float(np.linalg.norm(gpos.max(0) - gpos.min(0))), 1e-9)
    return bool(rot <= MAX_ROT_RES and rel <= MAX_ATE_REL and len(P) > 0), al, rot, rel


def tuned_one(name, tries=3):
    """Tuned SPLP re-runs for one unit, in TUNED order, stopping at the first variant with a valid GT pose; within a
    variant the first valid try, else the min-ATE one -> mono_tuned/<variant>/<name>.db (+ .tries.json, resumable).
    Same procedure as data_prep/space/run_mono_variants.py, on top of the chosen SPLP_LINEFIX variant."""
    from make_splp_variants import VARIANTS as SV, emit
    v, _ = chosen()
    base_cfg = write_cfg(name)
    env = dict(os.environ, LD_LIBRARY_PATH=f"{S}/build2/lib:" + os.environ.get("LD_LIBRARY_PATH", ""))
    if VARIANTS[v]:
        env["SPLP_LINEFIX"] = VARIANTS[v]
    else:
        env.pop("SPLP_LINEFIX", None)
    log = []
    for tv in TUNED:
        od = f"{SP}/mono_tuned/{tv}"
        os.makedirs(od, exist_ok=True)
        tj = f"{od}/{name}.tries.json"
        if os.path.exists(tj):
            d = json.load(open(tj))
            ok = d["kept"] is not None and d["tries"][d["kept"]]["ok"]
            log.append(f"{tv}: {'VALID' if ok else 'invalid'} (cached)")
            if ok:
                break
            continue
        cfg = base_cfg
        if tv != "retry":
            cfg = f"{od}/{name}.yaml"
            emit(base_cfg, cfg, SV[tv])
        res = []
        for t in range(tries):
            db = f"{od}/{name}.try{t}.db"
            with open(db[:-3] + ".log", "w") as lf:
                subprocess.call(["timeout", "3600", "nice", "-n", "15", f"{S}/build2/run_tum_rgbd_slam_with_line",
                                 "-v", f"{S}/orb_vocab/orb_vocab.dbow2", "-c", cfg, "-d", f"{SP}/seq/{name}",
                                 "--no-sleep", "--auto-term", "--frame-skip", "1", "-p", db],
                                cwd=S, env=env, stdout=lf, stderr=subprocess.STDOUT)
            r = dict(t=t, lines=0, ok=False, ate=None)
            if os.path.exists(db) and os.path.getsize(db):
                mp = read_db(db, with_rot=True)
                ok, al, rot, rel = pose_valid(name, mp)
                r.update(lines=int(len(mp[0])), kf=int(len(mp[1])), ok=ok, ate=al[3] if al else None,
                         ate_rel=rel, rot_res_med=rot)
            res.append(r)
            if r["ok"]:
                break
        keep = next((r for r in res if r["ok"]), None) or min((r for r in res if r["ate"] is not None),
                                                               key=lambda r: r["ate"], default=None)
        if keep is not None:
            shutil.copy(f"{od}/{name}.try{keep['t']}.db", f"{od}/{name}.db")
            shutil.copy(f"{od}/{name}.try{keep['t']}.log", f"{od}/{name}.log")
        for f in glob.glob(f"{od}/{name}.try*"):
            os.remove(f)
        json.dump(dict(tries=res, kept=None if keep is None else keep["t"],
                       rule="first try with a valid GT pose (ScanNet++ rule), else min ATE"),
                  open(tj, "w"), indent=1, default=float)
        ok = bool(keep and keep["ok"])
        log.append(f"{tv}: {'VALID' if ok else 'invalid'}")
        if ok:
            break
    return name, " | ".join(log)


def cmd_tuned(a):
    """Every unit whose stock map has no valid GT pose (the last `pairs --frontend best` index)."""
    idx = json.load(open(f"{SP}/pairs_best_cap{a.cap}/index.json"))["maps"]
    names = sorted(n for n, m in idx.items() if m["status"] != "OK")
    print(f"{len(names)} units to re-run", flush=True)
    with ThreadPoolExecutor(a.jobs) as ex:
        for n, st in ex.map(tuned_one, names):
            print(f"{n}: {st}", flush=True)


# ── pairs ─────────────────────────────────────────────────────────────────────
def cmd_pairs(a):
    """--frontend best (2026-11-03) = SPLP only, FRONTEND_ORDER, the first map with a valid GT pose (pose_valid);
    usable = valid pose and >= 8 reference lines, no correspondence minimum.  slam | sfm_lsd = the legacy single
    front-end sets (MAX_ATE screen + MIN_CORR gate)."""
    v, nfnd = chosen()
    fe_arg = a.frontend
    out_root = f"{SP}/pairs" if fe_arg == "slam" else f"{SP}/pairs_{fe_arg}"
    if fe_arg == "best":
        out_root += f"_cap{a.cap}"
    cap = a.cap if fe_arg == "best" else CAP
    seqs = full_seqs()
    trees = tls_trees({site_of(s) for s in seqs}) if fe_arg != "best" else None   # best never looks at the TLS
    maps, rows = {}, []
    for s in seqs:
        for n in [s] + quarters_of(s):
            pick, rot, rel = None, float("nan"), float("nan")
            if fe_arg == "best":                    # SPLP fallback order, first valid GT pose (else the last map)
                for fe in FRONTEND_ORDER:
                    mp = load_map(n, fe)
                    if mp is None:
                        continue
                    P, ts, C, Rwc, nf = mp
                    if nf is not None and nfnd:
                        P = P[nf >= nfnd]
                    okp, al, rot, rel = pose_valid(n, (P, ts, C, Rwc))
                    pick = dict(fe=fe, P=P, al=al, ok=okp)
                    if okp:
                        break
                if pick is None:
                    maps[n] = dict(name=n, status="no map")
                    continue
                if pick["al"] is None:
                    maps[n] = dict(name=n, frontend=pick["fe"], status="no GT overlap" if len(pick["P"]) else "no lines",
                                   lines=int(len(pick["P"])))
                    continue
                P, al, ok = pick["P"], pick["al"], pick["ok"]
                maps[n] = dict(name=n, frontend=pick["fe"], status="OK" if ok else "REJECT", lines=int(len(P)),
                               ate=al[3], ate_rel=rel, rot_res_med=rot, s_slam=al[0], n_kf_matched=al[4])
            else:
                cands = []
                for fe in [fe_arg]:
                    mp = load_map(n, fe)
                    if mp is None or len(mp[0]) < 20:
                        continue
                    P, ts, C, Rwc, nf = mp
                    if nf is not None and nfnd:
                        P = P[nf >= nfnd]
                    al = align_to_gt(ts, C, f"{SP}/seq/{n}/gt_tum.txt", Rwc=Rwc)
                    if al is None:
                        continue
                    dist = surface_stats(apply(P, *al[:3]), trees[site_of(n)])
                    cands.append(dict(fe=fe, P=P, al=al, dist=dist, n_on=int((dist < 0.10).sum())))
                ok_c = [c for c in cands if c["al"][3] <= MAX_ATE]
                pick = max(ok_c, key=lambda c: c["n_on"]) if ok_c else (min(cands, key=lambda c: c["al"][3]) if cands else None)
                if pick is None:
                    maps[n] = dict(name=n, status="no map")
                    continue
                P, al, dist = pick["P"], pick["al"], pick["dist"]
                ok = al[3] <= MAX_ATE
                maps[n] = dict(name=n, frontend=pick["fe"], status="OK" if ok else "REJECT", lines=int(len(P)),
                               ate=al[3], s_slam=al[0], on10=float((dist < 0.10).mean()), n_on10=pick["n_on"],
                               on20=float((dist < 0.20).mean()))
            Q = longest(P, cap)
            cellbase = "spires_submap" if "__q" in n else "spires_full"
            for kind, suffix in (("tls", ""),):     # depth cells REMOVED 2026-10-14 (Ruey: TLS LiDAR only)
                rf = f"{SP}/ref/{s}__{kind}.npz"
                if not os.path.exists(rf):
                    continue
                L = longest(np.load(rf)["lines"], cap)
                qi, ri = gt_corr_blocked(apply(Q, *al[:3]), L, PERP)
                qi15, _ = gt_corr_blocked(apply(Q, *al[:3]), L, 0.15)
                usable = bool(ok and len(L) >= 8 and len(Q) >= 1) if fe_arg == "best" else \
                    bool(ok and len(qi) >= MIN_CORR and len(L) >= 8)
                cell = cellbase + suffix
                os.makedirs(f"{out_root}/{cell}", exist_ok=True)
                np.savez_compressed(f"{out_root}/{cell}/{n}.npz", q1=Q[:, :3], q2=Q[:, 3:6], r1=L[:, :3], r2=L[:, 3:6],
                                    s_gt=al[0], R_gt=al[1], t_gt=al[2], qi=qi, ri=ri, perp=PERP, usable=usable)
                rows.append(dict(cell=cell, pid=n, walk=s, tune=s in TUNE, frontend=pick["fe"], n_q=int(len(Q)),
                                 n_r=int(len(L)), n_corr=int(len(qi)), n_corr_15cm=int(len(qi15)),
                                 q_overlap=float(len(qi) / max(len(Q), 1)), s_gt=float(al[0]),
                                 query_ate=al[3], usable=usable))
    os.makedirs(out_root, exist_ok=True)
    json.dump(dict(frontend=fe_arg, slam_variant=v, nfnd=nfnd, perp=PERP, max_ate=MAX_ATE, cap=cap, tune_walks=TUNE,
                   rule=("GT pose (ScanNet++ rule), SPLP fallback " + ",".join(FRONTEND_ORDER)) if fe_arg == "best"
                   else "ATE <= MAX_ATE and >= MIN_CORR GT corr",
                   maps=maps, pairs=rows), open(f"{out_root}/index.json", "w"), indent=1, default=float)
    print(f"frontend {fe_arg} (slam variant {v}, n_fnd>={nfnd})")
    for cell in ("spires_full", "spires_submap"):
        rr = [r for r in rows if r["cell"] == cell]
        if not rr:
            continue
        u = [r for r in rr if r["usable"]]
        print(f"{cell:20s} pairs {len(rr):3d}  usable {len(u):3d} (non-tune {sum(not r['tune'] for r in u)})  "
              f"median corr {np.median([r['n_corr'] for r in rr]):.0f}  median overlap {np.median([r['q_overlap'] for r in rr]):.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["quarters", "tune", "slam", "sfm", "refs", "pairs", "tuned", "all"])
    ap.add_argument("--frontend", default="best", help="pairs: best (SPLP fallback + GT-pose rule) | slam | sfm_lsd")
    ap.add_argument("--cap", type=int, default=4000, help="pairs --frontend best: longest lines kept in the pair npz")
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    steps = ["quarters", "slam", "refs", "pairs", "tuned", "pairs"] if a.cmd == "all" else [a.cmd]
    for st in steps:
        print(f"== {st}", flush=True)
        globals()[f"cmd_{st}"](a)


if __name__ == "__main__":
    main()
