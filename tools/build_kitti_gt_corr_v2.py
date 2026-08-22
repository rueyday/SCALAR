#!/usr/bin/env python3
"""
build_kitti_gt_corr_v2.py — drift-corrected KITTI GT line correspondences.

The v1 builder (build_kitti_gt_correspondences.py) applies ONE global rigid
Sim(3) (Umeyama of query keyframe centres onto KITTI GT) and gates at
15 deg / 0.5 m. That is fine for the near-metric, low-drift camlines maps
(align RMSE ~1 m) but collapses on the true mono maps (mono_best: align
RMSE 3.4-15.6 m, scale 8.8-38.7): non-rigid trajectory drift moves genuinely
co-located lines many metres apart, so almost no correspondence survives the
0.5 m gate (04: 4, 06: excluded).

v2 fixes the LABELS, not the maps: every query line is warped by the SE(3)
correction of its reference keyframe (the transform taking the globally
aligned SLAM keyframe pose onto its GT pose), with a per-keyframe local
scale factor estimated from a temporal window (mono scale drift). The GT
Sim(3) used by the EVAL (s_gt, R_gt, t_gt in the npz) stays the global
rigid Umeyama — the solver estimates one Sim(3), so the target is rigid;
only the correspondence labels use the piecewise warp.

Per pair saves test_data/kitti/gt_corr/<seq>_<query>.npz (same core fields
as v1 so downstream tools are unchanged):
    q1, q2, r1, r2        raw (SLAM-frame) query / ref segments, len_pct 40
    s_gt, R_gt, t_gt      GLOBAL rigid GT Sim(3) (eval target)
    corr (K,2), ang_deg, perp_m   drift-corrected labels
    rmse_m, warp_med_m, warp_p90_m, sigma_med   QC extras
plus gt_corr/index.txt.

GT camera: KITTI poses are cam0; the mono maps are built from cam2/cam3
(output/kitti_camera_choice.json), so GT positions are offset by the
per-sequence calib baseline before alignment.

Usage: python tools/build_kitti_gt_corr_v2.py [--seqs 03,04,05,06,07,10]
           [--query mono_best] [--ref lidarv3] [--ang 15] [--perp 0.5]
           [--window 10] [--no-local-scale]
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_real_noise import quat_to_R, read_db, umeyama_sim3  # noqa: E402
from build_gt_correspondences import gt_correspondences  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = os.path.join(ROOT, "test_data", "kitti")
OUT = os.path.join(BASE, "gt_corr")
KITTI_ROOT = "/mnt/crucial/kitti"
CAM_CHOICE = os.path.join(ROOT, "output", "kitti_camera_choice.json")


def cam_x_offset(seq, cam):
    """x-position of cam2/cam3 in the cam0 frame, from the sequence calib."""
    if cam in (None, "cam0", 0):
        return 0.0
    with open(os.path.join(KITTI_ROOT, "sequences", seq, "calib.txt")) as f:
        for ln in f:
            if ln.startswith(f"P{str(cam)[-1]}:"):
                P = np.array([float(x) for x in ln.split()[1:]]).reshape(3, 4)
                return float(-P[0, 3] / P[0, 0])
    raise RuntimeError(f"no {cam} in calib for seq {seq}")


def load_segments_ref(db, min_nfnd=3, min_len=0.01, len_percentile=0):
    """load_segments (same filters, same order) + per-line ref keyframe id."""
    raw = []
    for lm in db.get("landmarks_line", {}).values():
        if lm.get("n_fnd", 0) < min_nfnd:
            continue
        pw = lm.get("pos_w") or lm.get("pos")
        if pw is None or len(pw) < 6:
            continue
        p1 = np.asarray(pw[:3], np.float64)
        p2 = np.asarray(pw[3:6], np.float64)
        ln = np.linalg.norm(p2 - p1)
        if ln < min_len:
            continue
        rk = lm.get("ref_keyfrm", lm.get("1st_keyfrm", -1))
        raw.append((ln, p1, p2, rk if rk is not None else -1))
    if not raw:
        return (np.zeros((0, 3)),) * 2 + (np.zeros(0, np.int64),)
    lens = np.array([r[0] for r in raw])
    thr = np.percentile(lens, len_percentile) if len_percentile > 0 else 0.0
    keep = [(p1, p2, rk) for ln, p1, p2, rk in raw if ln >= thr]
    return (np.array([k[0] for k in keep]), np.array([k[1] for k in keep]),
            np.array([k[2] for k in keep], np.int64))


class DriftWarp:
    """Piecewise (per-keyframe) SLAM-world -> GT-world warp.

    Global Sim(3) Umeyama first; then per matched keyframe an SE(3)
    correction A_k (aligned SLAM pose -> GT pose) with a local scale
    sigma_k from a +/-window of matched keyframes.
    """

    def __init__(self, db, seq, x_off=0.0, window=10, ts_tol=0.05,
                 local_scale=True):
        poses = np.loadtxt(os.path.join(KITTI_ROOT, "poses", f"{seq}.txt"))
        times = np.loadtxt(os.path.join(KITTI_ROOT, "sequences", seq,
                                        "times.txt"))
        P = poses.reshape(-1, 3, 4)
        gt_R, gt_p = P[:, :, :3], P[:, :, 3]
        gt_p = gt_p + np.einsum("nij,j->ni", gt_R,
                                np.array([x_off, 0.0, 0.0]))

        ids, ts_l, Rwc_l, c_l = [], [], [], []
        for kid, kf in db.get("keyframes", {}).items():
            R_cw = quat_to_R(kf["rot_cw"])
            t_cw = np.asarray(kf["trans_cw"], np.float64)
            ids.append(int(kid)); ts_l.append(float(kf["ts"]))
            Rwc_l.append(R_cw.T); c_l.append(-R_cw.T @ t_cw)
        order = np.argsort(ts_l)
        self.kf_ts_by_id = {ids[i]: ts_l[i] for i in range(len(ids))}
        ts = np.asarray(ts_l)[order]
        Rwc = np.asarray(Rwc_l)[order]
        c = np.asarray(c_l)[order]

        idx = np.searchsorted(times, ts).clip(0, len(times) - 1)
        idx_lo = (idx - 1).clip(0)
        pick = np.where(np.abs(times[idx_lo] - ts) < np.abs(times[idx] - ts),
                        idx_lo, idx)
        ok = np.abs(times[pick] - ts) < ts_tol
        if ok.sum() < 8:
            raise RuntimeError(f"only {ok.sum()} timestamp matches")
        self.mts = ts[ok]
        mRwc, mc = Rwc[ok], c[ok]
        self.G_R = gt_R[pick[ok]]
        self.G_p = gt_p[pick[ok]]

        s, R, t = umeyama_sim3(mc, self.G_p)
        self.s, self.R, self.t = s, R, np.asarray(t).reshape(3)
        self.c_al = (s * (R @ mc.T)).T + self.t
        self.R_al = np.einsum("ij,njk->nik", R, mRwc)
        self.rmse = float(np.sqrt(((self.c_al - self.G_p) ** 2)
                                  .sum(1).mean()))

        n = len(self.mts)
        self.sigma = np.ones(n)
        if local_scale:
            for k in range(n):
                lo, hi = max(0, k - window), min(n, k + window + 1)
                dg = np.linalg.norm(self.G_p[lo:hi] - self.G_p[k], axis=1)
                da = np.linalg.norm(self.c_al[lo:hi] - self.c_al[k], axis=1)
                m = da > 1.0
                if m.sum() >= 3:
                    self.sigma[k] = np.clip(np.median(dg[m] / da[m]),
                                            0.5, 2.0)

    MAX_ANCHOR_M = 80.0

    def kf_index_for(self, ref_ids, mids_global):
        """Matched-keyframe index per line.

        Primary anchor is the line's ref keyframe (temporally correct: at
        map revisits the drift correction differs between passes and the
        spatial nearest keyframe can belong to the wrong pass). Fallback to
        the spatially nearest matched keyframe when the ref ids are
        degenerate (some maps store ref_keyfrm=0 for every line — a 0.5 deg
        pose-noise 'correction' applied at a 130 m lever arm fabricates
        metres of warp) or the anchor sits > MAX_ANCHOR_M from the line."""
        ref_ids = np.asarray(ref_ids)
        vals, counts = np.unique(ref_ids, return_counts=True)
        degenerate = counts.max() > 0.5 * len(ref_ids) if len(vals) else True
        nearest = np.array([
            int(np.linalg.norm(self.c_al - m, axis=1).argmin())
            for m in mids_global])
        if degenerate:
            return nearest
        out = np.empty(len(ref_ids), np.int64)
        for i, rk in enumerate(ref_ids):
            t = self.kf_ts_by_id.get(int(rk))
            if t is None:
                out[i] = nearest[i]; continue
            j = int(np.abs(self.mts - t).argmin())
            far = np.linalg.norm(self.c_al[j] - mids_global[i])
            out[i] = j if far <= self.MAX_ANCHOR_M else nearest[i]
        return out

    def apply_global(self, x):
        return (self.s * (self.R @ x.T)).T + self.t

    def warp(self, x, k):
        """x: (N,3) raw SLAM points; k: (N,) matched-kf index."""
        xg = self.apply_global(x)
        loc = self.sigma[k, None] * (xg - self.c_al[k])
        return (np.einsum("nij,nj->ni", self.G_R[k],
                          np.einsum("nji,nj->ni", self.R_al[k], loc))
                + self.G_p[k])


def build_pair(warp, q1, q2, qref, r1, r2, ang, perp):
    mids_g = warp.apply_global((q1 + q2) / 2)
    k = warp.kf_index_for(qref, mids_g)
    w1, w2 = warp.warp(q1, k), warp.warp(q2, k)
    corr, a, p = gt_correspondences(w1, w2, r1, r2, 1.0, np.eye(3),
                                    np.zeros(3), ang, perp)
    wmag = np.linalg.norm(warp.warp((q1 + q2) / 2, k) - mids_g, axis=1)
    return corr, a, p, wmag


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqs", default="03,04,05,06,07,10")
    ap.add_argument("--query", default="mono_best")
    ap.add_argument("--ref", default="lidarv3")
    ap.add_argument("--ang", type=float, default=15.0)
    ap.add_argument("--perp", type=float, default=1.0,
                    help="main gate; a 0.5 m tight count is also reported "
                         "(0.5 m at KITTI map extent is proportionally far "
                         "stricter than the 7-Scenes 0.15 m gate)")
    ap.add_argument("--len-percentile", type=int, default=40)
    ap.add_argument("--window", type=int, default=10)
    ap.add_argument("--no-local-scale", action="store_true")
    ap.add_argument("--cam", default=None,
                    help="camera override (cam0/cam2/cam3); default = "
                         "kitti_camera_choice.json for mono_best, cam0 else")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    cam_choice = (json.load(open(CAM_CHOICE))
                  if os.path.exists(CAM_CHOICE) else {})

    from analyze_real_noise import load_segments  # noqa: E402
    lines = [f"# KITTI GT corr v2 (drift-corrected): per-ref-keyframe SE(3)"
             f" + local scale (win {args.window}), angle<{args.ang} deg,"
             f" perp<{args.perp} m, len_pct {args.len_percentile}",
             "# pair  n_corr  n_tight(0.5m)  n_corr_rigid  n_query_matched"
             "  n_query  n_ref  rmse_m  warp_med_m  warp_p90_m"]
    for seq in args.seqs.split(","):
        qpath = os.path.join(BASE, f"{seq}_{args.query}.db")
        rpath = os.path.join(BASE, "lidar_lines", f"{seq}_{args.ref}.db")
        if not (os.path.exists(qpath) and os.path.exists(rpath)):
            print(f"{seq}: missing data"); continue
        cam = args.cam or (cam_choice.get(seq)
                           if args.query.startswith("mono") else "cam0")
        x_off = cam_x_offset(seq, cam)
        qdb = read_db(qpath)
        try:
            warp = DriftWarp(qdb, seq, x_off=x_off, window=args.window,
                             local_scale=not args.no_local_scale)
        except RuntimeError as e:
            print(f"{seq}: {e}"); continue
        q1, q2, qref = load_segments_ref(
            qdb, len_percentile=args.len_percentile)
        r1, r2 = load_segments(read_db(rpath),
                               len_percentile=args.len_percentile)
        corr, a, p, wmag = build_pair(warp, q1, q2, qref, r1, r2,
                                      args.ang, args.perp)
        # rigid baseline count for the report
        corr_r, _, _ = gt_correspondences(q1, q2, r1, r2, warp.s, warp.R,
                                          warp.t, args.ang, args.perp)
        n_tight = int((p < 0.5).sum())
        nq_matched = len(np.unique(corr[:, 0])) if len(corr) else 0
        np.savez_compressed(
            os.path.join(OUT, f"{seq}_{args.query}.npz"),
            q1=q1.astype(np.float32), q2=q2.astype(np.float32),
            r1=r1.astype(np.float32), r2=r2.astype(np.float32),
            s_gt=warp.s, R_gt=warp.R, t_gt=warp.t,
            corr=corr, ang_deg=a.astype(np.float32),
            perp_m=p.astype(np.float32),
            rmse_m=warp.rmse, warp_med_m=float(np.median(wmag)),
            warp_p90_m=float(np.percentile(wmag, 90)),
            sigma_med=float(np.median(warp.sigma)), cam=str(cam))
        lines.append(
            f"{seq}/{args.query}  {len(corr)}  {n_tight}  {len(corr_r)}"
            f"  {nq_matched}  {len(q1)}  {len(r1)}  {warp.rmse:.2f}"
            f"  {np.median(wmag):.2f}  {np.percentile(wmag, 90):.2f}")
        print(lines[-1], flush=True)

    # merge with existing index rows (keyed on the pair column) so runs
    # over different --query values don't clobber each other
    idx_path = os.path.join(OUT, "index.txt")
    old = {}
    if os.path.exists(idx_path):
        for ln in open(idx_path):
            ln = ln.rstrip("\n")
            if ln and not ln.startswith("#"):
                old[ln.split()[0]] = ln
    for ln in lines[2:]:
        old[ln.split()[0]] = ln
    with open(idx_path, "w") as f:
        f.write("\n".join(lines[:2] + [old[k] for k in sorted(old)]) + "\n")
    print(f"\nwrote {idx_path}")


if __name__ == "__main__":
    main()
