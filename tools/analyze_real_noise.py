#!/usr/bin/env python3
"""
analyze_real_noise.py
=====================
Measure the REAL noise statistics of mono SLAM line maps against the
scene mesh line clouds, to calibrate the third_party/ScalePluckerNet training-data
generator (scripts/generate_7scenes_dataset.py).

Method, per (scene, mono sequence):
  1. Load keyframe poses from <seq>_mono.db and GT camera poses from
     <seq>/gt_tum.txt; associate by timestamp.
  2. Umeyama SIM(3) alignment of keyframe centres -> GT centres.
     This is the *best global* mono->metric SIM3; residuals after it are
     exactly what registration faces (drift + line-fitting noise).
  3. Transform mono line endpoints to the metric frame; for every mono
     line find the best mesh line (perpendicular midpoint distance +
     direction angle).
  4. Report distributions: inlier fraction, direction error (deg),
     perpendicular offset (m), Plücker moment residual (m), and the
     direction structure of OUTLIER lines (isotropic vs scene-aligned).

Usage:
  python tools/analyze_real_noise.py [--scenes chess fire ...] [--len-percentile 0]
"""

import argparse
import glob
import os
import sys

import msgpack
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = os.path.join(ROOT, "test_data", "7scenes")

SCENES = ["chess", "fire", "heads", "office", "pumpkin", "redkitchen", "stairs"]


# ── Basic geometry ────────────────────────────────────────────────────────────

def quat_to_R(q):
    """[x, y, z, w] quaternion -> 3x3 rotation matrix."""
    x, y, z, w = q
    n = np.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def umeyama_sim3(src, dst):
    """Least-squares SIM(3) src->dst. Returns (s, R, t)."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    cov = xd.T @ xs / len(src)
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    var_s = (xs ** 2).sum() / len(src)
    s = np.trace(np.diag(D) @ S) / var_s
    t = mu_d - s * R @ mu_s
    return s, R, t


# ── Loaders ───────────────────────────────────────────────────────────────────

def load_keyframes(db):
    """-> (ts, cam_centre_world) arrays from a SLAM db."""
    ts_l, c_l = [], []
    for kf in db.get("keyframes", {}).values():
        R_cw = quat_to_R(kf["rot_cw"])
        t_cw = np.asarray(kf["trans_cw"], np.float64)
        ts_l.append(float(kf["ts"]))
        c_l.append(-R_cw.T @ t_cw)
    order = np.argsort(ts_l)
    return np.asarray(ts_l)[order], np.asarray(c_l)[order]


def load_segments(db, min_nfnd=3, min_len=0.01, len_percentile=0):
    """-> (N,3) p1, (N,3) p2 line segment endpoints (same filter as eval)."""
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
        raw.append((ln, p1, p2))
    if not raw:
        return np.zeros((0, 3)), np.zeros((0, 3))
    lens = np.array([r[0] for r in raw])
    thr = np.percentile(lens, len_percentile) if len_percentile > 0 else 0.0
    keep = [(p1, p2) for ln, p1, p2 in raw if ln >= thr]
    return (np.array([k[0] for k in keep]), np.array([k[1] for k in keep]))


def load_gt_tum(path):
    """gt_tum.txt -> (ts, position) arrays (camera-to-world translation)."""
    ts_l, p_l = [], []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            v = line.split()
            ts_l.append(float(v[0]))
            p_l.append([float(v[1]), float(v[2]), float(v[3])])
    return np.asarray(ts_l), np.asarray(p_l)


def read_db(path):
    with open(path, "rb") as f:
        return msgpack.unpack(f, raw=False)


# ── Matching ──────────────────────────────────────────────────────────────────

def match_lines(q1, q2, m1, m2):
    """For each query segment (q1,q2) find best mesh segment (m1,m2).

    Returns per-query: angle to best mesh line (rad), perpendicular
    distance of query midpoint to that mesh line (m), moment residual (m),
    and angle to the *directionally* nearest mesh line (for outlier stats).
    """
    qd = q2 - q1
    ql = np.linalg.norm(qd, axis=1, keepdims=True)
    qd = qd / ql
    qmid = (q1 + q2) / 2

    md = m2 - m1
    ml = np.linalg.norm(md, axis=1, keepdims=True)
    md = md / ml
    mmid = (m1 + m2) / 2

    # angles (Q, M)
    cosang = np.abs(qd @ md.T).clip(0, 1)
    ang = np.arccos(cosang)

    # perpendicular distance of query midpoint to each mesh *infinite* line
    diff = qmid[:, None, :] - m1[None, :, :]                       # (Q, M, 3)
    cross = np.cross(diff, md[None, :, :])
    perp = np.linalg.norm(cross, axis=2)                           # (Q, M)

    # combined score: distance in metres + angle weighted (1 rad ~ 1 m)
    score = perp + 1.0 * ang
    best = np.argmin(score, axis=1)
    rows = np.arange(len(qd))

    best_ang = ang[rows, best]
    best_perp = perp[rows, best]

    # Plücker moment residual against the matched mesh line
    qm = np.cross(qmid, qd)
    mm = np.cross(mmid[best], md[best])
    # sign-align directions before comparing moments
    sgn = np.sign((qd * md[best]).sum(1))[:, None]
    dm = np.linalg.norm(qm - sgn * mm, axis=1)

    ang_nearest_dir = ang.min(axis=1)  # closest direction anywhere in mesh
    return best_ang, best_perp, dm, ang_nearest_dir


# ── Main ──────────────────────────────────────────────────────────────────────

def evaluate_map(db, gt_path, m1, m2, args):
    """Score one SLAM line map against mesh segments (m1, m2).

    Returns dict of stats or (None, reason) on failure."""
    kf_ts, kf_c = load_keyframes(db)
    gt_ts, gt_p = load_gt_tum(gt_path)
    if len(kf_ts) < 8:
        return None, f"only {len(kf_ts)} keyframes"

    idx = np.searchsorted(gt_ts, kf_ts).clip(0, len(gt_ts) - 1)
    idx_lo = (idx - 1).clip(0)
    pick = np.where(np.abs(gt_ts[idx_lo] - kf_ts)
                    < np.abs(gt_ts[idx] - kf_ts), idx_lo, idx)
    ok = np.abs(gt_ts[pick] - kf_ts) < 0.02
    if ok.sum() < 8:
        return None, f"only {ok.sum()} timestamp matches"

    s, R, t = umeyama_sim3(kf_c[ok], gt_p[pick][ok])
    aligned = (s * (R @ kf_c[ok].T)).T + t
    rmse = float(np.sqrt(((aligned - gt_p[pick][ok]) ** 2).sum(1).mean()))

    q1, q2 = load_segments(db, len_percentile=args.len_percentile)
    if len(q1) < 10:
        return None, f"only {len(q1)} lines"
    q1m = (s * (R @ q1.T)).T + t
    q2m = (s * (R @ q2.T)).T + t

    ang, perp, dm, out_dirang = match_lines(q1m, q2m, m1, m2)
    inl = (np.rad2deg(ang) < args.inlier_ang_deg) & (perp < args.inlier_perp_m)
    return dict(
        n_lines=len(q1), n_kf=len(kf_ts), align_rmse=rmse, gt_scale=s,
        inlier_frac=float(inl.mean()), n_inl=int(inl.sum()),
        ang=np.rad2deg(ang[inl]), perp=perp[inl], dm=dm[inl],
        out_dirang=np.rad2deg(out_dirang[~inl]),
    ), None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", nargs="+", default=SCENES)
    ap.add_argument("--db", default=None,
                    help="score a single map .db instead of sweeping all scenes")
    ap.add_argument("--scene", default=None,
                    help="scene name for --db mode (picks the mesh reference)")
    ap.add_argument("--gt", default=None,
                    help="gt_tum.txt path for --db mode")
    ap.add_argument("--len-percentile", type=int, default=0,
                    help="mono line length filter, same as eval (default off)")
    ap.add_argument("--inlier-ang-deg", type=float, default=15.0)
    ap.add_argument("--inlier-perp-m", type=float, default=0.15)
    ap.add_argument("--max-align-rmse", type=float, default=0.30,
                    help="skip sequences whose SIM3 trajectory alignment is worse")
    args = ap.parse_args()

    # ── Single-map scoring mode ───────────────────────────────────────────────
    if args.db:
        assert args.scene and args.gt, "--db mode needs --scene and --gt"
        mesh_db = os.path.join(BASE, "mesh", f"{args.scene}_mesh.db")
        m1, m2 = load_segments(read_db(mesh_db), min_nfnd=0)
        res, why = evaluate_map(read_db(args.db), args.gt, m1, m2, args)
        if res is None:
            print(f"FAILED: {why}")
            sys.exit(1)
        def p(x, q):
            return np.percentile(x, q) if len(x) else float("nan")
        print(f"{os.path.basename(args.db)}: "
              f"{res['n_lines']} lines  {res['n_kf']} KFs  "
              f"align_rmse={res['align_rmse'] * 100:.1f}cm  "
              f"gt_scale={res['gt_scale']:.3f}")
        print(f"  inlier_frac      = {res['inlier_frac'] * 100:.1f}%  "
              f"({res['n_inl']}/{res['n_lines']})")
        print(f"  dir err (deg)    : P50={p(res['ang'], 50):.2f}  P90={p(res['ang'], 90):.2f}")
        print(f"  perp offset (m)  : P50={p(res['perp'], 50):.3f}  P90={p(res['perp'], 90):.3f}")
        print(f"  moment resid (m) : P50={p(res['dm'], 50):.3f}  P90={p(res['dm'], 90):.3f}")
        return

    all_ang, all_perp, all_dm = [], [], []
    all_out_dirang = []
    inlier_fracs, align_rmses, scales = [], [], []
    n_seq_ok, n_seq_skip = 0, 0

    for scene in args.scenes:
        mesh_db = os.path.join(BASE, "mesh", f"{scene}_mesh.db")
        if not os.path.exists(mesh_db):
            print(f"[skip] {scene}: no mesh db")
            continue
        m1, m2 = load_segments(read_db(mesh_db), min_nfnd=0)
        print(f"\n{scene}: {len(m1)} mesh lines")

        for mono_path in sorted(glob.glob(os.path.join(BASE, scene, "*_mono.db"))):
            seq = os.path.basename(mono_path).replace("_mono.db", "")
            gt_path = os.path.join(BASE, scene, seq, "gt_tum.txt")
            if not os.path.exists(gt_path):
                print(f"  {seq}: no gt_tum.txt, skipped")
                continue

            db = read_db(mono_path)
            kf_ts, kf_c = load_keyframes(db)
            gt_ts, gt_p = load_gt_tum(gt_path)
            if len(kf_ts) < 8:
                print(f"  {seq}: only {len(kf_ts)} keyframes, skipped")
                n_seq_skip += 1
                continue

            # associate keyframes to GT by timestamp
            idx = np.searchsorted(gt_ts, kf_ts)
            idx = idx.clip(0, len(gt_ts) - 1)
            idx_lo = (idx - 1).clip(0)
            pick = np.where(np.abs(gt_ts[idx_lo] - kf_ts)
                            < np.abs(gt_ts[idx] - kf_ts), idx_lo, idx)
            dt = np.abs(gt_ts[pick] - kf_ts)
            ok = dt < 0.02
            if ok.sum() < 8:
                print(f"  {seq}: only {ok.sum()} timestamp matches, skipped")
                n_seq_skip += 1
                continue

            s, R, t = umeyama_sim3(kf_c[ok], gt_p[pick][ok])
            aligned = (s * (R @ kf_c[ok].T)).T + t
            rmse = float(np.sqrt(((aligned - gt_p[pick][ok]) ** 2).sum(1).mean()))
            if rmse > args.max_align_rmse:
                print(f"  {seq}: alignment RMSE {rmse:.3f} m > "
                      f"{args.max_align_rmse} (SLAM failed/drifted), skipped")
                n_seq_skip += 1
                continue

            q1, q2 = load_segments(db, len_percentile=args.len_percentile)
            if len(q1) < 10:
                print(f"  {seq}: only {len(q1)} lines, skipped")
                n_seq_skip += 1
                continue
            # transform mono lines to metric frame with the GT SIM3
            q1m = (s * (R @ q1.T)).T + t
            q2m = (s * (R @ q2.T)).T + t

            ang, perp, dm, out_dirang = match_lines(q1m, q2m, m1, m2)
            inl = (np.rad2deg(ang) < args.inlier_ang_deg) & (perp < args.inlier_perp_m)
            frac = float(inl.mean())

            all_ang.append(np.rad2deg(ang[inl]))
            all_perp.append(perp[inl])
            all_dm.append(dm[inl])
            all_out_dirang.append(np.rad2deg(out_dirang[~inl]))
            inlier_fracs.append(frac)
            align_rmses.append(rmse)
            scales.append(s)
            n_seq_ok += 1
            print(f"  {seq}: {len(q1)} lines  align_rmse={rmse * 100:.1f}cm  "
                  f"gt_scale={s:.3f}  inlier_frac={frac * 100:.1f}%  "
                  f"({int(inl.sum())}/{len(q1)})")

    if not all_ang:
        print("no sequences analyzed")
        sys.exit(1)

    ang = np.concatenate(all_ang)
    perp = np.concatenate(all_perp)
    dm = np.concatenate(all_dm)
    outd = np.concatenate(all_out_dirang)

    def pct(x, ps=(25, 50, 75, 90, 95)):
        return "  ".join(f"P{p}={np.percentile(x, p):.3f}" for p in ps)

    print(f"\n{'=' * 74}")
    print(f"AGGREGATE over {n_seq_ok} sequences ({n_seq_skip} skipped)")
    print(f"{'=' * 74}")
    print(f"inlier fraction      : {pct(np.array(inlier_fracs))}")
    print(f"  (inlier = angle < {args.inlier_ang_deg} deg AND perp < "
          f"{args.inlier_perp_m} m, vs mesh)")
    print(f"align RMSE (m)       : {pct(np.array(align_rmses))}")
    print(f"GT scale (mono->met) : {pct(np.array(scales))}")
    print(f"\nMATCHED (inlier) line residuals — these are the *real* correspondence errors:")
    print(f"direction error (deg): {pct(ang)}")
    print(f"perp offset (m)      : {pct(perp)}")
    print(f"moment residual (m)  : {pct(dm)}")
    print(f"\nOUTLIER structure:")
    print(f"outlier direction angle to *nearest mesh direction* (deg): {pct(outd)}")
    iso = np.rad2deg(np.arccos(np.random.rand(100000)))  # isotropic baseline
    print(f"(isotropic baseline would be                             : {pct(iso)})")
    print("\nIf outlier directions hug the mesh direction set (small angles vs the")
    print("isotropic baseline), outliers are scene-structured -> the generator")
    print("should draw outliers from scene lines, not random isotropic lines.")


if __name__ == "__main__":
    main()
