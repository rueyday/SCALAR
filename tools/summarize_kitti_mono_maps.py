#!/usr/bin/env python3
"""Summarise KITTI monocular line maps for qualitative review.

Emits one JSON blob holding, per sequence: the SIM3-aligned keyframe track, the
GT track, a decimated top-down projection of the line landmarks, and the scale
statistics that matter for a single-scale SIM3 registration model (global scale
is arbitrary by construction; what we care about is how much it *drifts*).

    python tools/summarize_kitti_mono_maps.py -o output/kitti_mono_survey.json
"""
import argparse
import json
import os

import msgpack
import numpy as np

KITTI_ROOT = os.environ.get("KITTI_ROOT", "/mnt/crucial/kitti")
MAP_DIR = "test_data/kitti"


def quat_to_R(q):
    """OpenVSLAM stores rotations as [x, y, z, w]."""
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def umeyama_sim3(src, dst):
    """Least-squares similarity taking src -> dst. Returns (scale, R, t)."""
    src_c, dst_c = src - src.mean(0), dst - dst.mean(0)
    U, S, Vt = np.linalg.svd(dst_c.T @ src_c)
    d = np.sign(np.linalg.det(U @ Vt))
    S[-1] *= d
    R = U @ np.diag([1, 1, d]) @ Vt
    s = S.sum() / (src_c ** 2).sum()
    return s, R, dst.mean(0) - s * (R @ src.mean(0))


def load_map(path):
    with open(path, "rb") as f:
        d = msgpack.unpack(f, raw=False, strict_map_key=False)
    centres, ts = [], []
    for kf in d["keyframes"].values():
        R = quat_to_R(kf["rot_cw"])
        centres.append(-R.T @ np.array(kf["trans_cw"]))
        ts.append(kf["ts"])
    order = np.argsort(ts)
    lines = np.array([l["pos_w"] for l in d.get("landmarks_line", {}).values()])
    return (np.array(centres)[order], np.array(ts)[order],
            lines, len(d.get("landmarks", {})))


def summarize(seq, suffix="mono_lines", label="", max_lines=40000):
    path = f"{MAP_DIR}/{seq}_{suffix}.db"
    if not os.path.exists(path):
        return None
    C, ts, lines, n_pts = load_map(path)
    name = f"{seq} {label}".strip()
    if len(C) < 10:
        return {"seq": name, "failed": True, "n_kf": len(C)}

    times = np.loadtxt(f"{KITTI_ROOT}/sequences/{seq}/times.txt")
    gt = np.loadtxt(f"{KITTI_ROOT}/poses/{seq}.txt").reshape(-1, 3, 4)[:, :, 3]
    idx = np.clip(np.searchsorted(times, ts), 0, len(gt) - 1)
    G = gt[idx]

    s, R, t = umeyama_sim3(C, G)
    aligned = (s * (R @ C.T).T) + t
    ate = np.linalg.norm(G - aligned, axis=1)

    # Local scale = GT step / map step per keyframe interval. Its spread across
    # the sequence is the mono scale drift a single global SIM3 cannot absorb.
    step_c = np.linalg.norm(np.diff(C, axis=0), axis=1)
    step_g = np.linalg.norm(np.diff(G, axis=0), axis=1)
    ok = step_c > 1e-9
    local = step_g[ok] / step_c[ok]
    drift = local / s  # 1.0 == matches the single global scale

    # Line landmarks, carried through the same SIM3 so the cloud sits in the GT
    # frame alongside the trajectory. max_lines is a viewer budget, not a filter:
    # keep it above the real landmark count so the cloud shown is the whole map.
    if len(lines):
        keep = np.argsort(-np.linalg.norm(lines[:, 3:] - lines[:, :3], axis=1))[:max_lines]
        L = lines[keep]
        a = (s * (R @ L[:, :3].T).T) + t
        b = (s * (R @ L[:, 3:].T).T) + t
        seg = np.concatenate([a, b], axis=1)   # x0,y0,z0, x1,y1,z1
    else:
        seg = np.zeros((0, 6))

    return {
        "seq": name,
        "failed": False,
        "lines_shown": int(len(seg)),
        "n_kf": int(len(C)),
        "n_pts": int(n_pts),
        "n_lines": int(len(lines)),
        "n_frames": int(len(gt)),
        "frame_span": [int(idx[0]), int(idx[-1])],
        "coverage": float((idx[-1] - idx[0] + 1) / len(gt)),
        "global_scale": float(s),
        "path_gt_m": float(np.linalg.norm(np.diff(G, axis=0), axis=1).sum()),
        "ate_mean": float(ate.mean()),
        "ate_med": float(np.median(ate)),
        "ate_max": float(ate.max()),
        "drift_p10": float(np.percentile(drift, 10)),
        "drift_p90": float(np.percentile(drift, 90)),
        "drift_iqr": float(np.percentile(drift, 75) - np.percentile(drift, 25)),
        # KITTI GT poses are in the camera frame: +x right, +y down, +z forward,
        # so x/z is the ground plane and y needs flipping for an upright view.
        "traj_est": np.round(aligned, 2).tolist(),
        "traj_gt": np.round(G, 2).tolist(),
        "drift": np.round(drift, 4).tolist(),
        "ate": np.round(ate, 3).tolist(),
        # flat [x0,y0,z0,x1,y1,z1, ...]; nesting this triples the page weight
        "lines": np.round(seg, 1).ravel().tolist(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqs", default="00,01,02,03,04,05,06,07,08,09,10")
    ap.add_argument("--variants", default="mono_lines:",
                    help="comma-separated <db-suffix>[:<label>] to include")
    ap.add_argument("-o", "--out", default="output/kitti_mono_survey.json")
    args = ap.parse_args()

    variants = []
    for v in args.variants.split(","):
        suffix, _, label = v.partition(":")
        variants.append((suffix, label))

    out = []
    for seq in args.seqs.split(","):
        for suffix, label in variants:
            r = summarize(seq.strip(), suffix, label)
            if r is None:
                continue
            if r["failed"]:
                print(f"seq {r['seq']}: FAILED ({r['n_kf']} keyframes)")
            else:
                print(f"seq {r['seq']:>10s}: {r['n_kf']:4d} kf  {r['n_lines']:6d} lines  "
                      f"cov {r['coverage']*100:5.1f}%  scale {r['global_scale']:7.3f}  "
                      f"drift p10-p90 {r['drift_p10']:.2f}-{r['drift_p90']:.2f}  "
                      f"ATE {r['ate_mean']:7.2f} m")
            out.append(r)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
