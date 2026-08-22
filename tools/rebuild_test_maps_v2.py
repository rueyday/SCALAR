#!/usr/bin/env python3
"""
rebuild_test_maps_v2.py
=======================
Second-generation 7-Scenes test maps: DeepLSD line extraction + best-of-N
runs per map (SLAM is stochastic — probe 2026-07-08 showed both LSD and
DeepLSD occasionally drift on mono; on good runs DeepLSD wins decisively:
RGBD chess ref 58-60% -> 63% inlier w/ +40% more lines, mono chess seq02
40.5% -> 47.6%).

Per map (each installed *_rgbd.db / *_mono.db, plus mono sequences that v1
discarded): run SLAM N_RUNS times with DeepLSD, score each against the
scene mesh + GT trajectory, keep the best run that passes the gate, and
REPLACE the installed map only if it beats it (higher inlier_frac AND
trajectory RMSE within tolerance). Old maps archived to attic/old_maps_v1/.

Requires the DeepLSD ZMQ server:
  nohup <torch5090>/bin/python tools/deeplsd_server.py &

Run detached:
  setsid nohup nice -n 10 <torch5090>/bin/python -u tools/rebuild_test_maps_v2.py \
      > output/rebuild_maps_v2.log 2>&1 &
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_real_noise import evaluate_map, load_segments, read_db  # noqa: E402

ROOT      = Path(__file__).resolve().parent.parent
BASE      = ROOT / "test_data" / "7scenes"
SLAM_DIR  = ROOT / "third_party/Structure-PLP-SLAM"
BINARY    = SLAM_DIR / "build" / "run_tum_rgbd_slam_with_line"
VOCAB     = SLAM_DIR / "orb_vocab" / "orb_vocab.dbow2"
CFG_RGBD  = SLAM_DIR / "example" / "tum_rgbd" / "7Scenes_rgbd.yaml"
CFG_MONO  = ROOT / "configs" / "7scenes_mono.yaml"
ATTIC     = ROOT / "attic" / "old_maps_v1"
REPORT    = ROOT / "output" / "rebuild_maps_v2_report.txt"

SCENES = ["chess", "fire", "heads", "office", "pumpkin", "redkitchen", "stairs"]

N_RUNS         = 2      # best-of-N per map
ALIGN_RMSE_MAX = 0.30   # hard trajectory gate (m)
MIN_LINES      = 40
MIN_KF         = 10
RUN_TIMEOUT    = 1500   # office-length sequences exceeded 900 s under load
# 2026-07-08: DeepLSD dropped (user decision) — plain LSD + best-of-N gave
# most of the gain (chess seq03/04, fire rgbd improved during server-down
# windows) without the fragile GPU server dependency. Set USE_DEEPLSD=True
# and start tools/deeplsd_server.py to re-enable.
USE_DEEPLSD    = False
DEEPLSD_EP     = "tcp://localhost:5599"

SCORE_ARGS = SimpleNamespace(len_percentile=0, inlier_ang_deg=15.0,
                             inlier_perp_m=0.15)

_report_lines = []


def log(msg):
    print(msg, flush=True)
    _report_lines.append(msg)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(_report_lines) + "\n")


def run_slam(seq_dir: Path, cfg: Path, out_db: Path) -> bool:
    env = dict(os.environ)
    # the binary's baked RUNPATH predates the 2026-07-18 move to
    # third_party/ — point the loader at the moved lib dir explicitly
    env["LD_LIBRARY_PATH"] = (str(SLAM_DIR / "build" / "lib") + ":"
                              + env.get("LD_LIBRARY_PATH", ""))
    env.pop("DEEPLSD_SERVER", None)
    if USE_DEEPLSD:
        env["DEEPLSD_SERVER"] = DEEPLSD_EP
    cmd = [str(BINARY), "-v", str(VOCAB), "-c", str(cfg), "-d", str(seq_dir),
           "--no-sleep", "--auto-term", "--eval-log", "-p", str(out_db)]
    try:
        subprocess.run(cmd, cwd=SLAM_DIR, timeout=RUN_TIMEOUT, env=env,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                       check=False)
    except subprocess.TimeoutExpired:
        return False
    finally:
        for f in ["frame_trajectory.txt", "keyframe_trajectory.txt",
                  "track_times.txt"]:
            (SLAM_DIR / f).unlink(missing_ok=True)
    return out_db.exists() and out_db.stat().st_size > 10_000


def score(db_path: Path, gt_path: Path, mesh):
    try:
        res, why = evaluate_map(read_db(db_path), str(gt_path),
                                mesh[0], mesh[1], SCORE_ARGS)
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"
    return res, why


def fmt(res):
    return (f"{res['n_lines']:4d} lines {res['n_kf']:3d} KFs  "
            f"rmse={res['align_rmse'] * 100:5.1f}cm  "
            f"scale={res['gt_scale']:.3f}  "
            f"inl={res['inlier_frac'] * 100:4.1f}%  "
            f"dirP50={np.median(res['ang']):.2f}°")


def passes_gate(res):
    return (res is not None and res["align_rmse"] <= ALIGN_RMSE_MAX
            and res["n_lines"] >= MIN_LINES and res["n_kf"] >= MIN_KF)


def best_of_n(seq_dir: Path, cfg: Path, tag: str, gt: Path, mesh):
    """Run SLAM N_RUNS times, return (res, db_path) of the best gated run."""
    best = (None, None)
    for r in range(1, N_RUNS + 1):
        out_db = seq_dir.parent / f".{tag}.run{r}.db"
        if not run_slam(seq_dir, cfg, out_db):
            log(f"    run {r}: SLAM failed")
            out_db.unlink(missing_ok=True)
            continue
        res, why = score(out_db, gt, mesh)
        if res is None:
            log(f"    run {r}: unusable ({why})")
            out_db.unlink(missing_ok=True)
            continue
        gated = passes_gate(res)
        log(f"    run {r}: {fmt(res)}{'' if gated else '  [FAILS GATE]'}")
        if not gated:
            out_db.unlink(missing_ok=True)
            continue
        if best[0] is None or res["inlier_frac"] > best[0]["inlier_frac"]:
            if best[1] is not None:
                best[1].unlink(missing_ok=True)
            best = (res, out_db)
        else:
            out_db.unlink(missing_ok=True)
    return best


def replaces(v2, v1):
    """v2 replaces v1 iff higher inlier fraction and trajectory not
    meaningfully worse (<= 1.5x v1 or still under 8 cm)."""
    if v1 is None:
        return True                      # no installed map — install v2
    return (v2["inlier_frac"] > v1["inlier_frac"]
            and v2["align_rmse"] <= max(1.5 * v1["align_rmse"], 0.08))


def main():
    ATTIC.mkdir(parents=True, exist_ok=True)
    assert BINARY.exists(), f"SLAM binary missing: {BINARY}"
    if USE_DEEPLSD:
        # sanity: DeepLSD server must be up
        import zmq
        ctx = zmq.Context()
        s = ctx.socket(zmq.REQ)
        s.setsockopt(zmq.RCVTIMEO, 15000)
        s.setsockopt(zmq.LINGER, 0)
        s.connect(DEEPLSD_EP)
        probe = np.zeros((8, 8), np.uint8)
        import struct
        s.send(struct.pack("<ii", 8, 8) + probe.tobytes())
        s.recv()
        log(f"DeepLSD server OK at {DEEPLSD_EP}")
    else:
        log("Line extractor: plain LSD (DeepLSD disabled)")

    n_replaced = n_kept = n_new = 0
    for scene in SCENES:
        scene_dir = BASE / scene
        mesh_db = BASE / "mesh" / f"{scene}_mesh.db"
        if not scene_dir.is_dir() or not mesh_db.exists():
            log(f"[skip scene] {scene}")
            continue
        mesh = load_segments(read_db(mesh_db), min_nfnd=0)
        seqs = sorted(d.name for d in scene_dir.iterdir()
                      if d.is_dir() and (d / "gt_tum.txt").exists())
        rgbd_ref = {p.name.replace("_rgbd.db", "") for p in
                    scene_dir.glob("*_rgbd.db")}
        log(f"\n===== {scene} =====")

        for seq in seqs:
            gt = scene_dir / seq / "gt_tum.txt"
            mode = "rgbd" if seq in rgbd_ref else "mono"
            if mode == "mono" and seq in rgbd_ref:
                continue
            installed = scene_dir / f"{seq}_{mode}.db"
            v1_res = None
            if installed.exists():
                v1_res, _ = score(installed, gt, mesh)
            log(f"  {seq} ({mode})  v1: "
                f"{fmt(v1_res) if v1_res else 'none/unscorable'}")

            cfg = CFG_RGBD if mode == "rgbd" else CFG_MONO
            v2_res, v2_db = best_of_n(scene_dir / seq, cfg,
                                      f"{seq}_{mode}_v2", gt, mesh)
            if v2_res is None:
                log(f"    -> no gated v2 run; keeping v1")
                n_kept += 1
                continue
            if replaces(v2_res, v1_res):
                if installed.exists():
                    shutil.move(str(installed),
                                ATTIC / f"{scene}_{installed.name}")
                    n_replaced += 1
                    verdict = "REPLACED v1"
                else:
                    n_new += 1
                    verdict = "INSTALLED (v1 had none)"
                shutil.move(str(v2_db), installed)
                log(f"    -> {verdict}: inl "
                    f"{(v1_res['inlier_frac'] * 100 if v1_res else 0):.1f}% -> "
                    f"{v2_res['inlier_frac'] * 100:.1f}%")
            else:
                v2_db.unlink(missing_ok=True)
                n_kept += 1
                log(f"    -> v2 does not outperform; keeping v1")

    log(f"\nDone. replaced={n_replaced}  new={n_new}  kept-v1={n_kept}")


if __name__ == "__main__":
    main()
