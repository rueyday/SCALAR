#!/usr/bin/env python3
"""
rebuild_test_maps.py
====================
Rebuild all 7-Scenes SLAM test maps with the current (fixed) SLAM binary.

Phase 1 — RGBD on EVERY sequence of every scene; score each map against the
          scene mesh (tools/analyze_real_noise.py harness) and against GT
          trajectory (Umeyama SIM(3), equivalent to `evo_ape -as`).
          The best-scoring sequence becomes the scene reference
          <seq>_rgbd.db; the rest are discarded.
Phase 2 — Mono on all remaining sequences. A mono map is KEPT only if its
          trajectory aligns to GT with RMSE <= ALIGN_RMSE_MAX (align+scale)
          and it has enough lines/keyframes; otherwise it is discarded as a
          failed/drifted run.

Old maps are moved to attic/old_maps/, never deleted.
Progress + final report: output/rebuild_maps_report.txt (repo root output/).

Run detached:
  setsid nohup nice -n 10 python tools/rebuild_test_maps.py > output/rebuild_maps.log 2>&1 &
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_real_noise import evaluate_map, load_segments, read_db  # noqa: E402

ROOT      = Path(__file__).resolve().parent.parent
BASE      = ROOT / "test_data" / "7scenes"
SLAM_DIR  = ROOT / "third_party/Structure-PLP-SLAM"
BINARY    = SLAM_DIR / "build" / "run_tum_rgbd_slam_with_line"
VOCAB     = SLAM_DIR / "orb_vocab" / "orb_vocab.dbow2"
CFG_RGBD  = SLAM_DIR / "example" / "tum_rgbd" / "7Scenes_rgbd.yaml"
CFG_MONO  = ROOT / "configs" / "7scenes_mono.yaml"
ATTIC     = ROOT / "attic" / "old_maps"
REPORT    = ROOT / "output" / "rebuild_maps_report.txt"

SCENES = ["chess", "fire", "heads", "office", "pumpkin", "redkitchen", "stairs"]

ALIGN_RMSE_MAX = 0.30   # metres, Umeyama SIM(3) trajectory gate (evo -as equiv.)
MIN_LINES      = 40
MIN_KF         = 10
RUN_TIMEOUT    = 900    # seconds per SLAM run

SCORE_ARGS = SimpleNamespace(len_percentile=0, inlier_ang_deg=15.0,
                             inlier_perp_m=0.15)

_report_lines = []


def log(msg):
    print(msg, flush=True)
    _report_lines.append(msg)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(_report_lines) + "\n")


def run_slam(seq_dir: Path, cfg: Path, out_db: Path) -> bool:
    cmd = [str(BINARY), "-v", str(VOCAB), "-c", str(cfg), "-d", str(seq_dir),
           "--no-sleep", "--auto-term", "--eval-log", "-p", str(out_db)]
    try:
        subprocess.run(cmd, cwd=SLAM_DIR, timeout=RUN_TIMEOUT,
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
            f"inl={res['inlier_frac'] * 100:4.1f}%")


def main():
    ATTIC.mkdir(parents=True, exist_ok=True)
    assert BINARY.exists(), f"SLAM binary missing: {BINARY}"

    for scene in SCENES:
        scene_dir = BASE / scene
        mesh_db = BASE / "mesh" / f"{scene}_mesh.db"
        if not scene_dir.is_dir() or not mesh_db.exists():
            log(f"[skip scene] {scene}")
            continue
        mesh = load_segments(read_db(mesh_db), min_nfnd=0)

        seqs = sorted(d.name for d in scene_dir.iterdir()
                      if d.is_dir() and (d / "gt_tum.txt").exists())
        log(f"\n===== {scene}: {len(seqs)} sequences =====")

        # ── Phase 1: RGBD on every sequence, keep the best ───────────────────
        results = {}
        for seq in seqs:
            out_db = scene_dir / f"{seq}_rgbd.new.db"
            if not run_slam(scene_dir / seq, CFG_RGBD, out_db):
                log(f"  rgbd {seq}: SLAM run failed")
                out_db.unlink(missing_ok=True)
                continue
            res, why = score(out_db, scene_dir / seq / "gt_tum.txt", mesh)
            if res is None:
                log(f"  rgbd {seq}: unusable ({why})")
                out_db.unlink(missing_ok=True)
                continue
            ok = (res["align_rmse"] <= ALIGN_RMSE_MAX
                  and res["n_lines"] >= MIN_LINES and res["n_kf"] >= MIN_KF)
            log(f"  rgbd {seq}: {fmt(res)}{'' if ok else '  [FAILS GATE]'}")
            if ok:
                results[seq] = (res, out_db)
            else:
                out_db.unlink(missing_ok=True)

        if not results:
            log(f"  !! no usable RGBD run for {scene}; keeping old reference")
            best_seq = None
        else:
            # best = highest inlier fraction, tie-broken by absolute inliers
            best_seq = max(results,
                           key=lambda s: (results[s][0]["inlier_frac"],
                                          results[s][0]["n_inl"]))
            log(f"  → reference: {best_seq} "
                f"(inl={results[best_seq][0]['inlier_frac'] * 100:.1f}%)")

            # archive old maps, install the new reference
            for old in scene_dir.glob("*_rgbd.db"):
                shutil.move(str(old), ATTIC / f"{scene}_{old.name}")
            for seq, (_, db) in results.items():
                if seq == best_seq:
                    shutil.move(str(db), scene_dir / f"{seq}_rgbd.db")
                else:
                    db.unlink()

        # ── Phase 2: mono on all non-reference sequences ─────────────────────
        for old in scene_dir.glob("*_mono.db"):
            shutil.move(str(old), ATTIC / f"{scene}_{old.name}")

        for seq in seqs:
            if seq == best_seq:
                continue
            out_db = scene_dir / f"{seq}_mono.new.db"
            if not run_slam(scene_dir / seq, CFG_MONO, out_db):
                log(f"  mono {seq}: SLAM run failed — discarded")
                out_db.unlink(missing_ok=True)
                continue
            res, why = score(out_db, scene_dir / seq / "gt_tum.txt", mesh)
            if res is None:
                log(f"  mono {seq}: {why} — discarded")
                out_db.unlink(missing_ok=True)
                continue
            if (res["align_rmse"] > ALIGN_RMSE_MAX
                    or res["n_lines"] < MIN_LINES or res["n_kf"] < MIN_KF):
                log(f"  mono {seq}: {fmt(res)}  — DISCARDED (traj/size gate)")
                out_db.unlink(missing_ok=True)
                continue
            shutil.move(str(out_db), scene_dir / f"{seq}_mono.db")
            log(f"  mono {seq}: {fmt(res)}  — kept")

    log("\nAll scenes done.")


if __name__ == "__main__":
    main()
