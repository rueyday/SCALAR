#!/usr/bin/env python3
"""
restructure_7scenes_seq01ref.py
===============================
Move every scene's RGBD reference to seq01 (uniform rule — no cherry-picked
reference) and make ALL other sequences mono queries.

Note: 46 sequences is the COMPLETE official 7-Scenes release (pumpkin has
no seq04/05, redkitchen no seq09/10 — numbering gaps, nothing missing).

Per scene (chess, heads, office, pumpkin, redkitchen — fire and stairs
already use seq01 as reference):
  1. build seq01 RGBD map (best-of-N, gated on mesh inliers + traj RMSE)
  2. build a mono map for the OLD reference sequence
  3. on success: archive old ref rgbd + old seq01 mono to
     attic/old_maps_seq01ref/, install the new maps
  If the seq01 RGBD build fails its gate the scene keeps the old layout
  (loud in the report) — never leave a scene half-migrated.

Also retries mono SLAM for pumpkin/seq08 and redkitchen/seq02 (never got
a map in v1/v2).

Existing mono maps whose role does not change are kept as-is.

Run detached:
  setsid nohup nice -n 10 <torch5090>/bin/python -u \
      tools/restructure_7scenes_seq01ref.py \
      > output/restructure_seq01ref.log 2>&1 &
"""
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rebuild_test_maps_v2 as R
from analyze_real_noise import load_segments, read_db

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "test_data" / "7scenes"
ATTIC = ROOT / "attic" / "old_maps_seq01ref"

# scene -> old reference sequence (becomes a mono query)
MIGRATE = {"chess": "seq05", "heads": "seq02", "office": "seq09",
           "pumpkin": "seq03", "redkitchen": "seq13"}
# mono maps that never built in v1/v2 — one more attempt, 3 runs
RETRY_MONO = [("pumpkin", "seq08"), ("redkitchen", "seq02")]

R.REPORT = ROOT / "output" / "restructure_seq01ref_report.txt"
R.N_RUNS = 2


def build(scene, seq, mode, mesh, n_runs=None):
    if n_runs is not None:
        R.N_RUNS = n_runs
    cfg = R.CFG_RGBD if mode == "rgbd" else R.CFG_MONO
    gt = BASE / scene / seq / "gt_tum.txt"
    R.log(f"  building {scene}/{seq} ({mode}), best of {R.N_RUNS}")
    res, db = R.best_of_n(BASE / scene / seq, cfg, f"{seq}_{mode}_new",
                          gt, mesh)
    R.N_RUNS = 2
    return res, db


def main():
    ATTIC.mkdir(parents=True, exist_ok=True)
    assert R.BINARY.exists()
    R.log("=== 7-Scenes seq01-reference restructure ===")

    for scene, old_ref in MIGRATE.items():
        sd = BASE / scene
        mesh = load_segments(read_db(BASE / "mesh" / f"{scene}_mesh.db"),
                             min_nfnd=0)
        R.log(f"\n===== {scene}: ref {old_ref} -> seq01 =====")

        ref_res, ref_db = build(scene, "seq01", "rgbd", mesh)
        if ref_res is None:
            ref_res, ref_db = build(scene, "seq01", "rgbd", mesh, n_runs=1)
        if ref_res is None:
            R.log(f"  !! seq01 RGBD failed gate — {scene} keeps old layout")
            continue

        mono_res, mono_db = build(scene, old_ref, "mono", mesh)

        # transactional install
        old_rgbd = sd / f"{old_ref}_rgbd.db"
        old_mono01 = sd / "seq01_mono.db"
        if old_rgbd.exists():
            shutil.move(str(old_rgbd), ATTIC / f"{scene}_{old_rgbd.name}")
        if old_mono01.exists():
            shutil.move(str(old_mono01), ATTIC / f"{scene}_{old_mono01.name}")
        shutil.move(str(ref_db), sd / "seq01_rgbd.db")
        R.log(f"  -> installed seq01_rgbd.db ({R.fmt(ref_res)})")
        if mono_res is not None:
            shutil.move(str(mono_db), sd / f"{old_ref}_mono.db")
            R.log(f"  -> installed {old_ref}_mono.db ({R.fmt(mono_res)})")
        else:
            R.log(f"  !! {scene}/{old_ref} mono failed gate — query dropped "
                  f"(was the old reference)")

    for scene, seq in RETRY_MONO:
        mesh = load_segments(read_db(BASE / "mesh" / f"{scene}_mesh.db"),
                             min_nfnd=0)
        R.log(f"\n===== retry {scene}/{seq} (mono, never built) =====")
        res, db = build(scene, seq, "mono", mesh, n_runs=3)
        if res is not None:
            shutil.move(str(db), BASE / scene / f"{seq}_mono.db")
            R.log(f"  -> installed {seq}_mono.db ({R.fmt(res)})")
        else:
            R.log(f"  !! still no gated run — {scene}/{seq} stays unmapped")

    R.log("\nDone.")


if __name__ == "__main__":
    main()
