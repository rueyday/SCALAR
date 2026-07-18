#!/bin/bash
# build_test_data.sh
# ==================
# Full test-data pipeline.  Three phases:
#
#   Phase 1 — Setup
#     prepare_test_data.py: creates directory trees with symlinks, rgb.txt,
#     depth.txt (GT depth), gt_tum.txt.
#
#   Phase 2 — SLAM runs (GT depth + monocular)
#     7-Scenes: for each scene pick the sequence with the most Canny edges
#     (= most visible structure) → run that one as RGB-D with GT Kinect depth
#     (→ seq??_rgbd.db).  Run all other sequences as monocular (→ seq??_mono.db).
#
#     Replica: for each scene run the full 2000-frame sequence as RGB-D with
#     GT synthetic depth (→ full_rgbd.db), then run the three 666-frame segments
#     as monocular (→ seg01_mono.db … seg03_mono.db).
#
#   Phase 3 — DA3 metric depth maps (do last; requires depth_anything env)
#     For each RGB-D reference sequence, also export DA3 metric depth and run
#     a second RGB-D SLAM pass (→ seq??_da3.db / full_da3.db).
#
#   Phase 4 — Evaluate
#     eval_test_data.py: counts landmarks and keyframes per DB, prints a
#     quality table, and updates the README.
#
# Usage:
#   bash build_test_data.sh [options]
#
#   --skip-prep   Skip prepare_test_data.py (directories already set up)
#   --skip-da3    Skip Phase 3 (no DA3 environment available)
#   --only 7scenes|replica   Run only one dataset
#   --scene NAME  Run only one scene (e.g. --scene chess)

set -euo pipefail

REPO="$(cd "$(dirname "$0")" && pwd)"
SLAM_BUILD="$REPO/third_party/Structure-PLP-SLAM/build"
SLAM_BIN="$SLAM_BUILD/run_tum_rgbd_slam_with_line"
VOCAB="$REPO/third_party/Structure-PLP-SLAM/orb_vocab/orb_vocab.dbow2"

# Python that has scipy/numpy (for prepare_test_data.py, eval_test_data.py, pick_best)
PYTHON_BASE=/home/rueyday/miniconda3/envs/torch5090/bin/python3
# Python that has depth_anything_3 (for DA3 export, Phase 3 only)
PYTHON_DA3=/home/rueyday/miniconda3/envs/depth_anything/bin/python

# SLAM configs
CFG_7S_RGBD="$REPO/third_party/Structure-PLP-SLAM/example/tum_rgbd/7Scenes_rgbd.yaml"
CFG_7S_MONO="$REPO/configs/7scenes_mono.yaml"
CFG_REP_RGBD="$REPO/third_party/Structure-PLP-SLAM/example/replica/Replica_rgbd_gt.yaml"
CFG_REP_RGBD_DA3="$REPO/third_party/Structure-PLP-SLAM/example/replica/Replica_rgbd.yaml"
CFG_REP_MONO="$REPO/configs/replica_mono.yaml"

TEST_DATA="$REPO/test_data"
LOG_DIR="$TEST_DATA/logs"
mkdir -p "$LOG_DIR"

# ── CLI args ──────────────────────────────────────────────────────────────────
SKIP_PREP=0
SKIP_DA3=0
ONLY=""
SCENE_FILTER=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --skip-prep) SKIP_PREP=1; shift ;;
        --skip-da3)  SKIP_DA3=1;  shift ;;
        --only)      ONLY="$2";   shift 2 ;;
        --scene)     SCENE_FILTER="$2"; shift 2 ;;
        *) echo "Unknown arg: $1"; exit 1 ;;
    esac
done

# ── Helpers ───────────────────────────────────────────────────────────────────

run_slam() {
    # run_slam <seq_dir> <config_yaml> <output_db> <log_label>
    local seq_dir="$1" cfg="$2" out_db="$3" label="$4"
    local log="$LOG_DIR/${label}.log"

    if [ -f "$out_db" ]; then
        echo "  [skip] $(basename "$out_db") already exists"
        return
    fi

    # Mono mode needs a depth.txt; if not present, generate a dummy one
    # (depth files are never read in mono mode).
    if [[ "$cfg" == *mono* ]] || [[ "$cfg" == *Mono* ]]; then
        if [ ! -f "$seq_dir/depth.txt" ]; then
            grep -v '^#' "$seq_dir/rgb.txt" | grep -v '^$' \
                | awk '{print $1, $2}' > "$seq_dir/depth.txt"
            sed -i '1s/^/# depth (dummy for mono)\n# timestamp filename\n#\n/' \
                "$seq_dir/depth.txt"
        fi
    fi

    echo "  → $(basename "$out_db")"
    cd "$REPO/third_party/Structure-PLP-SLAM"
    "$SLAM_BIN" \
        -v "$VOCAB" \
        -c "$cfg" \
        -d "$seq_dir" \
        --no-sleep \
        --auto-term \
        --eval-log \
        -p "$out_db" \
        > "$log" 2>&1
    rm -f frame_trajectory.txt keyframe_trajectory.txt track_times.txt
    cd "$REPO"
}

# Pick the sequence directory with the most average Canny edges across 5 sample
# frames.  Prints the full path to the winning seq dir.
pick_best_seq() {
    local scene_dir="$1"
    "$PYTHON_BASE" - "$scene_dir" <<'PYEOF'
import sys, cv2, numpy as np
from pathlib import Path

scene_dir = Path(sys.argv[1])
seq_dirs  = sorted(scene_dir.glob('seq??'))
if not seq_dirs:
    sys.exit(1)

best_seq, best_score = None, -1.0
for seq in seq_dirs:
    img_dir = seq / 'color'
    if not img_dir.exists():
        img_dir = seq / 'rgb'
    frames = sorted(list(img_dir.glob('*.png')) + list(img_dir.glob('*.jpg')))
    if not frames:
        continue
    idx = np.linspace(0, len(frames) - 1, 5, dtype=int)
    score = 0.0
    for i in idx:
        img = cv2.imread(str(frames[i]), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        score += float(cv2.Canny(img, 50, 150).sum()) / 255.0
    score /= 5.0
    if score > best_score:
        best_score, best_seq = score, seq

print(str(best_seq))
PYEOF
}

# ── Phase 1: Setup directories ────────────────────────────────────────────────

if [ "$SKIP_PREP" -eq 0 ]; then
    echo "================================================================"
    echo "  Phase 1: Setting up directory trees"
    echo "================================================================"
    cd "$REPO"
    "$PYTHON_BASE" tools/prepare_test_data.py
fi

# ── Phase 2a: 7-Scenes ────────────────────────────────────────────────────────

if [[ -z "$ONLY" || "$ONLY" == "7scenes" ]]; then
    echo ""
    echo "================================================================"
    echo "  Phase 2a: 7-Scenes SLAM"
    echo "================================================================"

    for scene_dir in "$TEST_DATA/7scenes"/*/; do
        scene=$(basename "$scene_dir")
        [[ -n "$SCENE_FILTER" && "$scene" != "$SCENE_FILTER" ]] && continue
        echo ""
        echo "── $scene ──────────────────────────────────────────────────"

        best_seq=$(pick_best_seq "$scene_dir")
        if [ -z "$best_seq" ]; then
            echo "  [warn] No sequences found, skipping"
            continue
        fi
        best_name=$(basename "$best_seq")
        echo "  RGB-D reference (most edges): $best_name"

        # RGB-D with GT depth
        run_slam "$best_seq" "$CFG_7S_RGBD" \
            "$scene_dir/${best_name}_rgbd.db" \
            "7scenes_${scene}_${best_name}_rgbd"

        # Monocular on all other sequences
        for seq_dir in "$scene_dir"seq??/; do
            [ -d "$seq_dir" ] || continue
            seq_name=$(basename "$seq_dir")
            [ "$seq_dir" -ef "$best_seq" ] && continue
            run_slam "$seq_dir" "$CFG_7S_MONO" \
                "$scene_dir/${seq_name}_mono.db" \
                "7scenes_${scene}_${seq_name}_mono"
        done
    done
fi

# ── Phase 2b: Replica ─────────────────────────────────────────────────────────

if [[ -z "$ONLY" || "$ONLY" == "replica" ]]; then
    echo ""
    echo "================================================================"
    echo "  Phase 2b: Replica SLAM"
    echo "================================================================"

    for scene_dir in "$TEST_DATA/replica"/*/; do
        scene=$(basename "$scene_dir")
        [[ -n "$SCENE_FILTER" && "$scene" != "$SCENE_FILTER" ]] && continue
        echo ""
        echo "── $scene ──────────────────────────────────────────────────"

        full_dir="$scene_dir/full"
        if [ ! -d "$full_dir" ]; then
            echo "  [warn] $full_dir not found, skipping"
            continue
        fi

        # RGB-D on full sequence with GT depth
        run_slam "$full_dir" "$CFG_REP_RGBD" \
            "$scene_dir/full_rgbd.db" \
            "replica_${scene}_full_rgbd"

        # Monocular on each 500-frame segment
        for seg_dir in "$scene_dir"seg??/; do
            [ -d "$seg_dir" ] || continue
            seg_name=$(basename "$seg_dir")
            run_slam "$seg_dir" "$CFG_REP_MONO" \
                "$scene_dir/${seg_name}_mono.db" \
                "replica_${scene}_${seg_name}_mono"
        done
    done
fi

# ── Phase 3: DA3 maps (do last) ───────────────────────────────────────────────

if [ "$SKIP_DA3" -eq 0 ]; then
    echo ""
    echo "================================================================"
    echo "  Phase 3: DA3 depth maps (run after all GT maps are done)"
    echo "================================================================"

    if [ ! -f "$PYTHON_DA3" ]; then
        echo "  [warn] DA3 python not found at $PYTHON_DA3 — skipping Phase 3"
        echo "         Re-run with a working DA3 env or pass --skip-da3"
    else
        # 7-Scenes: DA3 map for each scene's RGB-D reference sequence
        if [[ -z "$ONLY" || "$ONLY" == "7scenes" ]]; then
            for scene_dir in "$TEST_DATA/7scenes"/*/; do
                scene=$(basename "$scene_dir")
                [[ -n "$SCENE_FILTER" && "$scene" != "$SCENE_FILTER" ]] && continue
                # Find the _rgbd.db to determine which seq was the reference
                rgbd_db=$(ls "$scene_dir"*_rgbd.db 2>/dev/null | head -1)
                [ -z "$rgbd_db" ] && continue
                best_name=$(basename "$rgbd_db" _rgbd.db)
                seq_dir="$scene_dir/$best_name"
                [ -d "$seq_dir" ] || continue
                out_da3="$scene_dir/${best_name}_da3.db"
                if [ -f "$out_da3" ]; then
                    echo "  [skip] $(basename "$out_da3") already exists"
                    continue
                fi
                echo "  DA3 export: $scene/$best_name"
                cd "$REPO"
                "$PYTHON_DA3" tools/export_da3_depth.py --seq "$seq_dir" --dataset 7scenes \
                    >> "$LOG_DIR/da3_7scenes_${scene}_${best_name}.log" 2>&1
                run_slam "$seq_dir" "$CFG_7S_RGBD" \
                    "$out_da3" \
                    "7scenes_${scene}_${best_name}_da3"
            done
        fi

        # Replica: DA3 map for each scene's full/ sequence
        if [[ -z "$ONLY" || "$ONLY" == "replica" ]]; then
            for scene_dir in "$TEST_DATA/replica"/*/; do
                scene=$(basename "$scene_dir")
                [[ -n "$SCENE_FILTER" && "$scene" != "$SCENE_FILTER" ]] && continue
                full_dir="$scene_dir/full"
                [ -d "$full_dir" ] || continue
                out_da3="$scene_dir/full_da3.db"
                if [ -f "$out_da3" ]; then
                    echo "  [skip] $out_da3 already exists"
                    continue
                fi
                echo "  DA3 export: $scene/full"
                cd "$REPO"
                "$PYTHON_DA3" tools/export_da3_depth.py --seq "$full_dir" --dataset replica \
                    >> "$LOG_DIR/da3_replica_${scene}_full.log" 2>&1
                run_slam "$full_dir" "$CFG_REP_RGBD_DA3" \
                    "$out_da3" \
                    "replica_${scene}_full_da3"
            done
        fi
    fi
fi

# ── Phase 4: Evaluate ─────────────────────────────────────────────────────────

echo ""
echo "================================================================"
echo "  Phase 4: Evaluating results"
echo "================================================================"
cd "$REPO"
"$PYTHON_BASE" tools/eval_test_data.py

echo ""
echo "================================================================"
echo "  All done.  Logs in $LOG_DIR/"
echo "================================================================"
