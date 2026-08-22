#!/bin/bash
# run_pipeline.sh
# ===============
# Full pipeline: two RGB sequences → metric-scale map registration
#
#   Step 1  Export DA3 metric depth for SEQ01  (makes it RGB-D)
#   Step 2  RGB-D SLAM on SEQ01               → seq01_metric.db
#   Step 3  Mono SLAM on SEQ02                → seq02_map.db
#   Step 4  third_party/ScalePluckerNet SIM3 registration  → scale + rotation + translation
#
# Usage:
#   bash run_pipeline.sh [--dataset replica|7scenes] [--out_dir DIR] SEQ01_DIR SEQ02_DIR
#
#   --dataset   Camera preset: replica (default) or 7scenes
#   --out_dir   Directory to write map .db files (default: parent of SEQ01_DIR)
#   SEQ01_DIR   TUM-format dir: rgb/ (or color/) + rgb.txt  (metric reference via DA3)
#   SEQ02_DIR   TUM-format dir: rgb/ (or color/) + rgb.txt  (monocular, unknown scale)

set -e
REPO="$(cd "$(dirname "$0")" && pwd)"
PYTHON=/home/rueyday/miniconda3/envs/depth_anything/bin/python
SLAM_BUILD="$REPO/third_party/Structure-PLP-SLAM/build"
SLAM_DIR="$REPO/third_party/Structure-PLP-SLAM"
VOCAB="$SLAM_DIR/orb_vocab/orb_vocab.dbow2"
# Override with:  CKPT=/path/to/checkpoint.pth bash run_pipeline.sh ...
CKPT="${CKPT:-$REPO/third_party/ScalePluckerNet/output/synthetic/synthetic-v3/best_val_checkpoint.pth}"

# ── Parse arguments ───────────────────────────────────────────────────────────
DATASET="replica"
OUT_DIR=""

while [[ "$1" == --* ]]; do
    case "$1" in
        --dataset) DATASET="$2"; shift 2 ;;
        --out_dir) OUT_DIR="$2";  shift 2 ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

SEQ01="$(realpath "${1:?SEQ01_DIR required}")"
SEQ02="$(realpath "${2:?SEQ02_DIR required}")"

if [ -z "$OUT_DIR" ]; then
    OUT_DIR="$(dirname "$SEQ01")"
fi

# ── Select SLAM configs by dataset ────────────────────────────────────────────
if [ "$DATASET" = "7scenes" ]; then
    CFG_RGBD="$SLAM_DIR/example/tum_rgbd/7Scenes_rgbd.yaml"
    CFG_MONO="$REPO/configs/7scenes_mono.yaml"
else
    CFG_RGBD="$SLAM_DIR/example/replica/Replica_rgbd.yaml"
    CFG_MONO="$REPO/configs/replica_mono.yaml"
fi

MAP_SEQ01="$OUT_DIR/seq01_metric.db"
MAP_SEQ02="$OUT_DIR/seq02_map.db"

echo "============================================================"
echo " Dataset           : $DATASET"
echo " SEQ01 (metric ref): $SEQ01"
echo " SEQ02 (monocular) : $SEQ02"
echo " Output dir        : $OUT_DIR"
echo " RGBD config       : $CFG_RGBD"
echo " Mono config       : $CFG_MONO"
echo "============================================================"

# ── Step 1: DA3 metric depth for seq01 ────────────────────────────────────────
echo ""
echo "[ Step 1 ] Export DA3 metric depth for seq01"
echo "------------------------------------------------------------"
cd "$REPO"
$PYTHON tools/export_da3_depth.py --seq "$SEQ01" --dataset "$DATASET"

# ── Step 2: RGB-D SLAM on seq01 ───────────────────────────────────────────────
if [ -f "$MAP_SEQ01" ]; then
    echo ""
    echo "[ Step 2 ] Skipping RGB-D SLAM — $MAP_SEQ01 already exists"
else
    echo ""
    echo "[ Step 2 ] RGB-D SLAM on seq01 → $MAP_SEQ01"
    echo "------------------------------------------------------------"
    cd "$SLAM_DIR"
    "$SLAM_BUILD/run_tum_rgbd_slam_with_line" \
        -v "$VOCAB" \
        -c "$CFG_RGBD" \
        -d "$SEQ01" \
        --no-sleep \
        --auto-term \
        --eval-log \
        -p "$MAP_SEQ01"
    rm -f frame_trajectory.txt keyframe_trajectory.txt track_times.txt
fi

# ── Step 3: Mono SLAM on seq02 ────────────────────────────────────────────────
# tum_rgbd_sequence always reads depth.txt even in mono mode; generate a dummy
# one (same timestamps, same image paths) so the parser doesn't crash.
if [ ! -f "$SEQ02/depth.txt" ]; then
    echo "[ Step 3 ] Generating dummy depth.txt for seq02 (mono mode needs it)"
    grep -v '^#' "$SEQ02/rgb.txt" | grep -v '^$' \
        | awk '{print $1, $2}' > "$SEQ02/depth.txt"
    sed -i '1s/^/# depth images\n# timestamp filename\n#\n/' "$SEQ02/depth.txt"
fi

echo ""
echo "[ Step 3 ] Mono SLAM on seq02 → $MAP_SEQ02"
echo "------------------------------------------------------------"
"$SLAM_BUILD/run_tum_rgbd_slam_with_line" \
    -v "$VOCAB" \
    -c "$CFG_MONO" \
    -d "$SEQ02" \
    --no-sleep \
    --auto-term \
    --eval-log \
    -p "$MAP_SEQ02"
rm -f frame_trajectory.txt keyframe_trajectory.txt track_times.txt

# ── Step 4: third_party/ScalePluckerNet SIM3 registration ─────────────────────────────────
echo ""
echo "[ Step 4 ] third_party/ScalePluckerNet SIM3 registration"
echo "------------------------------------------------------------"
cd "$REPO"
$PYTHON third_party/ScalePluckerNet/register.py \
    --db_src "$MAP_SEQ02" \
    --db_tgt "$MAP_SEQ01" \
    --checkpoint "$CKPT" \
    --n_runs 30 \
    --n_iter 2000 \
    --topk 200

echo ""
echo "============================================================"
echo " Done."
echo "   seq01 metric map : $MAP_SEQ01"
echo "   seq02 mono map   : $MAP_SEQ02"
echo "============================================================"
