#!/bin/bash
# run_pipeline.sh
# ===============
# Full pipeline: two RGB sequences → metric-scale map registration
#
#   Step 1  Export DA3 metric depth for SEQ01  (makes it RGB-D)
#   Step 2  RGB-D SLAM on SEQ01               → seq01_metric.db
#   Step 3  Mono SLAM on SEQ02                → seq02_map.db
#   Step 4  ScalePluckerNet SIM3 registration  → scale + rotation + translation
#   Step 5  Open3D visualisation of aligned maps
#
# Usage:
#   bash run_pipeline.sh [SEQ01_DIR [SEQ02_DIR]]
#
#   SEQ01_DIR  TUM-format dir with rgb/ + rgb.txt  (metric reference, RGB-D via DA3)
#              Default: test_data/seq01
#   SEQ02_DIR  TUM-format dir with rgb/ + rgb.txt  (monocular, unknown scale)
#              Default: test_data/seq02
#
# Prerequisites:
#   conda activate depth_anything
#   Structure-PLP-SLAM already built in Structure-PLP-SLAM/build/

set -e
REPO="$(cd "$(dirname "$0")" && pwd)"
PYTHON=/home/rueyday/miniconda3/envs/depth_anything/bin/python
SLAM_BUILD="$REPO/Structure-PLP-SLAM/build"
SLAM_DIR="$REPO/Structure-PLP-SLAM"
VOCAB="$SLAM_DIR/orb_vocab/orb_vocab.dbow2"
CFG_RGBD="$SLAM_DIR/example/replica/Replica_rgbd.yaml"
CFG_MONO="$SLAM_DIR/example/replica/Replica_mono.yaml"
CKPT="$REPO/ScalePluckerNet/output/slam_map/2026-05-20-slam-maps-v14/best_val_checkpoint.pth"

SEQ01="${1:-$REPO/test_data/seq01}"
SEQ02="${2:-$REPO/test_data/seq02}"
MAP_SEQ01="$REPO/seq01_metric.db"
MAP_SEQ02="$REPO/Structure-PLP-SLAM/seq02_map.db"

echo "============================================================"
echo " SEQ01 (metric ref) : $SEQ01"
echo " SEQ02 (monocular)  : $SEQ02"
echo "============================================================"

# ── Step 1: DA3 metric depth for seq01 ────────────────────────────────────────
echo ""
echo "[ Step 1 ] Export DA3 metric depth for seq01"
echo "------------------------------------------------------------"
cd "$REPO"
$PYTHON export_da3_depth.py --seq "$SEQ01"

# ── Step 2: RGB-D SLAM on seq01 ───────────────────────────────────────────────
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

# ── Step 3: Mono SLAM on seq02 ────────────────────────────────────────────────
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

# ── Step 4: ScalePluckerNet SIM3 registration ─────────────────────────────────
echo ""
echo "[ Step 4 ] ScalePluckerNet SIM3 registration"
echo "------------------------------------------------------------"
cd "$REPO"
$PYTHON ScalePluckerNet/register.py \
    --db_src "$MAP_SEQ02" \
    --db_tgt "$MAP_SEQ01" \
    --checkpoint "$CKPT" \
    --n_runs 30 \
    --n_iter 2000 \
    --topk 200

# ── Step 5: Visualise aligned maps ────────────────────────────────────────────
echo ""
echo "[ Step 5 ] Opening registration visualisation (close window to exit)"
echo "------------------------------------------------------------"
DISPLAY="${DISPLAY:-:1}" $PYTHON visualize_registration_single.py \
    --checkpoint "$CKPT" \
    --topk 200 \
    --n_runs 30 \
    --n_iter 2000

echo ""
echo "============================================================"
echo " Done."
echo "   seq01 metric map : $MAP_SEQ01"
echo "   seq02 mono map   : $MAP_SEQ02"
echo "============================================================"
