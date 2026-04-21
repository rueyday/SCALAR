#!/usr/bin/env bash
# Run Structure-PLP-SLAM monocular+lines on TUM RGB-D sequences.
# Usage: ./run_tum_plslam.sh [sequence_name]
# Example: ./run_tum_plslam.sh rgbd_dataset_freiburg1_desk
set -e

REPO="$(cd "$(dirname "$0")" && pwd)"
TUM_BASE="/mnt/crucial/TUM_RGBD-SLAM/TUM_RGBD-SLAM"
SEQ="${1:-rgbd_dataset_freiburg1_desk}"
SEQ_DIR="$TUM_BASE/$SEQ"

# Map sequence prefix to config file
case "$SEQ" in
    *freiburg1*) CONFIG="$REPO/Structure-PLP-SLAM/example/tum_rgbd/TUM_RGBD_mono_1.yaml" ;;
    *freiburg2*) CONFIG="$REPO/Structure-PLP-SLAM/example/tum_rgbd/TUM_RGBD_mono_2.yaml" ;;
    *freiburg3*) CONFIG="$REPO/Structure-PLP-SLAM/example/tum_rgbd/TUM_RGBD_mono_3.yaml" ;;
    *) echo "Unknown sequence prefix: $SEQ"; exit 1 ;;
esac

MAP_DB="tum_${SEQ}_map.db"
TRAJ_OUT="tum_${SEQ}_frame_trajectory.txt"

echo "Sequence : $SEQ"
echo "Config   : $CONFIG"
echo "Map DB   : $MAP_DB"

cd "$REPO/Structure-PLP-SLAM"

./build/run_tum_rgbd_slam_with_line \
    -v orb_vocab/orb_vocab.dbow2 \
    -d "$SEQ_DIR" \
    -c "$CONFIG" \
    --no-sleep --auto-term \
    -p "$MAP_DB" \
    --eval-log 2>&1 | tee "tum_${SEQ}_run_log.txt"

mv frame_trajectory.txt "$TRAJ_OUT" 2>/dev/null || true
echo ""
echo "Done. Run: /home/rueyday/miniconda3/bin/python tum_eval.py $SEQ"
