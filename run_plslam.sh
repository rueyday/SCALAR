#!/usr/bin/env bash
set -e
REPO="$(cd "$(dirname "$0")" && pwd)"
BINARY="$REPO/Thirdparty/pl-slam/build/plslam_dataset_no_mrpt"
DATASET="${1:-/home/rueyday/Downloads/chess/seq-01}"

# Use 7scenes_chess.yaml if it exists in repo, otherwise fall back to Thirdparty config
if [ -f "$REPO/7scenes_chess.yaml" ]; then
    CONFIG="$REPO/7scenes_chess.yaml"
else
    CONFIG="$REPO/Thirdparty/pl-slam/config/config_chess.yaml"
fi

OUTDIR="$REPO/pl_slam_results"
mkdir -p "$OUTDIR"

echo "Binary:  $BINARY"
echo "Dataset: $DATASET"
echo "Config:  $CONFIG"
echo "Output:  $OUTDIR"

"$BINARY" "$DATASET" \
    -c "$CONFIG" \
    -p "$OUTDIR/trajectory.txt" \
    -n 0 -o 0 -s 1 2>&1 | tee "$OUTDIR/run_log.txt"
