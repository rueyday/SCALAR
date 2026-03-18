#!/usr/bin/env bash
# ══════════════════════════════════════════════════════════════════════════════
#  run_orbslam3_chess.sh
#  Full workflow: build image → prepare dataset → run ORB-SLAM3 RGB-D
# ══════════════════════════════════════════════════════════════════════════════
set -euo pipefail

# ── User-configurable paths ─────────────────────────────────────────────────
# Absolute path to the 7-Scenes *chess* sequence on your HOST machine.
# Download from: https://www.microsoft.com/en-us/research/project/rgb-d-dataset-7-scenes/
# Extract so the layout is:  $CHESS_SEQ_HOST/frame-000000.color.png  etc.
CHESS_SEQ_HOST="/home/rueyday/Downloads/chess/seq-01"

# Where ORB-SLAM3 will write trajectory results (host path)
RESULTS_HOST="${HOME}/orbslam3_results/chess"

# Docker image name
IMAGE="orbslam3:latest"

# ── 1. Sanity check ──────────────────────────────────────────────────────────
if [[ ! -d "$CHESS_SEQ_HOST" ]]; then
  echo "ERROR: Dataset directory not found: $CHESS_SEQ_HOST"
  echo "       Download 7-Scenes chess from:"
  echo "       https://www.microsoft.com/en-us/research/project/rgb-d-dataset-7-scenes/"
  exit 1
fi

mkdir -p "$RESULTS_HOST"

# ── 2. Build Docker image (skipped if already built) ────────────────────────
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if ! docker image inspect "$IMAGE" &>/dev/null; then
  echo "► Building Docker image $IMAGE  (this takes 15–30 min the first time)…"
  docker build -t "$IMAGE" "$SCRIPT_DIR"
else
  echo "► Docker image $IMAGE already exists — skipping build."
fi

# ── 3. Prepare dataset inside a temporary container ─────────────────────────
echo "► Preparing 7-Scenes association file…"
docker run --rm \
  -v "$CHESS_SEQ_HOST":/dataset/chess_seq:ro \
  -v "$CHESS_SEQ_HOST":/dataset/chess_out \
  -v "$SCRIPT_DIR/prepare.py":/tmp/prepare_7scenes.py:ro \
  "$IMAGE" \
  python3 /tmp/prepare_7scenes.py \
    --seq_dir  /dataset/chess_seq \
    --out_dir  /dataset/chess_out/orbslam3

ASSOC_FILE="$CHESS_SEQ_HOST/orbslam3/associations.txt"
if [[ ! -f "$ASSOC_FILE" ]]; then
  echo "ERROR: Association file not created. Check the prepare step above."
  exit 1
fi
echo "  → Association file: $ASSOC_FILE"

# ── 4. Run ORB-SLAM3 RGB-D ───────────────────────────────────────────────────
echo "► Running ORB-SLAM3 RGB-D on chess seq-01…"

# Display forwarding — uses host X11 for Pangolin GUI.
# If you don't have a display (headless server), add --no-display below
# and comment out the DISPLAY / xhost lines, then recompile ORB-SLAM3
# with Pangolin disabled (not supported natively yet — see notes in README).
xhost +local:docker 2>/dev/null || true

docker run --rm -it \
  --env DISPLAY="$DISPLAY" \
  --env QT_X11_NO_MITSHM=1 \
  -v /tmp/.X11-unix:/tmp/.X11-unix \
  -v "$CHESS_SEQ_HOST/orbslam3":/dataset:ro \
  -v "$RESULTS_HOST":/results \
  -v "$SCRIPT_DIR/7scenes_chess.yaml":/ORB_SLAM3/Examples/RGB-D/7scenes_chess.yaml:ro \
  "$IMAGE" \
  bash -c "
    cd /ORB_SLAM3
    ./Examples/RGB-D/rgbd_tum \
      Vocabulary/ORBvoc.txt \
      Examples/RGB-D/7scenes_chess.yaml \
      /dataset \
      /dataset/associations.txt
    # Copy trajectory output
    [ -f KeyFrameTrajectory.txt ] && cp KeyFrameTrajectory.txt /results/
    [ -f CameraTrajectory.txt   ] && cp CameraTrajectory.txt   /results/
    echo '─────────────────────────────────────────────────────────────────'
    echo 'Done! Trajectory files saved to: $RESULTS_HOST'
    echo '─────────────────────────────────────────────────────────────────'
  "

xhost -local:docker 2>/dev/null || true