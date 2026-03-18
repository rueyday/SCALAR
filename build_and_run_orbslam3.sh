#!/usr/bin/env bash
# Build Pangolin (user-local) + ORB-SLAM3, then run monocular SLAM on 7-Scenes chess.
set -euo pipefail

ORBSLAM3_DIR="$HOME/ORB_SLAM3"
PANGOLIN_SRC="$HOME/Pangolin"
PANGOLIN_INSTALL="$HOME/.local"
SEQ_DIR="/home/rueyday/Downloads/chess/seq-01"
RESULTS_DIR="$HOME/orbslam3_results/chess_mono"
J=$(nproc)
CXX_FIXES="-include cstdint -include stdint.h -Wno-error=array-bounds -Wno-array-bounds"

mkdir -p "$RESULTS_DIR"

# ── 1. Build Pangolin v0.6 into ~/.local (no sudo) ───────────────────────────
if [[ ! -f "$PANGOLIN_INSTALL/lib/libpangolin.so" ]] && \
   [[ ! -f "$PANGOLIN_INSTALL/lib/x86_64-linux-gnu/libpangolin.so" ]] && \
   [[ -z "$(find "$PANGOLIN_INSTALL" -name 'libpangolin*' 2>/dev/null)" ]]; then
  echo "► Building Pangolin v0.6…"
  if [[ ! -d "$PANGOLIN_SRC" ]]; then
    git clone --depth 1 --branch v0.6 https://github.com/stevenlovegrove/Pangolin.git "$PANGOLIN_SRC"
  fi
  # Patch missing <cstdint> includes that break GCC 13
  for f in \
    "$PANGOLIN_SRC/include/pangolin/log/packetstream.h" \
    "$PANGOLIN_SRC/src/log/packetstream.cpp" \
    "$PANGOLIN_SRC/src/image/image_io_jpg.cpp" \
    "$PANGOLIN_SRC/src/image/image_io_bmp.cpp" \
    "$PANGOLIN_SRC/src/image/image_io_png.cpp"; do
    if [[ -f "$f" ]] && ! grep -q "#include <cstdint>" "$f"; then
      sed -i "1s|^|#include <cstdint>\n|" "$f"
      echo "  patched: $f"
    fi
  done
  cmake -S "$PANGOLIN_SRC" -B "$PANGOLIN_SRC/build" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="$PANGOLIN_INSTALL" \
    -DCMAKE_CXX_FLAGS="$CXX_FIXES" \
    -DBUILD_PANGOLIN_PYTHON=OFF \
    -DBUILD_EXAMPLES=OFF \
    -DBUILD_TESTS=OFF
  cmake --build "$PANGOLIN_SRC/build" -j"$J"
  cmake --install "$PANGOLIN_SRC/build"
  echo "  → Pangolin installed to $PANGOLIN_INSTALL"
else
  echo "► Pangolin already installed — skipping."
fi

# ── 2. Clone ORB-SLAM3 ────────────────────────────────────────────────────────
if [[ ! -d "$ORBSLAM3_DIR" ]]; then
  echo "► Cloning ORB-SLAM3…"
  git clone https://github.com/UZ-SLAMLab/ORB_SLAM3.git "$ORBSLAM3_DIR"
fi
cd "$ORBSLAM3_DIR"

# ── 3. Patch ORB-SLAM3 sources for GCC 13 ────────────────────────────────────
echo "► Patching ORB-SLAM3 for GCC 13…"
for f in \
  "$ORBSLAM3_DIR/include/System.h" \
  "$ORBSLAM3_DIR/src/LocalMapping.cc" \
  "$ORBSLAM3_DIR/src/LoopClosing.cc"; do
  if [[ -f "$f" ]] && ! grep -q "#include <unistd.h>" "$f"; then
    sed -i "1s|^|#include <unistd.h>\n|" "$f"
    echo "  patched: $f"
  fi
done

# ── 4. Build Thirdparty: DBoW2 ───────────────────────────────────────────────
echo "► Building DBoW2…"
cd "$ORBSLAM3_DIR/Thirdparty/DBoW2"
mkdir -p build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS="$CXX_FIXES"
make -j"$J"

# ── 5. Build Thirdparty: g2o ─────────────────────────────────────────────────
echo "► Building g2o…"
cd "$ORBSLAM3_DIR/Thirdparty/g2o"
mkdir -p build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS="$CXX_FIXES"
make -j"$J"

# ── 6. Build Thirdparty: Sophus (no tests) ───────────────────────────────────
echo "► Building Sophus…"
cd "$ORBSLAM3_DIR/Thirdparty/Sophus"
mkdir -p build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTS=OFF -DCMAKE_CXX_FLAGS="$CXX_FIXES"
make -j"$J"

# ── 7. Build ORB-SLAM3 ────────────────────────────────────────────────────────
if [[ ! -f "$ORBSLAM3_DIR/Examples/Monocular/mono_tum" ]]; then
  echo "► Building ORB-SLAM3…"
  cd "$ORBSLAM3_DIR"
  mkdir -p build && cd build
  cmake .. \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_FLAGS="$CXX_FIXES" \
    -DCMAKE_PREFIX_PATH="$PANGOLIN_INSTALL"
  make -j"$J"
  echo "  → ORB-SLAM3 built."
else
  echo "► ORB-SLAM3 already built — skipping."
fi

# ── 8. Prepare dataset in TUM monocular format ───────────────────────────────
echo "► Preparing TUM monocular dataset layout…"
python3 - <<'PYEOF'
import re, sys
from pathlib import Path

seq_dir = Path("/home/rueyday/Downloads/chess/seq-01")
out_dir = seq_dir / "orbslam3_mono"
rgb_dir = out_dir / "rgb"
rgb_dir.mkdir(parents=True, exist_ok=True)

color_files = sorted(seq_dir.glob("frame-*.color.png"))
if not color_files:
    sys.exit("No frame-XXXXXX.color.png files found!")

idx_re = re.compile(r"frame-(\d+)\.color\.png")
lines = []
for f in color_files:
    m = idx_re.match(f.name)
    if not m:
        continue
    idx = m.group(1)
    ts = int(idx)
    dst = rgb_dir / f"frame-{idx}.png"
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    dst.symlink_to(f.resolve())
    lines.append(f"{ts} rgb/frame-{idx}.png")

(out_dir / "rgb.txt").write_text("\n".join(lines) + "\n")
print(f"  → {len(lines)} frames, rgb.txt written.")
PYEOF

# ── 9. Write camera config ────────────────────────────────────────────────────
CONFIG="$ORBSLAM3_DIR/Examples/Monocular/7scenes_chess_mono.yaml"
cat > "$CONFIG" << 'YAML'
%YAML:1.0

Camera.type: "PinHole"
Camera.fx: 585.0
Camera.fy: 585.0
Camera.cx: 320.0
Camera.cy: 240.0
Camera.k1: 0.0
Camera.k2: 0.0
Camera.p1: 0.0
Camera.p2: 0.0
Camera.width:  640
Camera.height: 480
Camera.fps: 30.0
Camera.RGB: 1

ORBextractor.nFeatures: 1000
ORBextractor.scaleFactor: 1.2
ORBextractor.nLevels: 8
ORBextractor.iniThFAST: 20
ORBextractor.minThFAST: 7

Viewer.KeyFrameSize: 0.05
Viewer.KeyFrameLineWidth: 1.0
Viewer.GraphLineWidth: 0.9
Viewer.PointSize: 2.0
Viewer.CameraSize: 0.08
Viewer.CameraLineWidth: 3.0
Viewer.ViewpointX: 0.0
Viewer.ViewpointY: -0.7
Viewer.ViewpointZ: -1.8
Viewer.ViewpointF: 500.0
YAML

echo "  → Config written to $CONFIG"

# ── 10. Run mono_tum (headless via Xvfb) ─────────────────────────────────────
echo "► Running ORB-SLAM3 monocular SLAM…"
cd "$ORBSLAM3_DIR"
export LD_LIBRARY_PATH="$PANGOLIN_INSTALL/lib:$PANGOLIN_INSTALL/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"

xvfb-run -a --server-args="-screen 0 1280x720x24" \
  ./Examples/Monocular/mono_tum \
    Vocabulary/ORBvoc.txt \
    "$CONFIG" \
    "$SEQ_DIR/orbslam3_mono"

# ── 11. Save results ──────────────────────────────────────────────────────────
for f in KeyFrameTrajectory.txt CameraTrajectory.txt; do
  [[ -f "$f" ]] && cp "$f" "$RESULTS_DIR/" && echo "  → Saved $f to $RESULTS_DIR/"
done

echo ""
echo "══════════════════════════════════════════════════════"
echo " Done! Trajectory files in: $RESULTS_DIR"
echo "══════════════════════════════════════════════════════"
