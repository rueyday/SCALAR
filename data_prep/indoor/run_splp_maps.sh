#!/bin/bash
# run_splp_maps.sh — Structure-PLP-SLAM monocular LINE maps for ScanNet++ / NCLT.
#
# WHY: measured 2026-09-09, same scene/reference/matcher, only the mono front-end
# differs -- Structure-PLP-SLAM native 60.5% P@200 vs PL-SLAM+my triangulation
# 0.0%. KITTI already used these (mono_best.db, 1972 line landmarks) which is why
# that cell works; ScanNet++ and NCLT were on the triangulated maps and failed.
#
# FOUR TRAPS, all hit:
#   * run_tum_rgbd_slam is POINT-ONLY (writes a map with ZERO landmarks_line).
#     The line pipeline is run_tum_rgbd_slam_with_line.
#   * tum_rgbd_sequence REQUIRES depth.txt even in monocular mode; mono_tracking
#     only ever reads rgb_img_path_, so a copy of rgb.txt is inert and enough.
#   * the ZMQ line publisher walks the LIVE map from its own thread with NO lock
#     on the mapping module. It bound tcp://*:5557 by default (back-to-back runs
#     aborted on the held port) AND, worse, it read half-written cv::Mat
#     descriptors and corrupted the heap -- "corrupted double-linked list", abort
#     inside assign_keypoints_to_grid. It is now OPT-IN (empty --zmq-endpoint =
#     thread never started), which is why this script no longer passes one.
#   * build/ was configured with BUILD_WITH_MARCH_NATIVE=ON -> AVX2 -> Eigen wants
#     32-byte alignment while the external g2o assumes 16, so g2o SEGFAULTS in
#     global_bundle_adjuster::optimize() whenever monocular initialization runs
#     twice (i.e. after any tracking loss). That killed 8 of 30 ScanNet++ scenes.
#     build2/ is the same tree configured with BUILD_WITH_MARCH_NATIVE=OFF; it
#     recovers every one of them. USE build2. Configure notes in
#     data_prep/structure_plp_slam_build.md.
set -u
R=/home/rueyday/scale-aware-cross-modal-registration
S=$R/third_party/Structure-PLP-SLAM
B=${SPLP_BUILD:-build2}
export LD_LIBRARY_PATH="$S/$B/lib:${LD_LIBRARY_PATH:-}"
BIN=$S/$B/run_tum_rgbd_slam_with_line
VOC=$S/orb_vocab/orb_vocab.dbow2
OUT=${SPLP_OUT:-$R/evaluation/mono_maps/SPLP}
CFG=${SPLP_CFG:-$R/evaluation/configs_splp}
JOBS=${SPLP_JOBS:-3}
ONLY=${SPLP_ONLY:-}          # comma-separated sequence names, empty = all
FORCE=${SPLP_FORCE:-0}
TRIES=${SPLP_TRIES:-3}
say(){ echo "[$(date '+%F %T')] $*"; }

wanted(){ [ -z "$ONLY" ] && return 0; case ",$ONLY," in *",$1,"*) return 0;; esac; return 1; }

run_one(){   # cfg seqdir out
  local cfg=$1 seq=$2 out=$3
  [ "$FORCE" = 1 ] || { [ -s "$out" ] && { echo "  skip $(basename "$out")"; return 0; }; }
  [ -f "$seq/depth.txt" ] || cp "$seq/rgb.txt" "$seq/depth.txt" 2>/dev/null
  local log=${out%.db}.log rc=0 try=0
  # RETRIES: the four known crashes are fixed (see header), but mapping/loop
  # closing still run concurrently, so a residual race would show up as a
  # sporadic abort. A retry costs one run and turns a flake into a map.
  while [ $try -lt $TRIES ]; do
    try=$((try + 1))
    ( cd "$S" && timeout 3600 nice -n 15 "$BIN" -v "$VOC" -c "$cfg" -d "$seq" \
        --no-sleep --auto-term --frame-skip 1 \
        -p "$out" ) >"$log" 2>&1
    rc=$?
    [ -s "$out" ] && break
    [ $try -lt $TRIES ] && say "  retry $(basename "$out")  (attempt $try, rc=$rc)"
    cp "$log" "${log%.log}.try${try}.log" 2>/dev/null
  done
  if [ -s "$out" ]; then
    say "  OK   $(basename "$out")  ($(stat -c%s "$out") bytes, rc=$rc, try=$try)"
  else
    say "  FAIL $(basename "$out")  rc=$rc after $try tries  $(grep -m1 -oE 'SIGSEGV|SIGABRT|terminate|what\(\):.*' "$log" | head -1)"
  fi
}

sweep(){     # dataset seqroot cfgprefix
  local ds=$1 root=$2 pre=$3
  mkdir -p "$OUT/$ds"
  say "=== $ds ==="
  for d in $root/*/; do
    nm=$(basename "${d%/}"); cfg=$CFG/${pre}_${nm}.yaml
    [ -f "$cfg" ] || continue
    wanted "$nm" || continue
    while [ "$(jobs -rp | wc -l)" -ge "$JOBS" ]; do wait -n; done
    run_one "$cfg" "${d%/}" "$OUT/$ds/${nm}.db" &
  done
  wait
}

sweep scannetpp /mnt/crucial/scannetpp_seq scannetpp
sweep nclt      /mnt/crucial/nclt_seq      nclt
say "=== done ==="
