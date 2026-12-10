#!/bin/bash
# Structure-PLP-SLAM monocular line map for one spacecraft TUM sequence.
#   data_prep/space/run_splp.sh test_data/space/seq/<seq> [tries]
# Writes test_data/space/mono/<seq>.db (+ .log). Config generated from the
# sequence's K.txt with the ScanNet++ template (data_prep/indoor/make_splp_configs.py),
# stock 1000-keypoint ORB budget (more features measured WORSE, CLAUDE.md §3b).
set -u
R=$(cd "$(dirname "$0")/../.." && pwd)
SEQ=$(cd "$1" && pwd); NAME=$(basename "$SEQ"); TRIES=${2:-3}
S=$R/third_party/Structure-PLP-SLAM
BIN=$S/build2/run_tum_rgbd_slam_with_line
OUT=$R/test_data/space/mono; CFG=$R/test_data/space/configs_splp
mkdir -p "$OUT" "$CFG"
R_ROOT=$R python3 - "$SEQ" "$CFG/$NAME.yaml" "$NAME" <<'EOF'
import sys, os, importlib.util, numpy as np
from PIL import Image
seq, out, name = sys.argv[1:4]
spec = importlib.util.spec_from_file_location('m', os.environ['R_ROOT'] + '/data_prep/indoor/make_splp_configs.py')
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
K = np.loadtxt(f'{seq}/K.txt')
ts = [float(l.split()[0]) for l in open(f'{seq}/rgb.txt') if l.strip() and not l.startswith('#')]
first = [l.split()[1] for l in open(f'{seq}/rgb.txt') if l.strip() and not l.startswith('#')][0]
w, h = Image.open(f'{seq}/{first}').size
fps = round(1.0 / np.median(np.diff(ts)), 1)
open(out, 'w').write(m.TPL.format(name=name, fx=K[0,0], fy=K[1,1], cx=K[0,2], cy=K[1,2], fps=fps, w=w, h=h))
EOF
export LD_LIBRARY_PATH=$S/build2/lib:${LD_LIBRARY_PATH:-}
cd "$S"
for t in $(seq 1 "$TRIES"); do
  rm -f "$OUT/$NAME.db"
  timeout 3600 nice -n 15 "$BIN" -v "$S/orb_vocab/orb_vocab.dbow2" -c "$CFG/$NAME.yaml" -d "$SEQ" \
      --no-sleep --auto-term --frame-skip 1 -p "$OUT/$NAME.db" > "$OUT/$NAME.log" 2>&1
  [ -s "$OUT/$NAME.db" ] && { echo "$NAME ok (try $t)"; exit 0; }
done
echo "$NAME FAILED"; exit 1
