#!/bin/bash
# v114 (v113 continued to ep300, stopped early at ep284 by Ruey 2026-11-03: "stop the training to see if additional
# iterations help") vs v113 vs v102.  Forward v114 best-val + last on ScanNet++ (948) and space (784), merge the cached
# v113/v102 correspondences of the same pairs (same code, same line draw), then ONE solver run over every model:
# 11 paired seeds, the default config + the two topk/nsamp configs of v113_confirm11.  Spires is skipped: its cell is
# being rebuilt (data_prep/outdoor/spires_cell_rebuild.md).
#   systemd-run --user --unit=v114-eval -p MemoryMax=24G -p OOMPolicy=continue --working-directory=$PWD bash research/fullrange_sp/runs/eval_v114.sh
set -u
R=$(cd "$(dirname "$0")/../../.." && pwd); cd "$R"
source ~/miniconda3/etc/profile.d/conda.sh; conda activate torch5090
S=third_party/ScalePluckerNet/output; E=evaluation/fullrange_sp/solver_sweep; V=$S/synthetic_fsp8/v114_fsp8_ext250
log() { echo "[$(date +%T)] $*"; }
for c in sn:ScanNet++:evaluation/fwd_cache_scannetpp948_v113_v102.pkl ot:space:evaluation/fwd_cache_space157_spires_v113_v102.pkl; do
  IFS=: read tag cells old <<< "$c"
  new=evaluation/fwd_cache_${tag}_v114.pkl
  if [ ! -s $new ]; then
    log "forward v114 on $cells"
    CELLS=$cells python research/fullrange_sp/solver_sweep.py forward \
      --ckpt v114_best=$V/best_val_checkpoint.pth --ckpt v114_last=$V/checkpoint.pth --cache $new || exit 1
    python - $new $old <<'PY' || exit 1
import pickle, sys
new, old = (pickle.load(open(f, "rb")) for f in sys.argv[1:3])
idx = {(p["cell"], p["pid"]): i for i, p in enumerate(old["pairs"])}
sel = [idx[(p["cell"], p["pid"])] for p in new["pairs"]]
for p, i in zip(new["pairs"], sel):   # same pairs and the same pair-seeded line draw
    q = old["pairs"][i]
    assert p["Pq"].shape == q["Pq"].shape and (p["Pq"] == q["Pq"]).all() and (p["Pr"] == q["Pr"]).all(), p["pid"]
for t, C in old["corr"].items():
    new["corr"][t] = [C[i] for i in sel]
pickle.dump(new, open(sys.argv[1], "wb"), protocol=4)
print(len(sel), "pairs merged, tags", list(new["corr"]))
PY
  fi
done
CFG="topk=300,nsamp=3000,proj_thresh=1.984,skew_min=0.3 topk=600,nsamp=3000,proj_thresh=1.984,skew_min=0.3 topk=600,nsamp=8000,proj_thresh=1.984,skew_min=0.3"
for tag in sn ot; do
  log "solver 11 seeds: $tag"
  python research/fullrange_sp/solver_sweep.py sweep --cache evaluation/fwd_cache_${tag}_v114.pkl --seeds 11 --procs 12 \
    --configs $CFG --out $E/v114_confirm11_$tag.json || exit 1
done
log "== all done"
