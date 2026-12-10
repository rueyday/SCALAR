#!/bin/bash
# ft_eval_only.sh ARM CKPT... -- the evaluation half of ft_chain.sh, for a run whose training already finished.
# Default protocol: every cell, the full raw map merged, then capped at 5000 merged lines (STAGES to change).
# NUMPY_MADVISE_HUGEPAGE=0: on a fragmented page cache numpy's huge-page madvise put the line merge into direct
# compaction (2026-10-28: 56% memory stall, 3.4x more kernel than user time, prep >80 min vs ~10).
set -u
ARM=$1; shift; CKPTS=("$@")
R=$(cd "$(dirname "$0")/../../.." && pwd); cd "$R"
source ~/miniconda3/etc/profile.d/conda.sh; conda activate torch5090
log() { echo "[$(date '+%F %T')] $*" | tee -a "$R/evaluation/fullrange_sp/${ARM}_chain.log"; }
D=evaluation/fullrange_sp/solver_sweep; CFG="topk=300,nsamp=3000,proj_thresh=1.984 topk=600,nsamp=8000,proj_thresh=1.99 topk=1000,nsamp=8000,proj_thresh=1.95"
CK=""; for c in "${CKPTS[@]}"; do CK="$CK --ckpt $c"; done
ev() {
  log "== eval $1 (cap $2, cells ${3:-all})"
  systemd-run --user --wait --collect --unit=$ARM-eval -p MemoryMax=20G -p OOMPolicy=continue -E PATH="$PATH" -E OMP_NUM_THREADS=1 \
    -E NUMPY_MADVISE_HUGEPAGE=0 -E PYTHONUNBUFFERED=1 -E PAIRS_TAG=all -E MERGED_CAP=$2 -E CELLS="$3" bash -c "cd $R && { \
    python research/fullrange_sp/solver_sweep.py forward --cache $D/cache_${ARM}_$1.pkl $CK && \
    python research/fullrange_sp/solver_sweep.py sweep --cache $D/cache_${ARM}_$1.pkl --seeds 11 --procs 12 \
      --out $D/${ARM}_$1_s11.json --configs $CFG; } >> $R/evaluation/fullrange_sp/${ARM}_eval.log 2>&1"
  log "   rc=$?"
}
# STAGES: space-separated tag:MERGED_CAP:CELLS (merge the raw map first, then cap the merged lines; Ruey 2026-10-30: 5000)
for st in ${STAGES:-all_cap5000:5000:}; do IFS=: read -r tag cap cells <<< "$st"; ev "$tag" "$cap" "$cells"; done
log "== $ARM chain done"
