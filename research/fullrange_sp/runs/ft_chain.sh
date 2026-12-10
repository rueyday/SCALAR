#!/bin/bash
# ft_chain.sh ARM MAXEP CKPT... -- train launch_ARM.sh (resume on crash, up to 30 tries, MB halved after a CUDA OOM)
# until its checkpoint reaches epoch MAXEP, then -- only after training has exited (Ruey: never evaluate while
# training) -- evaluate the given checkpoints (tag=path, relative to the repo) with the cached-matcher solver sweep:
# every cell, merged then capped at 5000 lines; shipped + two tuned solver settings, 11 seeds.  Generalises v104_chain.sh.
set -u
ARM=$1; MAXEP=$2; shift 2; CKPTS=("$@")
R=$(cd "$(dirname "$0")/../../.." && pwd); cd "$R"
source ~/miniconda3/etc/profile.d/conda.sh; conda activate torch5090
log() { echo "[$(date '+%F %T')] $*" | tee -a "$R/evaluation/fullrange_sp/${ARM}_chain.log"; }
RUN=third_party/ScalePluckerNet/output/synthetic_fsp5q8k/$ARM; LOG=evaluation/fullrange_sp/$ARM.log
MB=8400000
ep() { python -c "import torch,sys; print(torch.load(sys.argv[1], map_location='cpu', weights_only=False)['epoch'])" $RUN/checkpoint.pth 2>/dev/null || echo -1; }
train_once() { systemd-run --user --wait --collect --unit=$ARM-train -p MemoryMax=${TRAIN_MEM:-20G} -p OOMPolicy=continue \
    -E MB=$MB -E V105_INIT="${V105_INIT:-}" -E V106_INIT="${V106_INIT:-}" bash -c "bash $R/launch_$ARM.sh >> $R/$LOG 2>&1"; }
log "== train $ARM to epoch $MAXEP"
train_once; rc=$?
for try in $(seq 1 30); do
  e=$(ep); [ "$e" -ge "$MAXEP" ] && break; [ $rc -eq 0 ] && break
  if tail -n 200 $LOG | grep -q "OutOfMemoryError"; then MB=$((MB / 2)); log "   CUDA OOM -> mem_budget $MB"; fi
  log "   $ARM exited rc=$rc at epoch $e -> resume (try $try)"; sleep 60
  train_once; rc=$?
done
log "   $ARM training done: rc=$rc, checkpoint epoch $(ep)"
[ -f $RUN/checkpoint.pth ] || { log "no checkpoint"; exit 1; }
D=evaluation/fullrange_sp/solver_sweep; CFG="topk=300,nsamp=3000,proj_thresh=1.984 topk=600,nsamp=8000,proj_thresh=1.99 topk=1000,nsamp=8000,proj_thresh=1.95"
CK=""; for c in "${CKPTS[@]}"; do CK="$CK --ckpt $c"; done
ev() {  # $1 tag  $2 MERGED_CAP  $3 CELLS ("" = all)
  log "== eval $1 (cap $2, cells ${3:-all})"
  systemd-run --user --wait --collect --unit=$ARM-eval -p MemoryMax=20G -p OOMPolicy=continue -E PATH="$PATH" -E OMP_NUM_THREADS=1 -E NUMPY_MADVISE_HUGEPAGE=0 \
    -E PAIRS_TAG=all -E MERGED_CAP=$2 -E CELLS="$3" bash -c "cd $R && \
    python research/fullrange_sp/solver_sweep.py forward --cache $D/cache_${ARM}_$1.pkl $CK && \
    python research/fullrange_sp/solver_sweep.py sweep --cache $D/cache_${ARM}_$1.pkl --seeds 11 --procs 12 \
      --out $D/${ARM}_$1_s11.json --configs $CFG" >> $R/evaluation/fullrange_sp/${ARM}_eval.log 2>&1
  log "   rc=$?"
}
ev all_cap5000 5000 ""      # Ruey 2026-10-30: merge the raw map, uniform cap 5000 merged lines, all cells
log "== $ARM chain done"
