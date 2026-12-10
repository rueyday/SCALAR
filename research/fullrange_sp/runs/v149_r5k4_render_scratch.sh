#!/usr/bin/env bash
# v149 (2026-12-04, Ruey: second training in parallel, "same one, but with all the render data we made so far") = v148 (NEW main encoder
# ordinal_r5k4, from scratch, v145 recipe) on synthetic_render_all = HM3D + MP3D (synthetic_hm3d_mp3d, 87163) + UrbanVerse/CraftBench
# outdoor (synthetic_urbanverse, 5632; route-held-out split, evaluation/urbanverse/pack_split_2026-12-04.txt), mixed by mix_splits.py seed 151
# (valid 1192 + 125).  Recipe (train.py
# defaults: cosine 5e-4 -> 1e-6, 200 epochs x 32000 pairs; cap 3200; W&B; P-cores), vs v148 only the data differs.  v145 (ordinal_f8) peaked at
# tune-half strict 85 @ep30 (v124 216) and overfit after (HM3D val peak ~ep7-15).
# Snapshots: every 5 epochs to 50, then every 10 (checkpoint_ep<e>.pth).  Unit v149-eval scores each on the ScanNet++ TUNE half (5 seeds,
# cell presets) vs v124 -> evaluation/v149/summary.txt (loops forever: stop it when done).  Log evaluation/v149/chain.log.
# NEVER edit while unit v149-chain runs.
main() {
set -uo pipefail
R=/home/rueyday/scale-aware-cross-modal-registration; SPN=$R/third_party/ScalePluckerNet; PY=~/miniconda3/envs/torch5090/bin/python
E=$R/evaluation/v149; mkdir -p $E/res; exec >> $E/chain.log 2>&1
NAME=v149_r5k4_render_scratch; DS=synthetic_render_all; DIR=$SPN/output/$DS/$NAME; mkdir -p $DIR
log() { echo "[$(date '+%F %T')] $*"; }
log "encoder: $($PY -c "import sys;sys.path.insert(0,'$SPN');import lib.model as M;print(M.ENCODER, M.conv_in_ordinal.K, M.conv_in_ordinal.NUMS)" 2>/dev/null)"
systemd-run --user --unit v149-eval -q -p MemoryMax=3G --working-directory=$R /usr/bin/bash -c "
  exec >> $E/eval.log 2>&1
  while true; do
    did=0
    for f in \$(ls $DIR/checkpoint_ep*.pth 2>/dev/null | sort -V); do
      t=v149_\$(basename \$f .pth | sed 's/checkpoint_//'); [ -s $E/res/\$t.json ] && continue
      echo \"[\$(date '+%F %T')] eval \$t\"
      CELLS=ScanNet++ SCANNET_PAIRS=evaluation/pairs_gt/scannetpp_crease_q3200_tune GPU_MEM_FRAC=0.12 \
        $PY baselines/eval_matchers_real.py --seeds 5 --out $E/res/\$t.json.tmp --ckpt \$t=\$f > $E/res/\$t.log 2>&1 \
        && mv $E/res/\$t.json.tmp $E/res/\$t.json && $PY $E/row.py \$t >> $E/summary.txt
      did=1; break
    done
    [ \$did = 0 ] && sleep 300
  done"
( last=""; while true; do
    if [ -f $DIR/checkpoint.pth ] && [ "$(stat -c %Y $DIR/checkpoint.pth)" != "$last" ]; then
      sleep 20; last=$(stat -c %Y $DIR/checkpoint.pth)
      e=$($PY -c "import torch;print(torch.load('$DIR/checkpoint.pth',weights_only=False,map_location='cpu')['epoch'])" 2>/dev/null)
      if [ -n "$e" ] && { { [ $e -le 50 ] && [ $((e % 5)) -eq 0 ]; } || [ $((e % 10)) -eq 0 ] || [ $e -eq 199 ]; } && [ ! -f $DIR/checkpoint_ep$e.pth ]; then
        cp $DIR/checkpoint.pth $DIR/checkpoint_ep$e.pth.tmp && mv $DIR/checkpoint_ep$e.pth.tmp $DIR/checkpoint_ep$e.pth
      fi
    fi
    sleep 60; done ) &
log "train $NAME from scratch on $DS (train.py defaults, cap 3200)"
systemd-run --user --unit v149 --wait --collect -q -p MemoryMax=11G -p MemorySwapMax=0 -p StandardOutput=append:$E/v149.log \
  -p StandardError=append:$E/v149.log -E WANDB=1 -E PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -E PYTHONUNBUFFERED=1 \
  -E OMP_NUM_THREADS=2 -E NUMPY_MADVISE_HUGEPAGE=0 --working-directory=$SPN \
  /usr/bin/taskset -c 0-7,16,17 $PY train.py --dataset $DS --name $NAME --max_lines 3200 --gpu_mem_frac 0.4
log "train exit $?"; sleep 120; kill %1 2>/dev/null
}
main "$@"; exit
