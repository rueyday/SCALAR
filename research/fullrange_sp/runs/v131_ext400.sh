#!/usr/bin/env bash
# v131 (2026-11-15, Ruey: "keep training until 400 and save every 50 epoch"): v129 -> v130 (stopped in epoch 231) continued to EPOCH 400 as one
# 400-epoch cosine: stretch_cosine.py on v130's checkpoint.pth (T_0 251 -> 401, base 5e-4; LR rises from ~9.6e-6 to ~1.9e-4 at ep231, -> 1e-6 at 400).
# A watcher copies checkpoint.pth to checkpoint_epN.pth for every N % 50 == 0 (250, 300, 350, 400). v129/v130 files stay untouched.
# Resumes from its own checkpoint.pth if restarted. NEVER edit this file while unit v131 runs it.
#   systemd-run --user --unit v131 -p MemoryMax=24G -p OOMPolicy=continue bash research/fullrange_sp/runs/v131_ext400.sh
main() {
set -uo pipefail
R=/home/rueyday/scale-aware-cross-modal-registration
SPN=$HOME/spn-f8
SRC=$SPN/output/synthetic_fsp11/v130_fsp11_f8_ext250
NAME=v131_fsp11_f8_ext400
DIR=$SPN/output/synthetic_fsp11/$NAME
PY=~/miniconda3/envs/torch5090/bin/python
cd "$SPN"; exec >> "$R/evaluation/fullrange_sp/$NAME.log" 2>&1
CK=$DIR/checkpoint.pth
if [ ! -f "$CK" ]; then
  mkdir -p $DIR
  cp -n $SRC/best_val_checkpoint.pth $DIR/best_val_checkpoint.pth
  $PY $R/research/fullrange_sp/stretch_cosine.py $SRC/checkpoint.pth $DIR/resume_from_v130_T401.pth 400 || exit 1
  CK=$DIR/resume_from_v130_T401.pth
fi
# watcher: snapshot every 50th epoch (checkpoint.pth is rewritten once per epoch)
( last=""; while true; do
    if [ -f $DIR/checkpoint.pth ]; then
      m=$(stat -c %Y $DIR/checkpoint.pth)
      if [ "$m" != "$last" ]; then
        sleep 20; last=$(stat -c %Y $DIR/checkpoint.pth)
        e=$($PY -c "import torch;print(torch.load('$DIR/checkpoint.pth',weights_only=False,map_location='cpu')['epoch'])" 2>/dev/null)
        if [ -n "$e" ] && [ $((e % 50)) -eq 0 ] && [ ! -f $DIR/checkpoint_ep$e.pth ]; then
          cp $DIR/checkpoint.pth $DIR/checkpoint_ep$e.pth && echo "[$(date '+%F %T')] watcher: saved checkpoint_ep$e.pth"
        fi
      fi
    fi
    sleep 60; done ) &
WATCH=$!
echo "[$(date '+%F %T')] training $NAME --resume $CK"
env WANDB=1 WANDB_PROJECT=scalepluckernet PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 \
  OMP_NUM_THREADS=2 NUMPY_MADVISE_HUGEPAGE=0 \
  taskset -c 0-7,16,17 $PY train.py --dataset synthetic_fsp11 --name $NAME --max_lines 4000 --epochs 400 --resume "$CK" --gpu_mem_frac ${GPU_FRAC:-0.45}
rc=$?
sleep 150; kill $WATCH 2>/dev/null
echo "[$(date '+%F %T')] exit $rc"
}
main "$@"; exit
