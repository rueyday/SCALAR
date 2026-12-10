#!/usr/bin/env bash
# Hyper-parameter arm on synthetic_mp3d2 (2026-11-30, Ruey: "I don't like how our best is only 1 epoch, I think we need to tune the hyper parameter").
# Fine-tune of v124 on EXACTLY v144's data; only the arm's flags differ.  usage: hp_mp3d_train.sh NAME EPOCHS LR [extra train.py flags]
# Every epoch's checkpoint is kept (checkpoint_ep<e>.pth) for hp_mp3d_eval.sh.  NEVER edit while a unit runs it.
main() {
set -uo pipefail
NAME=$1; EP=$2; LR=$3; shift 3
R=/home/rueyday/scale-aware-cross-modal-registration; SPN=$R/third_party/ScalePluckerNet; PY=~/miniconda3/envs/torch5090/bin/python
INIT=$SPN/output/synthetic_fsp11/v124_fsp11_ft_f8/best_val_checkpoint.pth; DS=${HP_DS:-synthetic_mp3d2}
exec >> "$R/evaluation/hp_mp3d/$NAME.log" 2>&1
cd "$SPN"; DIR=$SPN/output/$DS/$NAME; mkdir -p $DIR
( last=""; while true; do
    if [ -f $DIR/checkpoint.pth ]; then
      m=$(stat -c %Y $DIR/checkpoint.pth)
      if [ "$m" != "$last" ]; then
        sleep 20; last=$(stat -c %Y $DIR/checkpoint.pth)
        e=$($PY -c "import torch;print(torch.load('$DIR/checkpoint.pth',weights_only=False,map_location='cpu')['epoch'])" 2>/dev/null)
        [ -n "$e" ] && [ ! -f $DIR/checkpoint_ep$e.pth ] && cp $DIR/checkpoint.pth $DIR/checkpoint_ep$e.pth.tmp && mv $DIR/checkpoint_ep$e.pth.tmp $DIR/checkpoint_ep$e.pth
      fi
    fi
    sleep 30; done ) &
echo "[$(date '+%F %T')] $NAME: epochs $EP lr $LR $*"
env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 NUMPY_MADVISE_HUGEPAGE=0 \
  taskset -c 0-7,16,17 $PY train.py --dataset $DS --name $NAME --epochs $EP --lr $LR --max_lines 3200 --init_from $INIT --gpu_mem_frac 0.3 "$@"
echo "[$(date '+%F %T')] exit $?"; sleep 90; kill %1 2>/dev/null
}
main "$@"; exit
