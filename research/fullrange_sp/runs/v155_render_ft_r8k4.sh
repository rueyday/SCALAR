#!/usr/bin/env bash
# v155 (2026-12-09; Ruey: "when it's done evaluate on the three real cells, and launch a finetuning of the current training model on the render maps")
#   1. waits for v153 (8 shells ordinal_r8k4, 12 layers, ~/spn-r8k4) to finish: "train v153_fsp13_r8k4 exit 0" in evaluation/v153/chain.log
#   2. unit eval-v153: evaluation/eval_v153.sh (settled cells, 11 seeds: v153 best + ep200, v150 ep200, v124)
#   3. v155_render_ft_r8k4 = v153 best_val fine-tuned on synthetic_render_all (HM3D + MP3D + UrbanVerse/CraftBench rendered-SLAM maps)
#      with v146's recipe: cosine 3e-5 -> 1e-6, 20 epochs, cap 3200, every epoch kept; code ~/spn-r8k4, unit v155 (20G)
#   4. unit v155-eval (after eval-v153 is done): init + every epoch on ScanNet++ TUNE half + Spires + space, 5 seeds, vs v124 and vs the
#      init -> evaluation/v155/summary.txt (loops: stop it when done).  v153-eval is stopped once its ep200 row exists.
# Log evaluation/v155/chain.log.  NEVER edit this file while unit v155-chain runs it.
main() {
set -uo pipefail
R=/home/rueyday/scale-aware-cross-modal-registration; SPN=$HOME/spn-r8k4; PY=~/miniconda3/envs/torch5090/bin/python
E=$R/evaluation/v155; mkdir -p $E/res; exec >> $E/chain.log 2>&1
log() { echo "[$(date '+%F %T')] $*"; }
NAME=v155_render_ft_r8k4; DS=synthetic_render_all; DIR=$SPN/output/$DS/$NAME; M=$SPN/lib/model.py
INIT=$SPN/output/synthetic_fsp13/v153_fsp13_r8k4/best_val_checkpoint.pth
log "waiting for v153"
until grep -q "train v153_fsp13_r8k4 exit" $R/evaluation/v153/chain.log; do sleep 120; done
grep -q "train v153_fsp13_r8k4 exit 0" $R/evaluation/v153/chain.log || { log "v153 did not exit 0 -- stopping here"; exit 1; }
log "v153 done (init epoch $($PY -c "import torch;print(torch.load('$INIT',weights_only=False,map_location='cpu')['epoch'])"))"
systemd-run --user --collect --unit eval-v153 -q -p MemoryMax=16G /usr/bin/bash $R/evaluation/eval_v153.sh
mkdir -p $DIR
( last=""; while true; do
    if [ -f $DIR/checkpoint.pth ] && [ "$(stat -c %Y $DIR/checkpoint.pth)" != "$last" ]; then
      sleep 20; last=$(stat -c %Y $DIR/checkpoint.pth)
      e=$($PY -c "import torch;print(torch.load('$DIR/checkpoint.pth',weights_only=False,map_location='cpu')['epoch'])" 2>/dev/null)
      [ -n "$e" ] && [ ! -f $DIR/checkpoint_ep$e.pth ] && cp $DIR/checkpoint.pth $DIR/checkpoint_ep$e.pth.tmp && mv $DIR/checkpoint_ep$e.pth.tmp $DIR/checkpoint_ep$e.pth
    fi
    sleep 30; done ) & SP=$!
systemd-run --user --collect --unit v155-eval -q -p MemoryMax=3G --working-directory=$R /usr/bin/bash -c "
  exec >> $E/eval.log 2>&1
  until grep -q 'eval v153 vs v150 done' $R/evaluation/eval_v153.log 2>/dev/null; do sleep 120; done
  run() { CELLS=ScanNet++,spires,space SCANNET_PAIRS=evaluation/pairs_gt/scannetpp_crease_q3200_tune GPU_MEM_FRAC=0.12 \
    $PY baselines/eval_matchers_real.py --seeds 5 --out $E/res/\$1.json.tmp --ckpt \$1=\$2 > $E/res/\$1.log 2>&1 && mv $E/res/\$1.json.tmp $E/res/\$1.json; }
  [ -s $E/res/v124.json ] || run v124 $R/third_party/ScalePluckerNet/output/synthetic_fsp11/v124_fsp11_ft_f8/best_val_checkpoint.pth@$HOME/spn-f8/lib/model.py
  [ -s $E/res/v155_init.json ] || { run v155_init $INIT@$M && $PY $E/row.py v155_init v124 >> $E/summary.txt; }
  while true; do
    did=0
    for f in \$(ls $DIR/checkpoint_ep*.pth 2>/dev/null | sort -V); do
      t=v155_\$(basename \$f .pth | sed 's/checkpoint_//'); [ -s $E/res/\$t.json ] && continue
      echo \"[\$(date '+%F %T')] eval \$t\"
      run \$t \$f@$M && $PY $E/row.py \$t v124 >> $E/summary.txt && $PY $E/row.py \$t v155_init >> $E/summary.txt
      did=1; break
    done
    [ \$did = 0 ] && sleep 300
  done"
( until [ -s $R/evaluation/v153/res/v153_ep200.json ]; do sleep 120; done; systemctl --user stop v153-eval; log "v153-eval stopped (ep200 scored)" ) &
log "train $NAME from $INIT"
systemd-run --user --wait --collect --unit $NAME -p MemoryMax=20G -p WorkingDirectory=$SPN \
  bash -c "env WANDB=1 WANDB_PROJECT=scalepluckernet PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 \
  OMP_NUM_THREADS=2 NUMPY_MADVISE_HUGEPAGE=0 taskset -c 0-7,16,17 \
  $PY train.py --dataset $DS --name $NAME --epochs 20 --lr 3e-5 --max_lines 3200 --init_from $INIT --gpu_mem_frac 0.4 >> $E/$NAME.log 2>&1"
rc=$?; sleep 90; kill $SP 2>/dev/null; log "train $NAME exit $rc"
wait
}
main "$@"; exit
