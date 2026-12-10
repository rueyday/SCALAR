#!/usr/bin/env bash
# v150 -> v151 -> v152 (2026-12-04; Ruey: "train the new encoder on new dataset", option "v124 chain"): the NEW encoder
# (main lib/model.py, ordinal_r5k4) through v124's full recipe, then v146's HM3D fine-tune.  From scratch on rendered data
# (v148 HM3D, v149 all rendered) tied the old encoder (v145), so the encoder has to be tested the way v124 was made.
#   CHAIN2 (2026-12-05, Ruey: "you can start the training after fsp13 is done"): replaces v150_r5k4_chain.sh (stopped while gen-fsp13 ran;
#   that unit kept running and is waited for here).  Order: fsp13 -> v150 -> fsp11 (generated AFTER v150, so no generation during
#   training) -> v151 -> v152.
#   1. regenerate synthetic_fsp13 (seed 81) and synthetic_fsp11 (seed 61) -- deleted 2026-11-29, synthetic_gen.py is unchanged
#      for them (smoke-tested 2026-12-04), units gen-fsp13 / gen-fsp11
#   2. v150_fsp13_r5k4 = v123's recipe: from scratch on fsp13, train.py defaults (cosine 5e-4 -> 1e-6, 200 epochs), cap 4000
#   3. v151_fsp11_ft_r5k4 = v124's recipe: v150 best_val fine-tuned on fsp11, cosine 1e-4 -> 1e-6, 60 epochs, cap 4000
#   4. v152_hm3d_ft_r5k4 = v146's recipe: v151 best_val fine-tuned on synthetic_hm3d, lr 3e-5, 20 epochs, cap 3200, every epoch kept
# Each stage is its own systemd unit (own MemoryMax), skipped when its output exists, so a restart resumes.  Snapshots:
# v150 every 10 epochs, v151 every 5, v152 every epoch.  Scoring: unit v150-eval (tune half, research/fullrange_sp/runs/v150_eval.sh).
# NEVER edit this file while unit v150-chain2 runs it.
main() {
set -uo pipefail
R=/home/rueyday/scale-aware-cross-modal-registration; SPN=$R/third_party/ScalePluckerNet; PY=~/miniconda3/envs/torch5090/bin/python
OUT=/mnt/crucial/scalar_datasets; L=$R/evaluation/v150; mkdir -p $L
exec >> $L/chain.log 2>&1
log() { echo "[$(date '+%F %T')] $*"; }
cd $SPN
gen() {  # gen NAME SEED
  local G=$1
  if systemctl --user is-active -q gen-$G; then log "waiting for the running gen-$G unit"; while systemctl --user is-active -q gen-$G; do sleep 60; done
    if [ -d $OUT/synthetic_${G}_train/packed_v1 ] && [ ! -d $OUT/synthetic_${G}_train.shards ]; then log "gen $G exit 0 (unit finished)"
      for s in train valid; do ln -sfn $OUT/synthetic_${G}_$s dataset/synthetic_${G}_$s; done; return 0; fi
    log "gen-$G ended without a complete train split; regenerating (resumes from shards)"
  fi
  if [ -d $OUT/synthetic_${G}_train/packed_v1 ] && [ -d $OUT/synthetic_${G}_valid/packed_v1 ] && grep -q "gen $G exit 0" $L/chain.log; then log "synthetic_$G exists"; return 0; fi
  log "generating synthetic_$G"
  systemd-run --user --wait --collect --unit gen-$G -p MemoryMax=${GEN_MEM:-18G} -p CPUWeight=20 -p WorkingDirectory=$SPN \
    nice -n 19 ionice -c3 env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    $PY synthetic_gen.py $G --name synthetic_$G --out_dir $OUT --workers ${WORKERS:-18} >> $L/gen_$G.log 2>&1
  local rc=$?
  log "gen $G exit $rc"; [ $rc = 0 ] || return 1
  for s in train valid; do ln -sfn $OUT/synthetic_${G}_$s dataset/synthetic_${G}_$s; done
}
snap() {  # snap DIR EVERY : copy checkpoint.pth to checkpoint_ep<e>.pth when e % EVERY == 0 (background)
  local DIR=$1 EV=$2 last=""
  while true; do
    if [ -f $DIR/checkpoint.pth ]; then
      m=$(stat -c %Y $DIR/checkpoint.pth)
      if [ "$m" != "$last" ]; then
        sleep 20; last=$(stat -c %Y $DIR/checkpoint.pth)
        e=$($PY -c "import torch;print(torch.load('$DIR/checkpoint.pth',weights_only=False,map_location='cpu')['epoch'])" 2>/dev/null)
        [ -n "$e" ] && [ $((e % EV)) = 0 ] && [ ! -f $DIR/checkpoint_ep$e.pth ] && cp $DIR/checkpoint.pth $DIR/checkpoint_ep$e.pth.tmp && mv $DIR/checkpoint_ep$e.pth.tmp $DIR/checkpoint_ep$e.pth
      fi
    fi
    sleep 30
  done
}
train() {  # train NAME DS EPOCHS EVERY MEM -- train.py flags (init given as --init_from; replaced by --resume when restarting)
  local NAME=$1 DS=$2 EP=$3 EV=$4 MEM=$5; shift 6
  local DIR=$SPN/output/$DS/$NAME
  if grep -q "train $NAME exit 0" $L/chain.log; then log "$NAME already trained"; return 0; fi
  mkdir -p $DIR; snap $DIR $EV & local SP=$!
  local START="$*"; [ -f $DIR/checkpoint.pth ] && START="--resume $DIR/checkpoint.pth $(echo "$*" | sed 's/--init_from [^ ]*//')"
  log "train $NAME on $DS, $EP epochs: $START"
  systemd-run --user --wait --collect --unit $NAME -p MemoryMax=$MEM -p WorkingDirectory=$SPN \
    env WANDB=1 WANDB_PROJECT=scalepluckernet PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=2 NUMPY_MADVISE_HUGEPAGE=0 taskset -c 0-7,16,17 \
    $PY train.py --dataset $DS --name $NAME --epochs $EP $START --gpu_mem_frac ${GPU_FRAC:-0.45} >> $L/$NAME.log 2>&1
  local rc=$?; sleep 60; kill $SP 2>/dev/null
  log "train $NAME exit $rc"; return $rc
}
log "chain start (encoder $($PY -c 'import sys;sys.path.insert(0,".");import lib.model as m;print(m.ENCODER)'))"
gen fsp13 || exit 1
O=$SPN/output
train v150_fsp13_r5k4 synthetic_fsp13 200 10 18G -- --max_lines 4000 || exit 1
gen fsp11 || exit 1
train v151_fsp11_ft_r5k4 synthetic_fsp11 60 5 18G -- --lr 1e-4 --max_lines 4000 \
  --init_from $O/synthetic_fsp13/v150_fsp13_r5k4/best_val_checkpoint.pth || exit 1
train v152_hm3d_ft_r5k4 synthetic_hm3d 20 1 14G -- --lr 3e-5 --max_lines 3200 \
  --init_from $O/synthetic_fsp11/v151_fsp11_ft_r5k4/best_val_checkpoint.pth || exit 1
log "chain done"
}
main "$@"; exit
