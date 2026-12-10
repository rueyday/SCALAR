#!/bin/bash
# v107_wide_mergeframe on a STATIC split (Ruey 2026-10-29: live generation is too much overhead for now).
# 1) generate synthetic_fsp7m (3000 valid + 200k train) on /mnt/crucial/scalar_datasets, linked into dataset/;
# 2) train from scratch on it: the 2026-10-29 model (wide input MLP, plan BCE), train.py defaults (200 epochs x 32k
#    pairs sampled from the split, cosine 5e-4, cap 6000), GPU share 0.82 (the most
#    that leaves Yiyu's ~4.8 GB SAM3 server room on the 32.6 GB card).
# DATA (fsp5 + these knobs): FSP_SPARSE=1 one observation per edge instead of merging (Ruey: conceptually the same;
#   a merge would still remove only 1-4%, and it is ~1.5x faster); FSP_BIG=0.1 larger references;
#   FSP_RMAX=6000 / FSP_QMAX=8000 so neither size grid stops below the 6000 cap (the defaults snap both to <= 4096,
#   which silently cut the FSP_BIG references back).
#   FRAME MISMATCH in the data (Ruey: not in the model): FSP_FRAME=0.7 / FSP_FRAME_R=0.1,0.5 makes 70% of indoor
#   pairs local walks (centre gap 0.43 [0.07, 1.62] query-sigma, log sigma ratio -0.24 RMS 0.39 vs real ScanNet++ 0.45
#   [0.19, 2.16] / -0.22 RMS 0.47); space 50% at 0.5-1.5 (0.41 [0.15, 1.31], RMS 0.22 vs real 0.43-0.64, RMS 0.17-0.29).  Live measured 20 pairs/s at 14 workers = 27 min per 32k epoch.
# Re-running skips a finished split and resumes training.
#   systemd-run --user --unit v107 -p MemoryMax=48G -p OOMPolicy=continue research/fullrange_sp/runs/v107_static.sh
set -eu
R=$(cd "$(dirname "$0")/../../.." && pwd)
SPN=$R/third_party/ScalePluckerNet
DS=synthetic_fsp7m
STORE=/mnt/crucial/scalar_datasets
NAME=v107_wide_mergeframe
LOG=$R/evaluation/fullrange_sp/$NAME.log
PY=~/miniconda3/envs/torch5090/bin/python
GEN_ENV="FSP_SPARSE=1 FSP_BIG=0.1 FSP_RMAX=6000 FSP_QMAX=8000 FSP_FRAME=0.7 FSP_FRAME_R=0.1,0.5 FSP_FRAME_SPACE=0.5 FSP_FRAME_R_SPACE=0.5,1.5"
cd "$SPN"
exec >> "$LOG" 2>&1
if [ ! -f "$STORE/${DS}_train/s_gt.pkl" ]; then
  echo "[$(date +%T)] generating $DS ($GEN_ENV)"
  env $GEN_ENV OMP_NUM_THREADS=1 $PY synthetic_gen.py fsp5 --name $DS --out_dir $STORE --n_train 200000 --n_valid 3000 \
      --workers ${GEN_WORKERS:-22} --chunk_size 250
  for s in train valid; do
    printf '# %s: fsp5 + sparse (no duplicate copies) + big refs, size grids up to the 6000 cap, frame mismatch (v107, 2026-10-29)\n%s\n' \
      "$DS" "$(echo $GEN_ENV | tr ' ' '\n')" > "$STORE/${DS}_$s/GENERATOR.env"
    ln -sfn "$STORE/${DS}_$s" "dataset/${DS}_$s"
  done
fi
CK=output/$DS/$NAME/checkpoint.pth
RESUME=""; [ -f "$CK" ] && RESUME="--resume $CK"
echo "[$(date +%T)] training $NAME on $DS $RESUME"
exec env WANDB=1 WANDB_PROJECT=scalepluckernet PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 \
  OMP_NUM_THREADS=2 NUMPY_MADVISE_HUGEPAGE=0 \
  $PY train.py --dataset $DS --name $NAME $RESUME --gpu_mem_frac ${GPU_FRAC:-0.82}
