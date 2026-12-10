#!/usr/bin/env bash
# fsp13 (2026-11-09; Ruey: "so the flip is the major problem and let's tackle that in our next dataset", "generate it (take your
# time, don't affect the training)", "don't rely on calibrating against the dataset, use full range").  synthetic_gen.py fsp13 =
# fsp11 + near-twin scenes (180-deg twins with cues, full-range factors; see the fsp13 section of synthetic_gen.py).
# 300k train + 3k valid, seed 81, to /mnt/crucial/scalar_datasets with symlinks in dataset/.  Low priority next to the trainings:
#   systemd-run --user --unit gen-fsp13 -p MemoryMax=12G -p CPUWeight=20 -p OOMPolicy=continue -p WorkingDirectory=$PWD \
#       bash $PWD/research/fullrange_sp/runs/gen_fsp13.sh
set -uo pipefail
R=$(cd "$(dirname "$0")/../../.." && pwd)
SPN=$R/third_party/ScalePluckerNet
OUT=/mnt/crucial/scalar_datasets
LOG=$R/evaluation/gen_fsp13.log
cd "$SPN"; exec >> "$LOG" 2>&1
echo "[$(date '+%F %T')] generating synthetic_fsp13 -> $OUT"
nice -n 19 ionice -c3 env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  ~/miniconda3/envs/torch5090/bin/python synthetic_gen.py fsp13 --name synthetic_fsp13 --out_dir $OUT --workers ${WORKERS:-12}
rc=$?
for s in train valid; do [ -d $OUT/synthetic_fsp13_$s/packed_v1 ] && ln -sfn $OUT/synthetic_fsp13_$s dataset/synthetic_fsp13_$s; done
echo "[$(date '+%F %T')] exit $rc"; ls -la dataset/ | grep fsp13
