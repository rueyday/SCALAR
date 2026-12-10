#!/usr/bin/env bash
# W&B for the hp_mp3d arms (launched without WANDB=1): one backfill of the finished arms + v144's symlinked twin skipped, then the live
# backfill loop (every 10 min) for each running arm. Run ids = md5 of the name (wandb_backfill.py), so re-runs update the same charts.
cd /home/rueyday/scale-aware-cross-modal-registration; source ~/miniconda3/etc/profile.d/conda.sh; conda activate torch5090
python research/studies/wandb_backfill.py hp_lr1e5 hp_lr3e5
for r in hp_scratch hp_rep_lr3e5; do bash research/studies/wandb_live_backfill.sh $r 600 & done; wait
