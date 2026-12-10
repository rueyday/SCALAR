#!/bin/bash
# v106_od2 from scratch (full v102 recipe): starts as soon as the outdoor pool has >= 500 pairs (Ruey: "just launch"), then ft_chain trains it to
# epoch 200 (resume on crash; MemoryMax 20G) and evaluates v102 / v105best / v106 / v106best.  A side loop keeps
# snapshots every 25 epochs (the cells peak at different epochs -- evaluate snapshots, not only the final one).
R=/home/rueyday/scale-aware-cross-modal-registration; cd $R
RUN=third_party/ScalePluckerNet/output/synthetic_fsp5q8k/v106_od2
while [ $(ls $HOME/datasets/od2_pool_q8k | grep -vc tmp) -lt 500 ]; do sleep 30; done
echo "[$(date '+%F %T')] pool >= 500 -> train (Ruey: launch now); pool writer continues at 10 procs (CPU for the trainer)" >> $R/evaluation/fullrange_sp/v106_od2_chain.log
systemctl --user stop od2-pool.service; sleep 5; rm -f $HOME/datasets/od2_pool_q8k/*.tmp.npz
systemd-run --user --collect --unit=od2-pool -p MemoryMax=10G -p OOMPolicy=stop -p CPUWeight=30 -E FSP_OD=2 -E FSP_QMAX=8000 \
  -E FSP_RMAX=8000 -E OMP_NUM_THREADS=1 -E NUMPY_MADVISE_HUGEPAGE=0 -E PYTHONUNBUFFERED=1 bash -c "source ~/miniconda3/etc/profile.d/conda.sh; \
  conda activate torch5090; python $R/research/fullrange_sp/make_od_pool.py $HOME/datasets/od2_pool_q8k --n 60000 --procs 10 >> $R/evaluation/fullrange_sp/od2_pool.log 2>&1"
( source ~/miniconda3/etc/profile.d/conda.sh; conda activate torch5090
  while true; do
    sleep 300
    e=$(python -c "import torch,sys; print(torch.load(sys.argv[1], map_location='cpu', weights_only=False)['epoch'])" $RUN/checkpoint.pth 2>/dev/null || echo -1)
    for s in $(seq 25 25 175); do [ "$e" -eq $s ] && [ ! -f $RUN/checkpoint_ep$s.pth ] && cp $RUN/checkpoint.pth $RUN/checkpoint_ep$s.pth; done
    [ "$e" -ge 200 ] && break
  done ) &
O=third_party/ScalePluckerNet/output/synthetic_fsp5q8k
bash research/fullrange_sp/runs/ft_chain.sh v106_od2 200 \
  v102=$O/v102_fsp5q8k_live/checkpoint.pth v105best=$O/v105_outdoor/best_val_checkpoint.pth \
  v106_od2=$RUN/checkpoint.pth v106best=$RUN/best_val_checkpoint.pth
