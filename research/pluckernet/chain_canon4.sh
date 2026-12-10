#!/bin/bash
# 2026-11-20 autonomous chain: wait for the canonTs/TsR runs, then train two sign-candidate canonical PN arms (jit 30 / 60), 100 epochs.
while systemctl --user is-active -q pn_sem3d_canonTs || systemctl --user is-active -q pn_sem3d_canonTsR; do sleep 30; done
for J in 30 60; do
  systemd-run --user --collect --unit=pn_sem3d_canon4_j$J -p MemoryMax=16G -p OOMPolicy=continue -p WorkingDirectory=/home/rueyday/scale-aware-cross-modal-registration/third_party/PlueckerNet -E NUMPY_MADVISE_HUGEPAGE=0 -E OMP_NUM_THREADS=2 -E PYTHONUNBUFFERED=1 \
    bash -c "cd /home/rueyday/scale-aware-cross-modal-registration/third_party/PlueckerNet && /home/rueyday/miniconda3/envs/torch5090/bin/python /home/rueyday/scale-aware-cross-modal-registration/research/pluckernet/train_pn_canon4.py --name pn_sem3d_canon4_j$J --jit $J --epochs 100 --smin 1 --smax 10 --max_rot_deg 180 --canon 1 --gpu_mem_frac 0.25 >> /home/rueyday/scale-aware-cross-modal-registration/evaluation/pluckernet/pn_sem3d_canon4_j$J.log 2>&1"
done
