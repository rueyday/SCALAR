#!/bin/bash
# 2026-11-20 autonomous chain: after pn_sem3d_kc finishes, train the hybrid encoder in the 4-sign-candidate frame (100 epochs).
sleep 60; while systemctl --user is-active -q pn_sem3d_kc || systemctl --user is-active -q chain-kc; do sleep 30; done
systemd-run --user --collect --unit=pn_sem3d_canon4_hyb -p MemoryMax=16G -p OOMPolicy=continue -p WorkingDirectory=/home/rueyday/scale-aware-cross-modal-registration/third_party/PlueckerNet -E NUMPY_MADVISE_HUGEPAGE=0 -E OMP_NUM_THREADS=2 -E PYTHONUNBUFFERED=1 \
  bash -c "cd /home/rueyday/scale-aware-cross-modal-registration/third_party/PlueckerNet && /home/rueyday/miniconda3/envs/torch5090/bin/python /home/rueyday/scale-aware-cross-modal-registration/research/pluckernet/train_pn_canon4_hyb.py --name pn_sem3d_canon4_hyb --jit 30 --epochs 100 --smin 1 --smax 10 --max_rot_deg 180 --canon 1 --gpu_mem_frac 0.25 >> /home/rueyday/scale-aware-cross-modal-registration/evaluation/pluckernet/pn_sem3d_canon4_hyb.log 2>&1"
