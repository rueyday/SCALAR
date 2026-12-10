#!/bin/bash
# 2026-11-21 autonomous chain (replaces the hybrid): after pn_sem3d_kc finishes, our ordinal encoder in the KC pair frame (150 ep, as kc).
sleep 30; while systemctl --user is-active -q pn_sem3d_kc; do sleep 30; done
systemd-run --user --collect --unit=pn_sem3d_kc_ord -p MemoryMax=16G -p OOMPolicy=continue -p WorkingDirectory=/home/rueyday/scale-aware-cross-modal-registration/third_party/PlueckerNet -E NUMPY_MADVISE_HUGEPAGE=0 -E OMP_NUM_THREADS=2 -E PYTHONUNBUFFERED=1 \
  bash -c "cd /home/rueyday/scale-aware-cross-modal-registration/third_party/PlueckerNet && /home/rueyday/miniconda3/envs/torch5090/bin/python /home/rueyday/scale-aware-cross-modal-registration/research/pluckernet/train_pn_kc_ord.py --name pn_sem3d_kc_ord --jit 3 --epochs 150 --smin 1 --smax 1 --max_rot_deg 0 --canon 1 --gpu_mem_frac 0.25 >> /home/rueyday/scale-aware-cross-modal-registration/evaluation/pluckernet/pn_sem3d_kc_ord.log 2>&1"
