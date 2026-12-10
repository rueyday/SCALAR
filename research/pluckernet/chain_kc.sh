#!/bin/bash
# 2026-11-20 autonomous chain: once the kernel-correlation rotations exist, replace the trailing canon4_j60 arm with the KC-frame arm.
until [ -f /home/rueyday/scale-aware-cross-modal-registration/evaluation/frame_study/kc_train.npz ] && [ -f /home/rueyday/scale-aware-cross-modal-registration/evaluation/frame_study/kc_valid.npz ]; do sleep 30; done
systemctl --user stop pn_sem3d_canon4_j60 2>/dev/null; sleep 5
systemd-run --user --collect --unit=pn_sem3d_kc -p MemoryMax=16G -p OOMPolicy=continue -p WorkingDirectory=/home/rueyday/scale-aware-cross-modal-registration/third_party/PlueckerNet -E NUMPY_MADVISE_HUGEPAGE=0 -E OMP_NUM_THREADS=2 -E PYTHONUNBUFFERED=1 \
  bash -c "cd /home/rueyday/scale-aware-cross-modal-registration/third_party/PlueckerNet && /home/rueyday/miniconda3/envs/torch5090/bin/python /home/rueyday/scale-aware-cross-modal-registration/research/pluckernet/train_pn_kc.py --name pn_sem3d_kc --jit 3 --epochs 150 --smin 1 --smax 1 --max_rot_deg 0 --canon 1 --gpu_mem_frac 0.25 >> /home/rueyday/scale-aware-cross-modal-registration/evaluation/pluckernet/pn_sem3d_kc.log 2>&1"
