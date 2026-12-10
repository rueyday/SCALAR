#!/bin/bash
# 2026-11-20 autonomous chain: canon4_j30 ends (ep100) -> our ORDINAL encoder in the same invariant frame (100 ep) -> resume canon4_j30 to 250.
run() { systemd-run --user --collect --unit=$1 -p MemoryMax=16G -p OOMPolicy=continue -p WorkingDirectory=/home/rueyday/scale-aware-cross-modal-registration/third_party/PlueckerNet -E NUMPY_MADVISE_HUGEPAGE=0 -E OMP_NUM_THREADS=2 -E PYTHONUNBUFFERED=1 bash -c "cd /home/rueyday/scale-aware-cross-modal-registration/third_party/PlueckerNet && /home/rueyday/miniconda3/envs/torch5090/bin/python $2 >> /home/rueyday/scale-aware-cross-modal-registration/evaluation/pluckernet/$3.log 2>&1"; }
while systemctl --user is-active -q pn_sem3d_canon4_j30; do sleep 30; done
run pn_sem3d_canon4_ord "/home/rueyday/scale-aware-cross-modal-registration/research/pluckernet/train_pn_canon4_ord.py --name pn_sem3d_canon4_ord --jit 30 --epochs 100 --smin 1 --smax 10 --max_rot_deg 180 --canon 1 --gpu_mem_frac 0.25" pn_sem3d_canon4_ord
sleep 60; while systemctl --user is-active -q pn_sem3d_canon4_ord; do sleep 30; done
run pn_sem3d_canon4_j30_ext "/home/rueyday/scale-aware-cross-modal-registration/research/pluckernet/train_pn_canon4.py --name pn_sem3d_canon4_j30 --jit 30 --resume --epochs 250 --smin 1 --smax 10 --max_rot_deg 180 --canon 1 --gpu_mem_frac 0.25" pn_sem3d_canon4_j30
