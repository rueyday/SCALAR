#!/bin/bash
cd /home/rueyday/scale-aware-cross-modal-registration
source ~/miniconda3/etc/profile.d/conda.sh; conda activate torch5090
CK=v124=third_party/ScalePluckerNet/output/synthetic_fsp11/v124_fsp11_ft_f8/best_val_checkpoint.pth
for v in shipped pr6k32_len pr6k32m_len pr6k32c20_len; do
  d=test_data/spires/variants/$v; [ "$v" = shipped ] && d=test_data/spires/pairs_q3200
  [ -s research/studies/spires_ref/fwd_$v.pkl ] && continue
  CELLS=spires SPIRES_PAIRS=$d GPU_MEM_FRAC=0.15 python research/fullrange_sp/solver_sweep.py forward --ckpt $CK --cache research/studies/spires_ref/fwd_$v.pkl
done
echo done
