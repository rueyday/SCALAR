#!/bin/bash
# Sparser references (longest-segment budget) from the merged dense source and from v1m: oracle, top-k precision, real v124.
cd /home/rueyday/scale-aware-cross-modal-registration
source ~/miniconda3/etc/profile.d/conda.sh; conda activate torch5090
export OMP_NUM_THREADS=1
D=research/studies/spires_ref
V=""
for spec in pr6k32m_len_b1200=variants_src/pr6k32m:1200 pr6k32m_len_b2000=variants_src/pr6k32m:2000 v1m_len_b1200=ref_v1m:1200 v1m_len_b2000=ref_v1m:2000; do
  name=${spec%%=*}; rest=${spec#*=}; src=${rest%%:*}; b=${rest##*:}; out=test_data/spires/variants/$name; V="$V $name"
  echo "[$(date '+%F %T')] $name <- $src budget $b"
  [ -s $out/build.json ] || SELECT=length python $D/build_variant.py --source $src --out $out --budget $b --procs 4
  [ -s $out/oracle15.json ] || python $D/oracle_variant.py $out 6
done
CK=v124=third_party/ScalePluckerNet/output/synthetic_fsp11/v124_fsp11_ft_f8/best_val_checkpoint.pth
for v in $V; do
  [ -s $D/fwd_$v.pkl ] || CELLS=spires SPIRES_PAIRS=test_data/spires/variants/$v GPU_MEM_FRAC=0.15 python research/fullrange_sp/solver_sweep.py forward --ckpt $CK --cache $D/fwd_$v.pkl
done
python $D/topk_correct.py shipped pr6k32m_len $V | tee $D/topk_b.txt
bash $D/eval_real.sh shipped $V
echo "== chain6 done"
