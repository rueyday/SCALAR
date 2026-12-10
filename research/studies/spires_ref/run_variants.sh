#!/bin/bash
# Build + score Spires reference variants one at a time (args: name=source ...). E-cores only, low priority.
cd /home/rueyday/scale-aware-cross-modal-registration
source ~/miniconda3/etc/profile.d/conda.sh; conda activate torch5090
export OMP_NUM_THREADS=1
for spec in "$@"; do
  name=${spec%%=*}; src=${spec#*=}; out=test_data/spires/variants/$name
  echo "[$(date '+%F %T')] $name <- $src"
  [ -s $out/build.json ] || python research/studies/spires_ref/build_variant.py --source $src --out $out --procs 4
  [ -s $out/oracle15.json ] || python research/studies/spires_ref/oracle_variant.py $out 6
done
echo "== variants done"
