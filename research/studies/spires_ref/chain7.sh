#!/bin/bash
# Push the Spires 15% oracle (Ruey 2026-11-22 "For outdoor try it, see how good you can make it"). One job at a time, E-cores.
cd /home/rueyday/scale-aware-cross-modal-registration
source ~/miniconda3/etc/profile.d/conda.sh; conda activate torch5090
export OMP_NUM_THREADS=1
D=research/studies/spires_ref
build() { # name src budget corr
  out=test_data/spires/variants/$1; echo "[$(date '+%F %T')] $1 <- $2 budget $3 corr $4"
  [ -s $out/build.json ] || SELECT=length CORR_R=$4 python $D/build_variant.py --source $2 --out $out --budget $3 --procs 4
  [ -s $out/oracle15.json ] || python $D/oracle_variant.py $out 6
  python $D/gated_table.py | grep "^$1 "
}
# A: budget / corridor on the pr6k32 cells
build pr6k32_len_b4000 ref_cells_pr6k32_c15 4000 15
build pr6k32_len_b2400 ref_cells_pr6k32_c15 2400 15
build pr6k32_len_b4000_r20 ref_cells_pr6k32_c15 4000 20
build pr6k32_len_b4000_r10 ref_cells_pr6k32_c15 4000 10
# B: detector settings (~70 min each)
for spec in "pr4k32:--planar_r 0.04 --k 32" "pr8k32:--planar_r 0.08 --k 32" "pr6k16:--planar_r 0.06 --k 16" "pr6k32l25:--planar_r 0.06 --k 32 --min_len 0.25"; do
  tag=${spec%%:*}; args=${spec#*:}
  [ -s test_data/spires/variants_src/$tag/bodleian-library.npz ] || { echo "[$(date '+%F %T')] extract $tag"; python $D/extract_cells.py $tag $args --procs 3; }
  build ${tag}_len variants_src/$tag 3200 15
  build ${tag}_len_b4000 variants_src/$tag 4000 15
done
echo "== chain7 done"; python $D/gated_table.py
