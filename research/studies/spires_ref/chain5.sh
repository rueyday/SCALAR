#!/bin/bash
cd /home/rueyday/scale-aware-cross-modal-registration
while systemctl --user is-active -q spires-var4; do sleep 30; done
for r in 8 10 20 30; do
  SELECT=length CORR_R=$r research/studies/spires_ref/run_variants.sh pr6k32_len_r$r=ref_cells_pr6k32_c15
done
