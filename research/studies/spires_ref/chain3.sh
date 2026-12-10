#!/bin/bash
cd /home/rueyday/scale-aware-cross-modal-registration
while systemctl --user is-active -q spires-var2; do sleep 30; done
SELECT=length research/studies/spires_ref/run_variants.sh pr6k32_len=ref_cells_pr6k32_c15 raw_len=ref pr6k32m_len=variants_src/pr6k32m v1m_len=ref_v1m
