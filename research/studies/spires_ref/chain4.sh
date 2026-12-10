#!/bin/bash
cd /home/rueyday/scale-aware-cross-modal-registration
while systemctl --user is-active -q spires-var3; do sleep 30; done
source ~/miniconda3/etc/profile.d/conda.sh; conda activate torch5090
echo "[$(date '+%F %T')] extract c20"
python research/studies/spires_ref/extract_cells.py pr6k32c20 --planar_r 0.06 --k 32 --crease_deg 20 --procs 3
research/studies/spires_ref/run_variants.sh pr6k32c20=variants_src/pr6k32c20
SELECT=length research/studies/spires_ref/run_variants.sh pr6k32c20_len=variants_src/pr6k32c20
