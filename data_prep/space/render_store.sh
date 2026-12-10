#!/bin/bash
# Realistic space render set (2026-11-24): 220 sequences (55 models x passes A-D), 10 Hz, stored as one tar each on
# /mnt/crucial/space_real/ (data_prep/space/render_store.py). JOBS render jobs (default 2, ~7.5 GB GPU each; 1 when the GPU is busy).
#   systemd-run --user --unit space-render -p MemoryMax=32G -p OOMPolicy=continue -p WorkingDirectory=<repo> bash data_prep/space/render_store.sh
# NEVER edit this file while unit space-render runs it.
main() {
cd /home/rueyday/scale-aware-cross-modal-registration
source ~/miniconda3/etc/profile.d/conda.sh; conda activate torch5090
python data_prep/space/render_store.py --render_jobs "${JOBS:-2}" >> evaluation/space_render.log 2>&1
}
main "$@"; exit
