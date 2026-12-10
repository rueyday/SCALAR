#!/bin/bash
# Query maps for the realistic space render set (data_prep/space/build_query_maps.py). CPU only (Structure-PLP-SLAM).
#   systemd-run --user --unit space-qm -p MemoryMax=16G -p OOMPolicy=continue -p WorkingDirectory=<repo> bash data_prep/space/build_query_maps.sh
# NEVER edit this file while unit space-qm runs it.
main() {
cd /home/rueyday/scale-aware-cross-modal-registration
source ~/miniconda3/etc/profile.d/conda.sh; conda activate torch5090
python data_prep/space/build_query_maps.py --jobs "${JOBS:-3}" --tries 3 >> evaluation/space_query_maps.log 2>&1
}
main "$@"; exit
