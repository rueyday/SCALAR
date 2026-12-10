#!/bin/bash
# Flash references stitched by ICP odometry (2026-11-27). GT-pose-stitched set kept in test_data/space/ref_flash_gtpose_2026-11-27/.
#   systemd-run --user --unit space-flash -p MemoryMax=8G -p CPUQuota=300% -p Nice=15 -p WorkingDirectory=<repo> bash data_prep/space/build_flash_icp.sh
# NEVER edit this file while unit space-flash runs it.
main() {
cd /home/rueyday/scale-aware-cross-modal-registration
source ~/miniconda3/etc/profile.d/conda.sh; conda activate torch5090
export OMP_NUM_THREADS=2
ls -d test_data/space/seq/*__[A-D] | xargs -P 2 -I{} python data_prep/space/build_references.py flash --seq {} >> evaluation/space_flash_icp.log 2>&1
echo "== flash icp done $(ls test_data/space/ref/*__flash.npz | wc -l) flash" >> evaluation/space_flash_icp.log
}
main "$@"; exit
