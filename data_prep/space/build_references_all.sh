#!/bin/bash
# All space references for the realistic render set: CAD per model, flash per pass (all 220 incl. dark passes:
# the flash LiDAR is an active sensor). Uses only the meshes + test_data/space/seq/<seq>/gt_tum.txt.
#   systemd-run --user --unit space-ref -p MemoryMax=12G -p OOMPolicy=continue -p WorkingDirectory=<repo> bash data_prep/space/build_references_all.sh
# NEVER edit this file while unit space-ref runs it.
main() {
cd /home/rueyday/scale-aware-cross-modal-registration
source ~/miniconda3/etc/profile.d/conda.sh; conda activate torch5090
python data_prep/space/build_references.py cad >> evaluation/space_refs.log 2>&1
ls -d test_data/space/seq/*__[A-D] | xargs -P 3 -I{} nice -n 10 python data_prep/space/build_references.py flash --seq {} >> evaluation/space_refs.log 2>&1
echo "== refs done $(ls test_data/space/ref/*__cad.npz | wc -l) cad, $(ls test_data/space/ref/*__flash.npz | wc -l) flash" >> evaluation/space_refs.log
}
main "$@"; exit
