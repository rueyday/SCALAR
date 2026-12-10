#!/usr/bin/env bash
# v136 (2026-11-21, Ruey: "Run a long synthetic training" -> "Frame-free edge encoder"): ~/spn-edgeff = the main submodule with the
# encoder replaced by conv_in_edge (tag 'edge_ff': two learned edge layers over each line's 20 nearest lines by foot distance +
# direction, max-pooled, frame-free Sim(3)- and sign-invariant edge inputs; no ordinal shells).  Attention / Sinkhorn / loss / recipe
# unchanged.  FROM SCRATCH on synthetic_mix8_11_13 with train.py defaults (cosine 5e-4 -> 1e-6, 200 epochs, cap 4000) = v133's setup,
# so only the encoder differs (v133 stopped at ep138, best mix val 41.07 @ep137).  Origin: Semantic3D edge-only encoder 41.3 / 41.8
# vs PN 41.0 (memory project_invariant_frame_sem3d).  Resumes from its own checkpoint.pth.  NEVER edit this file while unit v136 runs it.
#   systemd-run --user --unit v136 -p MemoryMax=24G -p OOMPolicy=continue bash research/fullrange_sp/runs/v136_mix_edgeff.sh
main() {
set -uo pipefail
R=/home/rueyday/scale-aware-cross-modal-registration
SPN=/home/rueyday/spn-edgeff
NAME=v136_mix_edgeff
PY=/home/rueyday/miniconda3/envs/torch5090/bin/python
cd "$SPN"; exec >> "$R/evaluation/fullrange_sp/$NAME.log" 2>&1
CK=$SPN/output/synthetic_mix8_11_13/$NAME/checkpoint.pth
RESUME=""; [ -f "$CK" ] && RESUME="--resume $CK"
echo "[$(date '+%F %T')] training $NAME on synthetic_mix8_11_13 $RESUME"
env WANDB=1 WANDB_PROJECT=scalepluckernet PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 \
  OMP_NUM_THREADS=2 NUMPY_MADVISE_HUGEPAGE=0 \
  taskset -c 0-7,16,17 $PY train.py --dataset synthetic_mix8_11_13 --name $NAME --max_lines 4000 $RESUME --gpu_mem_frac ${GPU_FRAC:-0.4}
echo "[$(date '+%F %T')] exit $?"
}
main "$@"; exit
