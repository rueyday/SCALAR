#!/usr/bin/env bash
# v137 (2026-11-21, Ruey: "Sounds good do it" after v136 -- frame-free edges ALONE -- trailed v133 at ep20, mix val 17.5 vs 28.3, and was stopped):
# ~/spn-hyb = HYBRID encoder conv_in_hybrid (tag ordinal_f8_edge): shipped lean shells (192, global) + the v136 edge branch (256, local)
# -> MLP 448-256-256-128; 2.47M params; invariance max|dP| 6e-6.  v136 description follows: ~/spn-edgeff = the main submodule with the
# encoder replaced by conv_in_edge (tag 'edge_ff': two learned edge layers over each line's 20 nearest lines by foot distance +
# direction, max-pooled, frame-free Sim(3)- and sign-invariant edge inputs; no ordinal shells).  Attention / Sinkhorn / loss / recipe
# unchanged.  FROM SCRATCH on synthetic_mix8_11_13 with train.py defaults (cosine 5e-4 -> 1e-6, 200 epochs, cap 4000) = v133's setup,
# so only the encoder differs (v133 stopped at ep138, best mix val 41.07 @ep137).  Origin: Semantic3D edge-only encoder 41.3 / 41.8
# vs PN 41.0 (memory project_invariant_frame_sem3d).  Resumes from its own checkpoint.pth.  NEVER edit this file while unit v137 runs it.
#   systemd-run --user --unit v137 -p MemoryMax=24G -p OOMPolicy=continue bash research/fullrange_sp/runs/v137_mix_hyb.sh
main() {
set -uo pipefail
R=/home/rueyday/scale-aware-cross-modal-registration
SPN=/home/rueyday/spn-hyb
NAME=v137_mix_hyb
PY=/home/rueyday/miniconda3/envs/torch5090/bin/python
cd "$SPN"; exec >> "$R/evaluation/fullrange_sp/$NAME.log" 2>&1
CK=$SPN/output/synthetic_mix8_11_13/$NAME/checkpoint.pth
# RETRY (2026-11-21): the first launch died at epoch 0 step 700 with "CUDA error: the launch timed out" (display watchdog on this
# shared GPU; v136 ran 21 epochs of the same edge code without it) -> restart up to 5 times, resuming from checkpoint.pth when present.
for try in 0 1 2 3 4 5; do
  RESUME=""; [ -f "$CK" ] && RESUME="--resume $CK"
  echo "[$(date '+%F %T')] training $NAME on synthetic_mix8_11_13 $RESUME (attempt $try)"
  env WANDB=1 WANDB_PROJECT=scalepluckernet PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=2 NUMPY_MADVISE_HUGEPAGE=0 \
    taskset -c 0-7,16,17 $PY train.py --dataset synthetic_mix8_11_13 --name $NAME --max_lines 4000 $RESUME --gpu_mem_frac ${GPU_FRAC:-0.4}
  rc=$?; echo "[$(date '+%F %T')] exit $rc"
  [ $rc -eq 0 ] && break
  sleep 120
done
}
main "$@"; exit
