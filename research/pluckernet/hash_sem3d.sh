#!/bin/bash
# HASH-GRID STUDY on Semantic3D (2026-11-22, Ruey: "hashing like instant-ngp ... a sim3 way to hash the cloud", "run some test on
# Semantic3D if it won't interfere with the training").  Frame-free, train.py defaults (400-epoch cosine, full epochs), as
# graff_sem3d.sh, stopped at epoch STOP (all frame-free arms peak by ep5-14).  Arms (~/spn-hash, env SPN_HASH; see its model.py):
#   f8 (shipped, bit-identical to main), lin (Fourier + multi-res soft histograms = averaged learned-table lookup), only
#   (histograms alone), ngp (per-pair learned dense tables res 1-16 + per-pair MLP, mean+max per shell), ngpf (ngp + Fourier),
#   hyb (~/spn-hyb = v137's encoder: lean shells + edge branch).  Seeds 0 and 1.
# Runs on the E-cores at nice 10 so the v137 training (P-cores) keeps its CPU; ~3 GB GPU each, one at a time.
main() {
set -uo pipefail
R=/home/rueyday/scale-aware-cross-modal-registration
STOP=${STOP:-40}
for SEED in 0 1; do
for ARM in ${ARMS:-f8 lin only ngp ngpf hyb}; do
  NAME=spn_sem3d_hash_${ARM}_s$SEED; CODE=$HOME/spn-hash; [ $ARM = hyb ] && CODE=$HOME/spn-hyb
  LOG=$R/evaluation/pluckernet/$NAME.log
  grep -q "stopped at epoch" "$LOG" 2>/dev/null && continue          # done (lets the chain be restarted)
  rm -rf "$CODE/output/semantic3D/$NAME"; : > "$LOG"
  cd "$CODE"; echo "[$(date +%T)] $NAME code $CODE SPN_HASH=$ARM" >> "$LOG"
  env SPN_HASH=$ARM NUMPY_MADVISE_HUGEPAGE=0 OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True nice -n 10 taskset -c 8-15,18-23 \
    ~/miniconda3/envs/torch5090/bin/python train.py --dataset semantic3D --data_dir /mnt/crucial/datasets/pluckernet/spn \
    --name $NAME --epochs 400 --train_epoch_size 0 --seed $SEED --gpu_mem_frac 0.2 >> "$LOG" 2>&1 &
  pid=$!
  until grep -qE "Epoch ${STOP}, LR" "$LOG" || ! kill -0 $pid 2>/dev/null; do sleep 10; done
  kill $pid 2>/dev/null; wait $pid 2>/dev/null
  echo "[$(date +%T)] $NAME stopped at epoch $STOP: $(grep 'best avg_inlier' "$LOG" | tail -1)" >> "$LOG"
done
done
echo DONE >> $R/evaluation/pluckernet/hash_sem3d.done
}
main "$@"
