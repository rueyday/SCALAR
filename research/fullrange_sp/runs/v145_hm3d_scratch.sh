#!/usr/bin/env bash
# v145 = the shipped architecture FROM SCRATCH on HM3D rendered-SLAM pairs ONLY (2026-12-01, Ruey: "When it's done can you prepare the
# failed case then start the training from scratch with only this new dataset").  Unattended chain, each step in its own capped unit:
#   1. wait for unit hm3d-build to end with "build done" in evaluation/hm3d/build.log (stops here otherwise)
#   2. re-run the houses that failed whole with "no free space" (small cluttered apartments: largest walkable patch < 6 m^2 at 0.35 m
#      clearance) with HM3D_MIN_FREE 2.5 m^2 / HM3D_CLEAR 0.25 m; their old funnel rows + done markers are removed first (backup
#      funnel.jsonl.bak_rerun).  Unit hm3d-rerun.  (q28T9C3q2dv's 'failed: argmax' walks are NOT re-run: its crease reference is
#      nearly empty, 5-17 lines, a bad mesh.)
#   3. pack synthetic_hm3d (pack_mp3d.py, 8 variants per pair, valid = the 100 HM3D VAL houses, one variant each).  Unit hm3d-pack.
#   4. train v145: train.py defaults (cosine 5e-4 -> 1e-6, 200 epochs x 32000 pairs), cap 3200, W&B on, P-cores; snapshots every
#      10 epochs (checkpoint_ep<e>.pth).  Unit v145.
#   5. unit v145-eval scores every snapshot on the ScanNet++ TUNE half (5 seeds, cell presets) vs v124 -> evaluation/v145/summary.txt.
# Log: evaluation/v145/chain.log.  NEVER edit while unit v145-chain runs.
main() {
set -uo pipefail
R=/home/rueyday/scale-aware-cross-modal-registration; SPN=$R/third_party/ScalePluckerNet; PY=~/miniconda3/envs/torch5090/bin/python
E=$R/evaluation/v145; mkdir -p $E/res; exec >> $E/chain.log 2>&1
P=$R/evaluation/hm3d/pairs_div; NAME=v145_hm3d_scratch; DS=synthetic_hm3d
log() { echo "[$(date '+%F %T')] $*"; }
run() {   # unit memmax cmd...  (waits; returns the unit's exit status)
  local u=$1 m=$2; shift 2
  systemd-run --user --unit $u --wait --collect -q -p MemoryMax=$m -p MemorySwapMax=0 -p StandardOutput=append:$E/$u.log \
    -p StandardError=append:$E/$u.log "$@"
}

# 1. wait for the build
log "waiting for hm3d-build"
while systemctl --user is-active -q hm3d-build; do sleep 120; done
if ! tail -5 $R/evaluation/hm3d/build.log | grep -q "build done"; then log "hm3d-build did not end with 'build done' -> STOP"; exit 1; fi
log "build done: $(ls $P/done | wc -l) walks, $(ls $P/*.npz | wc -l) pairs"

# 2. re-run the 'no free space' houses
HS=$($PY - <<EOF
import json, os, shutil
P = '$P'; rows = [json.loads(l) for l in open(f'{P}/funnel.jsonl')]
bad = sorted({r['house'] for r in rows if 'no free space' in r['status']})
if bad:
    shutil.copy(f'{P}/funnel.jsonl', f'{P}/funnel.jsonl.bak_rerun')
    keep = [r for r in rows if not (r['house'] in bad and 'no free space' in r['status'])]
    with open(f'{P}/funnel.jsonl.tmp', 'w') as f:
        f.writelines(json.dumps(r) + '\n' for r in keep)
    os.replace(f'{P}/funnel.jsonl.tmp', f'{P}/funnel.jsonl')
    for r in rows:
        if r['house'] in bad and 'no free space' in r['status'] and os.path.exists(f"{P}/done/{r['name']}"):
            os.remove(f"{P}/done/{r['name']}")
print(','.join(bad))
EOF
)
if [ -n "$HS" ]; then
  n=$(echo $HS | tr ',' '\n' | wc -l); pr=$(( n < 15 ? n : 15 ))
  log "re-run $n houses (min free 2.5 m2, clearance 0.25 m, $pr procs): $HS"
  run hm3d-rerun 44G -E HM3D_MIN_FREE=2.5 -E HM3D_CLEAR=0.25 -E MP3D_CPUS=0-23 --nice 10 --working-directory=$R/data_prep/hm3d \
    /usr/bin/timeout 4h $PY -u $R/data_prep/hm3d/build_hm3d.py walks --houses $HS --walks 12 --procs $pr
  log "re-run exit $?: $(grep -c . $P/funnel.jsonl) funnel rows, $(ls $P/*.npz | wc -l) pairs"
fi

# 3. pack
VAL=$(ls /mnt/crucial/hm3d/val | sed 's/^[0-9]*-//' | paste -sd,)
log "pack $DS (valid = $(echo $VAL | tr ',' '\n' | wc -l) HM3D val houses)"
run hm3d-pack 24G --nice 5 --working-directory=$R $PY -u $R/data_prep/mp3d/pack_mp3d.py --name $DS --k 8 --pairs hm3d/pairs_div --valid $VAL
rc=$?; log "pack exit $rc"; [ $rc = 0 ] || { log "pack FAILED -> STOP"; exit 1; }
du -sh ~/scalar_datasets_local/${DS}_* | sed 's/^/    /'

# 5. evaluator (scores snapshots as they appear)
cp $R/evaluation/hp_mp3d/row.py $E/row.py; cp $R/evaluation/hp_mp3d/res/v124.json $E/res/v124.json
systemd-run --user --unit v145-eval -q -p MemoryMax=12G --working-directory=$R /usr/bin/bash -c "
  exec >> $E/eval.log 2>&1
  while true; do
    did=0
    for f in \$(ls $SPN/output/$DS/$NAME/checkpoint_ep*.pth 2>/dev/null | sort -V); do
      t=v145_\$(basename \$f .pth | sed 's/checkpoint_//'); [ -s $E/res/\$t.json ] && continue
      echo \"[\$(date '+%F %T')] eval \$t\"
      CELLS=ScanNet++ SCANNET_PAIRS=evaluation/pairs_gt/scannetpp_crease_q3200_tune GPU_MEM_FRAC=0.12 \
        $PY baselines/eval_matchers_real.py --seeds 5 --out $E/res/\$t.json.tmp --ckpt \$t=\$f > $E/res/\$t.log 2>&1 \
        && mv $E/res/\$t.json.tmp $E/res/\$t.json && $PY $E/row.py \$t >> $E/summary.txt
      did=1; break
    done
    [ \$did = 0 ] && sleep 300
  done"

# 4. train
DIR=$SPN/output/$DS/$NAME; mkdir -p $DIR
( last=""; while true; do
    if [ -f $DIR/checkpoint.pth ] && [ "$(stat -c %Y $DIR/checkpoint.pth)" != "$last" ]; then
      sleep 20; last=$(stat -c %Y $DIR/checkpoint.pth)
      e=$($PY -c "import torch;print(torch.load('$DIR/checkpoint.pth',weights_only=False,map_location='cpu')['epoch'])" 2>/dev/null)
      if [ -n "$e" ] && { [ $((e % 10)) -eq 0 ] || [ $e -eq 199 ]; } && [ ! -f $DIR/checkpoint_ep$e.pth ]; then
        cp $DIR/checkpoint.pth $DIR/checkpoint_ep$e.pth.tmp && mv $DIR/checkpoint_ep$e.pth.tmp $DIR/checkpoint_ep$e.pth
      fi
    fi
    sleep 60; done ) &
log "train $NAME from scratch on $DS (train.py defaults, cap 3200)"
run v145 24G -E WANDB=1 -E PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -E PYTHONUNBUFFERED=1 -E OMP_NUM_THREADS=2 \
  -E NUMPY_MADVISE_HUGEPAGE=0 --working-directory=$SPN \
  /usr/bin/taskset -c 0-7,16,17 $PY train.py --dataset $DS --name $NAME --max_lines 3200 --gpu_mem_frac 0.4
log "train exit $?"; sleep 120; kill %1 2>/dev/null
}
main "$@"; exit
