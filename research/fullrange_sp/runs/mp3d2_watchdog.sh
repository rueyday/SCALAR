#!/usr/bin/env bash
# Watchdog for the DIVERSE MP3D build -> v144 chain (2026-11-29; same rules as mp3d_watchdog.sh):
#   * mp3d-div-build / v144 restarted ONLY on Result=failed (max 4 each); a stopped unit is left alone.
#   * each v144 snapshot checkpoint_ep{2,4,..}.pth vs v124 on ScanNet++ ONLY (Ruey: "focus on indoor now"; CELLS=ScanNet++, cell preset,
#     11 paired seeds, one session per snapshot), one at a time -> evaluation/eval_v144/<tag>.json, summary.txt.
#   * after training: the snapshot with the most ScanNet++ strict successes vs v124 on ALL cells -> <tag>_all.json.
# NEVER edit this file while unit mp3d2-watchdog runs it.
main() {
set -uo pipefail
R=/home/rueyday/scale-aware-cross-modal-registration; SPN=$R/third_party/ScalePluckerNet; PY=~/miniconda3/envs/torch5090/bin/python
DIR=$SPN/output/synthetic_mp3d2/v144_mp3d2_ft_f8; E=$R/evaluation/eval_v144; mkdir -p $E
REF=$SPN/output/synthetic_fsp11/v124_fsp11_ft_f8/best_val_checkpoint.pth
exec >> $E/watchdog.log 2>&1
declare -A N=([mp3d-div-build]=0 [v144]=0)
log() { echo "[$(date '+%F %T')] $*"; }
failed() {   # systemd reports a crash as exit-code / signal / oom-kill / core-dump, never "failed"
  local r; r=$(systemctl --user show "$1" -p Result --value 2>/dev/null)
  [ -n "$r" ] && [ "$r" != success ] && ! systemctl --user is-active -q "$1"; }
restart() {
  local u=$1 m=$2; shift 2
  [ ${N[$u]} -ge 4 ] && return
  N[$u]=$((N[$u] + 1)); log "restart $u (#${N[$u]})"
  systemctl --user reset-failed $u
  systemd-run --user --unit $u -p MemoryMax=$m -p MemorySwapMax=0 "$@"
}
evalrun() {   # tag ckpt cells
  local t=$1 f=$2 c=$3
  echo $(( $(cat $E/$t.tries 2>/dev/null || echo 0) + 1 )) > $E/$t.tries
  log "evaluating $t on ${c:-all cells} (try $(cat $E/$t.tries))"
  systemctl --user reset-failed eval-v144 2>/dev/null
  systemd-run --user --unit eval-v144 -p MemoryMax=14G -p MemorySwapMax=0 --working-directory=$R -E CELLS=$c bash -c "
    source ~/miniconda3/etc/profile.d/conda.sh; conda activate torch5090
    [ -z \"\$CELLS\" ] && unset CELLS
    GPU_MEM_FRAC=0.15 python baselines/eval_matchers_real.py --seeds 11 --out $E/$t.json.tmp --ckpt v144$t=$f --ckpt v124=$REF > $E/$t.log 2>&1 &&
    mv $E/$t.json.tmp $E/$t.json && { echo \"=== v144 $t ${c:-ALL CELLS} (\$(date '+%F %T'))\"; python evaluation/cmp_vs_ref.py $E/$t.json v124; } >> $E/summary.txt 2>&1"
}
log "watchdog start"
while true; do
  failed mp3d-div-build && ! grep -q "build done" $R/evaluation/mp3d/build_div.log && restart mp3d-div-build 40G -E MP3D_PROCS=8 /usr/bin/bash $R/data_prep/mp3d/run_diverse.sh
  if failed v144; then sleep 60; restart v144 16G /usr/bin/bash $R/research/fullrange_sp/runs/v144_mp3d_div_ft.sh; fi
  if ! systemctl --user is-active -q eval-v144; then
    todo=""
    for f in $(ls $DIR/checkpoint_ep*.pth 2>/dev/null | sort -V); do
      t=$(basename $f .pth | sed 's/checkpoint_//')
      [ -s $E/$t.json ] || [ "$(cat $E/$t.tries 2>/dev/null || echo 0)" -ge 2 ] || { todo="$t $f"; break; }
    done
    trained=$(grep -c "exit 0" $R/evaluation/fullrange_sp/v144_mp3d2_ft_f8.log 2>/dev/null)
    if [ -n "$todo" ]; then
      set -- $todo; evalrun $1 $2 ScanNet++
    elif [ "${trained:-0}" -ge 1 ]; then
      best=$($PY - <<PYEOF
import json, glob, os, numpy as np
best, bs = None, -1
for f in glob.glob('$E/ep*.json'):
    if f.endswith('_all.json'): continue
    m = json.load(open(f))['models']; k = [x for x in m if x != 'v124'][0]
    c = m[k]['cells']['ScanNet++']; s = c.get('strict', -1)
    if s > bs: best, bs = os.path.basename(f)[:-5], s
print(best or '')
PYEOF
)
      if [ -n "$best" ] && [ ! -s $E/${best}_all.json ] && [ "$(cat $E/${best}_all.tries 2>/dev/null || echo 0)" -lt 2 ]; then
        evalrun ${best}_all $DIR/checkpoint_$best.pth ""
      else
        log "all done (best on ScanNet++: $best)"; exit 0
      fi
    fi
  fi
  sleep 300
done
}
main "$@"; exit
