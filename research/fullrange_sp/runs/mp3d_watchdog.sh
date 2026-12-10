#!/usr/bin/env bash
# Watchdog for the MP3D build -> v143 chain (2026-11-29, Ruey: "I leave it to you to run automatically (make sure it continue)").
# Every 5 min:
#   * mp3d-build / mp3d-helper / v143: restart a unit ONLY if it ended with Result=failed (crash, OOM kill); a unit someone STOPPED
#     (Result=success) is left alone. At most 4 restarts per unit. mp3d-build resumes from the per-walk done markers; v143 resumes its own
#     training from checkpoint.pth (its launcher's logic).
#   * each new v143 snapshot checkpoint_ep{10,20,..}.pth, then best_val at the end, is evaluated vs v124 on the settled cells
#     (evaluator defaults = cell presets, 11 paired seeds, one session per snapshot), one evaluation at a time, in a MemoryMax unit.
#     Results: evaluation/eval_v143/<tag>.{json,log}; comparison lines collected in evaluation/eval_v143/summary.txt.
# Stops itself once v143 has finished training and every evaluation is done. NEVER edit this file while unit mp3d-watchdog runs it.
main() {
set -uo pipefail
R=/home/rueyday/scale-aware-cross-modal-registration; SPN=$R/third_party/ScalePluckerNet
DIR=$SPN/output/synthetic_mp3d/v143_mp3d_ft_f8; E=$R/evaluation/eval_v143; mkdir -p $E
REF=$SPN/output/synthetic_fsp11/v124_fsp11_ft_f8/best_val_checkpoint.pth
exec >> $E/watchdog.log 2>&1
declare -A N=([mp3d-build]=0 [mp3d-helper]=0 [v143]=0)
log() { echo "[$(date '+%F %T')] $*"; }
failed() { [ "$(systemctl --user show "$1" -p Result --value 2>/dev/null)" = failed ] && ! systemctl --user is-active -q "$1"; }
restart() {   # unit memmax command...
  local u=$1 m=$2; shift 2
  [ ${N[$u]} -ge 4 ] && return
  N[$u]=$((N[$u] + 1)); log "restart $u (#${N[$u]}): $(systemctl --user show $u -p Result,ExecMainStatus --value | paste -sd' ')"
  systemctl --user reset-failed $u
  systemd-run --user --unit $u -p MemoryMax=$m -p MemorySwapMax=0 "$@"
}
log "watchdog start"
while true; do
  if failed mp3d-build && ! grep -q "build done" $R/evaluation/mp3d/build.log; then
    restart mp3d-build 24G /usr/bin/bash $R/data_prep/mp3d/run_all.sh
  fi
  if failed mp3d-helper && ! grep -q "build done" $R/evaluation/mp3d/build.log; then
    restart mp3d-helper 16G --working-directory=$R/data_prep/mp3d -E MP3D_CPUS=0-7,16,17 -E MP3D_TEX_MAX=1024 \
      bash -c "exec ~/miniconda3/envs/torch5090/bin/python -u mp3d_helper.py --procs 2 >> $R/evaluation/mp3d/helper.log 2>&1"
  fi
  if failed v143; then
    sleep 60   # let a just-restarted build register as active before v143 checks it
    restart v143 16G /usr/bin/bash $R/research/fullrange_sp/runs/v143_mp3d_ft.sh
  fi
  # evaluations, one at a time
  if ! systemctl --user is-active -q eval-v143; then
    todo=""
    for f in $(ls $DIR/checkpoint_ep*.pth 2>/dev/null | sort -V); do
      t=$(basename $f .pth | sed 's/checkpoint_//')
      [ -s $E/$t.json ] || [ "$(cat $E/$t.tries 2>/dev/null || echo 0)" -ge 2 ] || { todo="$t $f"; break; }
    done
    trained=$(grep -c "exit 0" $R/evaluation/fullrange_sp/v143_mp3d_ft_f8.log 2>/dev/null)
    if [ -z "$todo" ] && [ "${trained:-0}" -ge 1 ] && [ -f $DIR/best_val_checkpoint.pth ] && [ ! -s $E/best.json ] && [ "$(cat $E/best.tries 2>/dev/null || echo 0)" -lt 2 ]; then
      todo="best $DIR/best_val_checkpoint.pth"
    fi
    if [ -n "$todo" ]; then
      set -- $todo; t=$1; f=$2
      echo $(( $(cat $E/$t.tries 2>/dev/null || echo 0) + 1 )) > $E/$t.tries
      log "evaluating $t (try $(cat $E/$t.tries))"
      systemctl --user reset-failed eval-v143 2>/dev/null
      systemd-run --user --unit eval-v143 -p MemoryMax=14G -p MemorySwapMax=0 --working-directory=$R bash -c "
        source ~/miniconda3/etc/profile.d/conda.sh; conda activate torch5090
        GPU_MEM_FRAC=0.15 python baselines/eval_matchers_real.py --seeds 11 --out $E/$t.json.tmp \
          --ckpt v143$t=$f --ckpt v124=$REF > $E/$t.log 2>&1 && mv $E/$t.json.tmp $E/$t.json &&
        { echo \"=== v143 $t  (\$(date '+%F %T'))\"; python evaluation/cmp_vs_ref.py $E/$t.json v124; } >> $E/summary.txt 2>&1"
    elif [ "${trained:-0}" -ge 1 ]; then
      log "all done"; exit 0
    fi
  fi
  sleep 300
done
}
main "$@"; exit
