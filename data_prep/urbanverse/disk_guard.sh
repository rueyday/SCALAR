#!/usr/bin/env bash
# Overnight guard (2026-12-04, / at 99%, 22 GB free): log free space on / every 10 min; below 5 GB stop the UrbanVerse / CraftBench builds
# (they resume from their done markers on restart) instead of letting a render or SLAM write fail mid-walk.  Log evaluation/urbanverse/disk_guard.log.
main() {
LOG=/home/rueyday/scale-aware-cross-modal-registration/evaluation/urbanverse/disk_guard.log
while true; do
  free=$(df -BG --output=avail / | tail -1 | tr -dc 0-9)
  echo "[$(date '+%F %T')] / free ${free} GB" >> $LOG
  if [ "$free" -lt 5 ]; then
    for u in uv-build uv-big6 uv-craft-build; do systemctl --user is-active -q $u && systemctl --user stop $u && echo "[$(date '+%F %T')] STOPPED $u (disk)" >> $LOG; done
    exit 0
  fi
  sleep 600
done
}
main "$@"; exit
