#!/bin/bash
# Resource guard (replaces disk_guard.sh, 2026-10-17): FREEZE a systemd user unit when
#   * free space on / drops below 15 GB, or
#   * the unit's own memory pressure (cgroup memory.pressure, avg10) exceeds 35%
# and THAW it once disk > 20 GB AND pressure < 10%.  systemd-oomd kills a user unit whose pressure stays
# above 50% for 20 s (it killed `datasets` on 2026-10-16); freezing stops the stall clock, so the unit
# survives and just runs in bursts.  Freezing pauses processes in place -- nothing is lost.
UNIT=${1:-datasets}
CG=/sys/fs/cgroup/user.slice/user-$(id -u).slice/user@$(id -u).service/app.slice/$UNIT.service
while systemctl --user is-active -q "$UNIT" || [ "$(systemctl --user show "$UNIT" -p FreezerState --value)" = frozen ]; do
  free=$(df --output=avail -BG / | tail -1 | tr -dc 0-9)
  pr=$(awk '/^some/{split($2,a,"="); print int(a[2])}' $CG/memory.pressure 2>/dev/null); pr=${pr:-0}
  state=$(systemctl --user show "$UNIT" -p FreezerState --value)
  if [ "$state" = running ] && { [ "$free" -lt 15 ] || [ "$pr" -gt 35 ]; }; then
    systemctl --user freeze "$UNIT" && echo "[$(date '+%F %T')] FROZE $UNIT: disk ${free} GB, pressure ${pr}%"
  elif [ "$state" = frozen ] && [ "$free" -gt 20 ]; then
    # pressure of a frozen unit decays to ~0; wait a cool-down so the system can reclaim first
    sleep 20; pr=$(awk '/^some/{split($2,a,"="); print int(a[2])}' $CG/memory.pressure 2>/dev/null)
    [ "${pr:-0}" -lt 10 ] && systemctl --user thaw "$UNIT" && echo "[$(date '+%F %T')] thawed $UNIT: disk ${free} GB, pressure ${pr}%"
  fi
  sleep 3
done
echo "[$(date '+%F %T')] $UNIT finished; guard exiting"
