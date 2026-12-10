#!/bin/bash
# 2026-11-21 overnight queue (Ruey: "keep trying ideas until 11 am"): keeps <= 2 Semantic3D trainings running.  Jobs are lines of
# evaluation/pluckernet/queue.txt:  <unit>|<command run in third_party/PlueckerNet>|<log name>.  A job starts when fewer than 2
# pn_sem3d_* units are active and the older chains (chain-ord, chain-kc-ord) have finished launching.  Started jobs move to
# queue_done.txt.  Stops at 11:00 (no new launches after that).
R=/home/rueyday/scale-aware-cross-modal-registration; Q=$R/evaluation/pluckernet/queue.txt; PN=$R/third_party/PlueckerNet
touch $Q $R/evaluation/pluckernet/queue_done.txt
while [ "$(date +%H%M)" -lt 1100 ] || [ "$(date +%H)" -ge 18 ]; do
  n=$(systemctl --user list-units --type=service --state=active --no-legend 'pn_sem3d_*' | wc -l)
  busy=0; for c in chain-ord chain-kc-ord; do systemctl --user is-active -q $c && busy=1; done
  if [ "$n" -lt $((2 - busy)) ] && [ -s $Q ]; then
    line=$(head -1 $Q); sed -i '1d' $Q; IFS='|' read unit cmd log <<<"$line"
    systemd-run --user --collect --unit=$unit -p MemoryMax=16G -p OOMPolicy=continue -p WorkingDirectory=$PN \
      -E NUMPY_MADVISE_HUGEPAGE=0 -E OMP_NUM_THREADS=2 -E PYTHONUNBUFFERED=1 bash -c "cd $PN && $cmd >> $R/evaluation/pluckernet/$log.log 2>&1"
    echo "$(date '+%F %T') $line" >> $R/evaluation/pluckernet/queue_done.txt; sleep 60
  fi
  sleep 30
done
