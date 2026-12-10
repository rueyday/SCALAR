#!/bin/bash
# Oxford Spires cell rebuild under the ScanNet++ / space rules (data_prep/outdoor/spires_cell_rebuild.md, Ruey 2026-11-03).
#   systemd-run --user --unit=spires-rebuild -p MemoryMax=28G -p OOMPolicy=continue bash data_prep/outdoor/rebuild_cell.sh
# Waits for v114 (TLS loading in make_gt needs the RAM its 48G unit holds).  Every step is resumable: finished GT /
# sequences / maps / references are skipped.  Logs to test_data/spires/rebuild.log.
set -u
R=$(cd "$(dirname "$0")/../.." && pwd); cd "$R"
source ~/miniconda3/etc/profile.d/conda.sh; conda activate torch5090
SP=test_data/spires; DS=~/datasets/oxford_spires/sequences; AR=/mnt/crucial/oxford_spires_archive
log() { echo "[$(date +%T)] $*"; }
OURS="2024-03-12-keble-college-01 2024-03-14-blenheim-palace-03 2024-03-14-blenheim-palace-04
      2024-03-15-bodleian-library-01 2024-03-18-christ-church-01 2024-03-18-christ-church-04 2024-03-20-christ-church-06"

log "waiting for v114 to finish"
while systemctl --user is-active -q v114; do sleep 300; done
log "v114 done (result $(systemctl --user show v114 -p Result --value))"

B=$SP/_bak_2026-11-03
if [ ! -d $B ]; then
  log "backup -> $B"; mkdir -p $B
  for d in pairs pairs_best pairs_best_cap4000 pairs_best_cap4000_all; do cp -a $SP/$d $B/; done
fi

for w in $OURS; do
  td=$DS/$w/processed/trajectory
  restored=0
  if [ -z "$(ls $DS/$w/raw/cam0 2>/dev/null | head -1)" ]; then
    log "$w: restore cam0 from the archive"; mkdir -p $DS/$w/raw; tar -xf $AR/${w}_cam0.tar -C $DS/$w/raw; restored=1
  fi
  if [ ! -s $td/gt-tum-ours-icp.txt ]; then
    log "$w: make_gt (per-keyframe ICP fitness, TLS-anchored frames)"
    OMP_NUM_THREADS=8 python data_prep/outdoor/make_gt.py $w | tail -1
  fi
  if [ -s $td/gt-tum-ours-icp.txt ] && ! grep -q gt_anchored_only $SP/seq/$w/meta.json 2>/dev/null; then
    log "$w: TUM sequence (GT on anchored frames only)"
    python data_prep/outdoor/spires_to_tum.py $w | tail -1
    rm -f $SP/seq/${w}__q*/meta.json          # quarters re-cut: their GT changes, images and maps stay
  fi
  [ $restored = 1 ] && rm -rf $DS/$w/raw/cam0 && log "$w: restored cam0 removed"
done

log "quarters"; python data_prep/outdoor/pipeline.py quarters | tail -3
log "stock SLAM (new units only)"; OMP_NUM_THREADS=2 python data_prep/outdoor/pipeline.py slam --jobs 3 | tail -30
log "TLS references (new walks only)"; python data_prep/outdoor/pipeline.py refs | tail -5
log "pairs pass 1"; python data_prep/outdoor/pipeline.py pairs --frontend best --cap 4000 | tail -4
log "tuned SLAM"; OMP_NUM_THREADS=2 python data_prep/outdoor/pipeline.py tuned --jobs 3 --cap 4000 | tail -80
log "pairs pass 2"; python data_prep/outdoor/pipeline.py pairs --frontend best --cap 4000 | tail -4
log "raw recap"; python data_prep/common/recap_pairs.py --rule all --domains spires 2>&1 | tail -3
log "== all done"
