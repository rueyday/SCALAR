#!/bin/bash
# Orchestrator for the remaining dataset work (Ruey 2026-10-14: "complete the Space dataset first then
# complete the outdoor dataset").  Run as ONE capped systemd user unit so stages never overlap:
#   systemd-run --user --unit=datasets -p MemoryMax=28G -p CPUQuota=800% -p OOMPolicy=continue \  (NO MemoryHigh: it triggers systemd-oomd)
#       bash -lc "... research/studies/run_datasets.sh >> evaluation/run_datasets.log 2>&1"
# A separate unit (tools/disk_guard.sh) freezes this one if the internal drive drops below 15 GB free.
# Every stage skips work that is already done, so the unit can simply be restarted.
set -u
R=$(cd "$(dirname "$0")/.." && pwd); cd "$R"
source ~/miniconda3/etc/profile.d/conda.sh; conda activate torch5090
log() { echo "[$(date '+%F %T')] $*"; }

# 0. Archive the raw Spires camera JPEGs to the external SSD (Ruey 2026-10-14, option 1).
#    The SSD is exFAT with 2 MB clusters, so ~200k small JPEGs copied file-by-file overflow it (tried:
#    88 GB filled 171 GB).  One uncompressed tar per walk avoids that.  The pipeline no longer reads
#    raw/cam0 (every walk is converted into test_data/spires/seq and GT is built); restore with
#    tar -xf <walk>_cam0.tar -C ~/datasets/oxford_spires/sequences/<walk>/raw
ARC=/mnt/crucial/oxford_spires_archive; DS=~/datasets/oxford_spires/sequences
mkdir -p "$ARC"
[ -f "$ARC/README.txt" ] || printf '%s\n' "Raw Oxford Spires cam0 JPEGs, one tar per walk (archived 2026-10-14 by research/studies/run_datasets.sh)." \
  "Restore: tar -xf <walk>_cam0.tar -C ~/datasets/oxford_spires/sequences/<walk>/raw" > "$ARC/README.txt"
for d in "$DS"/*/raw/cam0; do
  [ -d "$d" ] || continue
  w=$(basename "$(dirname "$(dirname "$d")")"); t="$ARC/${w}_cam0.tar"
  [ -f "test_data/spires/seq/$w/meta.json" ] || { log "keep $w (not converted yet: spires_to_tum reads raw/cam0)"; continue; }
  n=$(find "$d" -type f | wc -l); [ "$n" -eq 0 ] && continue
  log "archive $w ($n images)"
  tar -cf "$t" -C "$(dirname "$d")" cam0 || { log "tar FAILED for $w, kept"; rm -f "$t"; continue; }
  m=$(tar -tf "$t" | grep -c '\.jpg$'); sz=$(du -sb "$d" | cut -f1); tz=$(stat -c %s "$t")
  if [ "$m" -eq "$n" ] && [ "$tz" -ge "$sz" ]; then
    rm -rf "$d" && log "  verified ($m files, $tz bytes) -> removed internal cam0"
  else
    log "  VERIFY FAILED for $w ($m vs $n files): internal copy kept"; rm -f "$t"
  fi
done
log "free on /: $(df -h --output=avail / | tail -1)"

# 1. SPACE: finish the 39-model expansion (render -> maps -> flash refs -> pairs)
if grep -q "== space done" evaluation/run_datasets.log 2>/dev/null; then
  log "== space already done (run_datasets.log), skipping"
else
  log "== space"
  data_prep/space/expand_v2.sh
  log "== space done"
fi

# space catch-ups (THEMIS, capped re-triangulation) run in their own units; do not stack memory caps
while systemctl --user is-active -q space-themis || systemctl --user is-active -q space-catchup; do sleep 120; done
log "== space catch-ups finished"
# 2. OUTDOOR: full-walk SfM v2 (one walk at a time: a full-walk triangulation needs up to 17 GB)
log "== spires full-walk SfM v2"
for w in $(ls test_data/spires/seq | grep '^2024' | grep -v __q); do research/studies/outdoor/run_sfm_v2.sh "$w"; done \
  >> test_data/spires/sfm_v2/batch.log 2>&1
# 3. OUTDOOR: extra walks (GT-gated) -> quarters -> SLAM -> SfM -> SfM v2 -> TLS refs -> all pair sets
log "== spires extra walks + pairs"
data_prep/outdoor/extend_extra.sh
log "== ALL DONE"
