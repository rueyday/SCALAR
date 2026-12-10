#!/bin/bash
# pack_scannetpp.sh — reclaim exFAT cluster slack from downloaded ScanNet++.
#
# /mnt/crucial is exFAT with a 2 MiB cluster, so each of the ~816 tiny files in
# a DSLR image/mask directory consumes a whole cluster: 2.8 MB of masks occupy
# 1.6 GB.  Measured slack is 3.2x per scene (2.7 GB real -> 8.5 GB on disk).
#
# Fix: tar each offending directory and empty it, KEEPING THE DIRECTORY.  The
# downloader skips assets via `tgt_path.is_dir()`, so an empty directory still
# counts as present and nothing is re-downloaded.  Cost: one 2 MiB cluster per
# emptied dir (~8 MiB/scene) instead of ~1.6 GB each.
#
# SAFETY: the tar is written first, verified by file count, and only then are
# the originals removed.  Any mismatch aborts that directory untouched.
# Scenes touched within --fresh-min minutes are skipped so an in-flight
# download is never packed underneath itself.
#
#   bash data_prep/indoor/pack_scannetpp.sh [--fresh-min 15] [--limit N] [--dry-run]
set -u
ROOT=/mnt/crucial/scannetpp/data
LOG=/home/rueyday/scannetpp_download/pack.log
FRESH=15; LIMIT=100000; DRY=0
while [ $# -gt 0 ]; do case "$1" in
  --fresh-min) FRESH=$2; shift 2;; --limit) LIMIT=$2; shift 2;;
  --dry-run) DRY=1; shift;; *) echo "unknown arg $1"; exit 1;; esac; done
say(){ echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

# only these carry meaningful slack (many small files); iphone/scans/colmap are
# a handful of large files and are left alone
DIRS="dslr/resized_images dslr/resized_anon_masks dslr/resized_undistorted_images dslr/resized_undistorted_masks"

say "packing under $ROOT (skip scenes newer than ${FRESH}min, limit $LIMIT)"
before=$(df --block-size=1 /mnt/crucial | tail -1 | awk '{print $4}')
n=0
for scene in $(ls "$ROOT" 2>/dev/null); do
  [ $n -ge $LIMIT ] && break
  sd="$ROOT/$scene"
  [ -d "$sd" ] || continue
  # skip anything still being written
  if [ -n "$(find "$sd" -newermt "-${FRESH} minutes" -print -quit 2>/dev/null)" ]; then
    continue
  fi
  for rel in $DIRS; do
    d="$sd/$rel"
    [ -d "$d" ] || continue
    cnt=$(find "$d" -type f | wc -l)
    [ "$cnt" -eq 0 ] && continue          # already packed
    case "$rel" in *masks) tf="$d.tar.gz"; topt="-czf";; *) tf="$d.tar"; topt="-cf";; esac
    if [ $DRY -eq 1 ]; then echo "  would pack $rel ($cnt files)"; continue; fi
    if ! tar -C "$(dirname "$d")" $topt "$tf" "$(basename "$d")" 2>>"$LOG"; then
      say "  TAR FAILED $scene/$rel — leaving untouched"; rm -f "$tf"; continue
    fi
    case "$rel" in *masks) inc=$(tar -tzf "$tf" 2>/dev/null | grep -vc '/$');;
                       *) inc=$(tar -tf  "$tf" 2>/dev/null | grep -vc '/$');; esac
    if [ "$inc" -ne "$cnt" ]; then
      say "  COUNT MISMATCH $scene/$rel (tar $inc vs disk $cnt) — leaving untouched"
      rm -f "$tf"; continue
    fi
    find "$d" -mindepth 1 -delete       # empty it, KEEP the dir so resume works
    n=$((n+1))
  done
done
after=$(df --block-size=1 /mnt/crucial | tail -1 | awk '{print $4}')
say "packed $n directories; free $(numfmt --to=iec $before) -> $(numfmt --to=iec $after) (reclaimed $(numfmt --to=iec $((after-before))))"
