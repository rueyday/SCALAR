#!/bin/bash
# fetch_scannetpp.sh — set up and run the ScanNet++ download, detached.
#
#   setsid nohup bash data_prep/indoor/fetch_scannetpp.sh /path/to/data_download.zip \
#       >/dev/null 2>&1 </dev/null & disown
#
# The script zip comes from the logged-in ScanNet++ dashboard; it is not
# publicly fetchable, so it has to be supplied.  Everything else is automatic.
#
#  * The token lives ONLY in ~/scannetpp_download/token.txt (mode 600, internal
#    disk).  /mnt/crucial is exFAT with no POSIX permissions, so nothing secret
#    goes there.  The repo .gitignore also excludes *download_scannetpp.yml.
#  * setsid + retry loop => survives ssh logout; a dropped transfer resumes
#    because already-downloaded files are skipped.
#  * A cheap metadata-only pass validates the token BEFORE the bulk transfer.
set -u
ZIP="${1:?usage: fetch_scannetpp.sh /path/to/data_download.zip}"
STAGE=/home/rueyday/scannetpp_download
DEST=/mnt/crucial/scannetpp
LOG=$STAGE/download.log   # internal disk, mode 700: the script echoes the token
TOKENF=$STAGE/token.txt
REPO=/home/rueyday/scale-aware-cross-modal-registration
mkdir -p "$STAGE" "$DEST"; chmod 700 "$STAGE"
say(){ echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
# every invocation goes through this so the token can never reach the log
runlog(){ "$@" 2>&1 | sed -u "s/$TOKEN/<TOKEN>/g" >> "$LOG"; return ${PIPESTATUS[0]}; }

[ -s "$TOKENF" ] || { echo "missing $TOKENF"; exit 1; }
TOKEN=$(tr -d ' \n\r' < "$TOKENF")

say "unpacking $ZIP"
unzip -o -q "$ZIP" -d "$STAGE" || { say "unzip FAILED"; exit 1; }
YML=$(find "$STAGE" -name 'download_scannetpp.yml' | head -1)
PYS=$(find "$STAGE" -name 'download_scannetpp.py' | head -1)
REQ=$(find "$STAGE" -name 'requirements.txt' | head -1)
if [ -z "$YML" ] || [ -z "$PYS" ]; then say "script/yml not found in the zip"; exit 1; fi
say "script: $PYS"

# isolated venv — never touch torch5090, which runs the trainings
V=$STAGE/.venv
if [ ! -x "$V/bin/python" ]; then
  /home/rueyday/miniconda3/envs/torch5090/bin/python -m venv "$V" >>"$LOG" 2>&1
fi
"$V/bin/pip" install -q --upgrade pip >>"$LOG" 2>&1
if [ -n "$REQ" ]; then nice -n 10 "$V/bin/pip" install -q -r "$REQ" >>"$LOG" 2>&1; fi
say "venv ready"

runlog python3 "$REPO/data_prep/indoor/_scannetpp_fill_config.py" "$YML" "$TOKEN" "$DEST"
if [ $? -ne 0 ]; then say "CONFIG SUBSTITUTION FAILED — see $LOG"; exit 1; fi
chmod 600 "$YML"
cd "$(dirname "$PYS")" || exit 1

say "validating token with a cheap metadata-only pass"
sed -i 's/^metadata_only:.*/metadata_only: true/' "$YML"
yes y | nice -n 10 "$V/bin/python" "$(basename "$PYS")" "$YML" 2>&1 \
    | sed -u "s/$TOKEN/<TOKEN>/g" >>"$LOG"
mrc=${PIPESTATUS[1]}
sed -i 's/^metadata_only:.*/metadata_only: false/' "$YML"
if [ $mrc -ne 0 ]; then
  say "METADATA PASS FAILED rc=$mrc — token or network problem; NOT starting the bulk transfer"
  exit 1
fi
say "token OK"

say "starting bulk download -> $DEST"
# The downloader writes UNPACKED, and exFAT's 2 MiB cluster inflates each scene
# 3.2x (8.5 GB on disk for 2.7 GB of data).  A packer runs alongside to tar the
# DSLR image/mask dirs back down; this guard makes sure it has kept up before
# each attempt, so the volume can never fill mid-transfer.
guard_disk(){
  for _ in $(seq 1 30); do
    free=$(df --block-size=1 /mnt/crucial | tail -1 | awk '{print $4}')
    if [ "$free" -gt 161061273600 ]; then return 0; fi     # 150 GiB
    say "free $(numfmt --to=iec $free) < 150G — packing to reclaim slack"
    bash "$REPO/data_prep/indoor/pack_scannetpp.sh" --fresh-min 5 >/dev/null 2>&1
    sleep 30
  done
  say "DISK GUARD EXHAUSTED — stopping rather than filling the volume"; return 1
}
# Stray *.zip files are ALWAYS leftovers: the downloader deletes each zip right
# after extracting it.  But its skip test is `local_path.is_file()`, so a
# truncated zip from an interrupted run is treated as complete and then fails
# to unzip on EVERY retry (this cost one restart: a 0-byte iphone/depth.zip).
# Clear them before each attempt, while no download is running.
clean_stray_zips(){
  local n
  n=$(find "$DEST/data" -name '*.zip' -print -delete 2>/dev/null | wc -l)
  [ "$n" -gt 0 ] && say "cleared $n stray zip(s) from an interrupted run"
  return 0
}
for attempt in $(seq 1 200); do
  guard_disk || break
  clean_stray_zips
  say "attempt $attempt"
  yes y | nice -n 10 "$V/bin/python" "$(basename "$PYS")" "$YML" 2>&1 \
      | sed -u "s/$TOKEN/<TOKEN>/g" >>"$LOG"
  rc=${PIPESTATUS[1]}
  if [ $rc -eq 0 ]; then say "DOWNLOAD COMPLETE (rc=0)"; break; fi
  say "exited rc=$rc — retry in 60 s (downloaded files are skipped)"
  sleep 60
done
say "on disk: $(du -sh "$DEST" 2>/dev/null | cut -f1)"
say "$(df -h /mnt/crucial | tail -1)"
