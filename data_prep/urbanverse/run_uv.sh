#!/usr/bin/env bash
# Full UrbanVerse build (2026-12-02, Ruey: "Let's continue with UrbanVerse"), after the download finished: phase 1 = scenes with
# geom.npz <= UV_BIG_MB (120) at UV_PROCS (7) in parallel, phase 2 = the big ones (75 of 375, 120-490 MB, ~8-12 GB each) at
# UV_BIG_PROCS (3).  Done markers make a restart skip finished walks.  Walks per scene UV_WALKS (12).  Log evaluation/urbanverse/build.log.
# (v1 re-passed while uv-fetch ran and serialised big scenes with a lock that left the other workers idle.)
# NEVER edit while unit uv-build runs.
main() {
R=/home/rueyday/scale-aware-cross-modal-registration; PY=~/miniconda3/envs/torch5090/bin/python
cd $R/data_prep/urbanverse
echo "[$(date '+%F %T')] phase 1: small scenes, ${UV_PROCS:-7} procs"
$PY -u build_urbanverse.py walks --scenes all --size small --walks ${UV_WALKS:-12} --procs ${UV_PROCS:-7}
echo "[$(date '+%F %T')] phase 2: big scenes, ${UV_BIG_PROCS:-3} procs"
$PY -u build_urbanverse.py walks --scenes all --size big --walks ${UV_WALKS:-12} --procs ${UV_BIG_PROCS:-3}
echo "[$(date '+%F %T')] all phases done"
}
main "$@"; exit
