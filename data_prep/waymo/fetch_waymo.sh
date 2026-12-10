#!/usr/bin/env bash
# Stream Waymo Open v1.4.3 (individual_files: 798 training + 202 validation segments, ~1 TB raw) through extract_waymo.py: per segment
# gsutil cp (~1 GB, ~13 s) -> extract (~40 s, 2.4 GB RAM) -> /mnt/crucial/waymo/<split>/<segment>.npz (~97 MB) -> raw deleted.
# WAYMO_PROCS (4) in parallel; resumable (existing npz skipped). Auth = Ruey's gcloud login (2026-11-30). NEVER edit while unit waymo-fetch runs.
set -u
R=/home/rueyday/scale-aware-cross-modal-registration; G=$HOME/local_deps/google-cloud-sdk/bin; B=gs://waymo_open_dataset_v_1_4_3/individual_files
L=$R/evaluation/waymo/segments.txt
[ -s $L ] || for s in validation training; do $G/gsutil ls $B/$s/ | grep tfrecord | sed "s|^|$s |"; done > $L
echo "[$(date '+%F %T')] $(wc -l < $L) segments listed"
one() {
  split=$1; url=$2; seg=$(basename $url .tfrecord); seg=${seg%_with_camera_labels}
  [ -f /mnt/crucial/waymo/$split/$seg.npz ] && return 0
  t=$HOME/waymo_tmp/$seg; mkdir -p $t
  for try in 1 2 3; do $G/gsutil -q cp $url $t/ && break; sleep 20; done
  PYTHONPATH=$HOME/local_deps/wod_py nice -n 10 $HOME/local_deps/protoc_venv/bin/python $R/data_prep/waymo/extract_waymo.py $t/$(basename $url) \
    /mnt/crucial/waymo/$split || echo "FAILED $split $seg"
  rm -rf $t
}
export -f one; export G R
xargs -P ${WAYMO_PROCS:-4} -L 1 bash -c 'one "$0" "$1"' < $L
echo "[$(date '+%F %T')] waymo fetch done: $(ls /mnt/crucial/waymo/training | wc -l) training, $(ls /mnt/crucial/waymo/validation | wc -l) validation"
