#!/usr/bin/env bash
# 2026-11-28: fsp16_ft.sh gen generated all 600 train shards but packing hit ENOSPC on /mnt/crucial (100% full).
# Move the shards to the nvme, pack there (generation skipped: shards exist, same seeds), symlink, build mix16_11 on the nvme,
# then write "data ready" to gen_fsp16.log (units v141/v142 from fsp16_ft100.sh wait for it). NEVER edit while running.
main() {
set -uo pipefail
R=/home/rueyday/scale-aware-cross-modal-registration; SPN=$R/third_party/ScalePluckerNet
PY=~/miniconda3/envs/torch5090/bin/python; OUT=/mnt/crucial/scalar_datasets; LOC=$HOME/scalar_datasets_local
exec >> "$R/evaluation/fullrange_sp/gen_fsp16.log" 2>&1
cd "$SPN"; mkdir -p $LOC
echo "[$(date '+%F %T')] recover: moving shards to $LOC"
rm -rf "$OUT/synthetic_fsp16_train"                                   # only the partial packed_v1.tmp
[ -d "$LOC/synthetic_fsp16_train.shards" ] || { cp -r "$OUT/synthetic_fsp16_train.shards" "$LOC/" && rm -rf "$OUT/synthetic_fsp16_train.shards"; } || exit 1
[ $(ls $LOC/synthetic_fsp16_train.shards/*.npz | wc -l) -eq 600 ] || { echo "shard count wrong"; exit 1; }
echo "[$(date '+%F %T')] recover: packing"
env OMP_NUM_THREADS=1 $PY synthetic_gen.py fsp16 --name synthetic_fsp16 --out_dir $LOC --workers 16 --n_valid 0 --n_train 300000 || exit 1
[ -d "$LOC/synthetic_fsp16_train/packed_v1" ] || { echo "no packed_v1"; exit 1; }
rm -f "$SPN/dataset/synthetic_fsp16_train"; ln -s "$LOC/synthetic_fsp16_train" "$SPN/dataset/synthetic_fsp16_train"
[ -e "$SPN/dataset/synthetic_fsp16_valid" ] || ln -s "$OUT/synthetic_fsp16_valid" "$SPN/dataset/synthetic_fsp16_valid"
[ -d "$LOC/synthetic_mix16_11_train/packed_v1" ] || env MIX_OUT=$LOC $PY $R/research/fullrange_sp/mix_splits.py --name synthetic_mix16_11 \
    --src synthetic_fsp16:150000 synthetic_fsp11:150000 --split train --seed 161 || exit 1
[ -d "$LOC/synthetic_mix16_11_valid/packed_v1" ] || env MIX_OUT=$LOC $PY $R/research/fullrange_sp/mix_splits.py --name synthetic_mix16_11 \
    --src synthetic_fsp16:1500 synthetic_fsp11:1500 --split valid --seed 161 || exit 1
for s in train valid; do [ -e "$SPN/dataset/synthetic_mix16_11_$s" ] || ln -s "$LOC/synthetic_mix16_11_$s" "$SPN/dataset/synthetic_mix16_11_$s"; done
echo "[$(date '+%F %T')] data ready (recover); v141 / v142 units start training"
}
main "$@"; exit
