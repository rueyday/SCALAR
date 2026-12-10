#!/usr/bin/env bash
# HM3D v0.2 textured meshes (glb format) -> /mnt/crucial/hm3d (2026-11-30, Ruey: "can you try getting HM3D"). Auth: Matterport API token in
# ~/.hm3d_token (HM3D_USER = token id, HM3D_PASS = secret; never in this file); the API answers 307 -> a signed URL, ranges supported, so
# curl -C - resumes. val (4 GB) first, then train (32 GB). Then each tar is extracted in place (~900 folders of large .glb: fine on exFAT).
set -u; . ~/.hm3d_token; D=/mnt/crucial/hm3d; cd $D
for s in val train; do
  f=hm3d-$s-glb-v0.2.tar
  [ -f $f.ok ] && continue
  for try in $(seq 1 30); do
    curl -sSL --fail -u "$HM3D_USER:$HM3D_PASS" -C - --retry 3 --speed-limit 50000 --speed-time 120 -o $f \
      https://api.matterport.com/resources/habitat/$f && { touch $f.ok; echo "[$(date '+%F %T')] $f done $(du -h $f | cut -f1)"; break; }
    echo "[$(date '+%F %T')] $f try $try failed, $(du -h $f 2>/dev/null | cut -f1) so far"; sleep 30
  done
  [ -f $f.ok ] || { echo "$f FAILED"; exit 1; }
  mkdir -p $s && tar xf $f -C $s && touch $s.extracted && echo "[$(date '+%F %T')] $s extracted: $(ls $s | wc -l) scenes"
done
echo "[$(date '+%F %T')] hm3d fetch done"
