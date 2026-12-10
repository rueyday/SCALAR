#!/usr/bin/env bash
# v147 = v124 fine-tuned on HM3D + MP3D rendered-SLAM pairs (2026-12-02, Ruey: "I remember we have MP3D also can you try another finetuning
# with those added in").  = v146's recipe exactly (lr 3e-5 cosine, 20 epochs x 32000 pairs, cap 3200, every epoch kept); only the data
# differs: pack synthetic_hm3d_mp3d = hm3d/pairs_div + mp3d pairs + pairs_div; valid = the 100 HM3D val houses + v144's 4 MP3D houses.
# uv-fetch is STOPPED for the duration (memory budget: uv-build 36G + pack 20G / train 10G + eval 12G) and restarted at the end
# (uv-build still has days of converted scenes queued).  Each epoch scored by unit v147-eval on ScanNet++ TUNE half + Spires + space,
# 5 seeds, vs v124 -> evaluation/v147/summary.txt.  Log evaluation/v147/chain.log.  NEVER edit while unit v147-chain runs.
main() {
set -uo pipefail
R=/home/rueyday/scale-aware-cross-modal-registration; SPN=$R/third_party/ScalePluckerNet; PY=~/miniconda3/envs/torch5090/bin/python
E=$R/evaluation/v147; DS=synthetic_hm3d_mp3d; NAME=v147_hm3d_mp3d_ft_lr3e5
exec >> $E/chain.log 2>&1
log() { echo "[$(date '+%F %T')] $*"; }
run() { local u=$1 m=$2; shift 2
  systemd-run --user --unit $u --wait --collect -q -p MemoryMax=$m -p MemorySwapMax=0 -p StandardOutput=append:$E/$u.log -p StandardError=append:$E/$u.log "$@"; }
log "stop uv-fetch"; systemctl --user stop uv-fetch; systemctl --user reset-failed uv-fetch 2>/dev/null
log "pack $DS"
run v147-pack 20G --nice 5 --working-directory=$R $PY -u $R/data_prep/mp3d/pack_mp3d.py --name $DS --k 8 --pairs hm3d/pairs_div,pairs,pairs_div --valid TEEsavR23oF,HaxA7YrQdEC,wcojb4TFT35,k1cupFYWXJ6,BHXhpBwSMLh,SUHsP6z2gcJ,tQ5s4ShP627,rsggHU7g7dh,y9hTuugGdiq,Qpor2mEya8F,CrMo8WxCyVb,7UrtFsADwob,mma8eWq3nNQ,svBbv1Pavdk,p53SfW6mjZe,h1zeeAwLh9Z,q3hn1WQ12rz,X4qjx5vquwH,rJhMRvNn4DS,6D36GQHuP8H,mL8ThkuaVTM,eF36g7L6Z9M,nrA1tAA17Yp,7MXmsvcQjpJ,Dd4bFSTQ8gi,jgPBycuV1Jq,BFRyYbPCCPE,BAbdmeyTvMZ,X7gTkoDHViv,QaLdnwvtxbs,5jp3fCRSRjc,yr17PDCnDDW,qyAac8rV8Zk,dHwjuKfkRUR,AWUFxHEyV3T,q3zU7Yy5E5s,7GAhQPFzMot,vBMLrTe4uLA,kJJyRFXVpx2,zt1RVoi7PcG,z9YwN9M8FpG,SByzJLxpRGn,hkr2MGpHD6B,DYehNKdT76V,q5QZSEeHe5g,c3WKCnkEdha,LNg5mXe1BDj,bCPU9suPUw9,ziup5kvtCCR,a8BtkwhxdRV,W7k2QWzBrFY,YRUkbU5xsYj,T6nG3E2Uui9,5cdEh9F2hJL,SiKqEZx7Ejt,c5eTyR3Rxyh,FnSn2KSrALj,L53DsRRk4Ch,cYkrGrCg2kB,3t8DB4Uzvkt,RJaJt8UjXav,GLAQ4DNUx5U,LT9Jq6dN3Ea,b28CWbpQvor,QHhQZWdMpGJ,fsQtJ8t3nTf,XNeHsjL6nBB,uLz9jNga3kC,vd3HHTEpmyA,MHPLjHsuG27,AYpsNQsWncn,VBzV5z6i1WS,F7EAMsdDASd,bxsVRursffK,uSKXQ5fFg6u,66seV3BWPoX,mv2HUxq3B53,4ok3usBNeis,XB4GS9ShBRE,7Ukhou1GxYi,Nfvxx8J5NCo,u1bkiGRVyu9,rXXL6twQiWc,u8ug2rtNARf,XMHNu9rRQ1y,dVW2D7TDctW,TPhiubUHKcP,hyFzGGJCSYs,hDBqLgydy1n,HMkoS756sz6,6s7QHgap2fW,cvZr5TUy5C5,bzCsHPLDztK,yZME6UR9dUN,HY1NcmCgn3n,auFeVz9Go4m,5hGmubEE6ZF,LEFTm3JecaC,8CRYizAb6yd,58NLZxWBSpk,5q7pvUzZiYa,e9zR4mvMWw7,kEZ7cmS4wCh,vyrNrziPKCB
rc=$?; log "pack exit $rc"; du -sh ~/scalar_datasets_local/${DS}_* | sed 's/^/    /'
if [ $rc = 0 ]; then
  systemd-run --user --unit v147-eval -q -p MemoryMax=12G --working-directory=$R /usr/bin/bash $R/research/fullrange_sp/runs/v147_eval.sh
  log "train $NAME"
  run v147 10G -E HP_DS=$DS -E WANDB=1 --working-directory=$R /usr/bin/bash $R/research/fullrange_sp/runs/hp_mp3d_train.sh $NAME 20 3e-5
  log "train exit $?"
fi
log "restart uv-fetch"
systemd-run --user --unit uv-fetch -q -p MemoryMax=16G -p MemorySwapMax=0 --nice 10 --working-directory=/home/rueyday/datasets/urbanverse   -p StandardOutput=append:$R/evaluation/urbanverse/fetch.log -p StandardError=append:$R/evaluation/urbanverse/fetch.log   /home/rueyday/local_deps/usd_venv/bin/python -u $R/data_prep/urbanverse/fetch_convert.py
log "chain done"
}
main "$@"; exit
