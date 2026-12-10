#!/bin/bash
# v124 real matches on Spires reference variants vs the shipped cell, 11 seeds, one session, Spires per-cell preset.
# args: variant names under test_data/spires/variants (shipped = the q3200 cell itself)
cd /home/rueyday/scale-aware-cross-modal-registration
while systemctl --user is-active -q spires-var5; do sleep 30; done
source ~/miniconda3/etc/profile.d/conda.sh; conda activate torch5090
CK=v124=third_party/ScalePluckerNet/output/synthetic_fsp11/v124_fsp11_ft_f8/best_val_checkpoint.pth
for v in "$@"; do
  d=test_data/spires/variants/$v; [ "$v" = shipped ] && d=test_data/spires/pairs_q3200
  [ -s research/studies/spires_ref/real_$v.json ] && continue
  echo "[$(date '+%F %T')] real v124 on $v"
  CELLS=spires SPIRES_PAIRS=$d GPU_MEM_FRAC=0.15 python baselines/eval_matchers_real.py --seeds 11 --out research/studies/spires_ref/real_$v.json --ckpt $CK
done
python - "$@" <<'P'
import json, sys
from scipy.stats import binomtest
ok=lambda v,s: v[0]<5 and (not s or v[1]<10)
L={v: json.load(open(f"research/studies/spires_ref/real_{v}.json"))["models"]["v124"]["per_pair"] for v in sys.argv[1:]}
b=L["shipped"]
for v,pp in L.items():
    ks=[k for k in pp if k in b]
    row=f"{v:22s} n {len(pp)} strict {sum(ok(x,1) for x in pp.values())} rot<5 {sum(ok(x,0) for x in pp.values())} rot<10 {sum(x[0]<10 for x in pp.values())} flips {sum(x[0]>150 for x in pp.values())}"
    if v!="shipped":
        for s,lab in ((1,'strict'),(0,'rot<5')):
            w=sum(ok(pp[k],s) and not ok(b[k],s) for k in ks); l=sum(ok(b[k],s) and not ok(pp[k],s) for k in ks)
            row+=f" | {lab} vs shipped +{w}/-{l} p {binomtest(w,w+l).pvalue if w+l else 1:.3f}"
    print(row)
    open("research/studies/spires_ref/results_real.txt","a").write(row+"\n")
P
