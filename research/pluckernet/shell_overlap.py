#!/usr/bin/env python3
"""OVERLAPPING rank shells for the shipped lean encoder (Ruey 2026-12-04: "the bins should have convolution style relationship ... pass
overlaps between each bins (based on the line count) ... half to a little to very little overlaps").  conv_in_ordinal cuts each line's
neighbour ranking into 8 disjoint shells (NUMS 1,4,16,64,128,256,384,512 of 512).  Here shell k additionally takes the first
round(f * w_{k+1}) ranks of the next shell and the last round(f * w_{k-1}) of the previous one (w = that shell's width in ranks):
f = SPN_OVERLAP (0 = shipped).  Same 192 features, no parameters, exactly invariant.  patch() edits lib.model in memory only.
    train:  python research/pluckernet/shell_overlap.py train <train.py args>      (cwd = third_party/ScalePluckerNet)
    eval:   SPN_OVERLAP=f python research/pluckernet/shell_overlap.py eval <eval_sem3d.py args>"""
import os
import runpy
import sys
from pathlib import Path

H = Path(__file__).resolve().parent
SPN = H.parents[1] / 'third_party/ScalePluckerNet'


def overlap_shells(base, M, f):
    w = [hi - lo + 1 for lo, hi in base]
    out = []
    for k, (lo, hi) in enumerate(base):
        lo2 = lo - (int(round(f * w[k - 1])) if k > 0 else 0)
        hi2 = hi + (int(round(f * w[k + 1])) if k + 1 < len(base) else 0)
        out.append((max(1, lo2), min(M, hi2)))
    return out


def patch():
    import torch
    import lib.model as Mo
    f = float(os.environ.get('SPN_OVERLAP', '0'))
    orig = Mo.conv_in_ordinal._shells

    def _shells(N):
        base = orig(N)
        return overlap_shells(base, max(int(N) - 1, 1), f) if f > 0 else base
    Mo.conv_in_ordinal._shells = staticmethod(torch._dynamo.disable(_shells))
    print(f'shell overlap f = {f}: shells at N=512 {Mo.conv_in_ordinal._shells(512)}', flush=True)


if __name__ == '__main__':
    mode, rest = sys.argv[1], sys.argv[2:]
    if mode == 'train':
        sys.path.insert(0, str(SPN)); os.chdir(SPN)
        patch()
        sys.argv = ['train.py'] + rest
        runpy.run_path(str(SPN / 'train.py'), run_name='__main__')
    else:
        sys.path.insert(0, str(H))
        import eval_sem3d  # noqa: E402  (puts our lib on the path)
        patch()
        sys.argv = ['eval_sem3d.py'] + rest
        eval_sem3d.main()
