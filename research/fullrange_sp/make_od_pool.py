#!/usr/bin/env python3
"""Pre-generate outdoor v2 training pairs (FSP_OD=2) for FSP_OD_POOL (fullrange_sp5_gen.py).

    FSP_OD=2 FSP_QMAX=8000 FSP_RMAX=8000 python research/fullrange_sp/make_od_pool.py OUT_DIR --n 60000 --procs 16
One compressed npz per pair with the training keys (matches, plucker1, plucker2, R_gt, t_gt, s_gt); seeds are the file
index, so an interrupted run resumes by skipping files that exist.  Run it with the SAME FSP_QMAX/FSP_RMAX as training.
"""
import argparse
import multiprocessing as mp
import os
import sys

import numpy as np

sys.path.insert(0, os.path.expanduser("~/spn-cleanup"))


def _job(a):
    out, i = a
    f = os.path.join(out, f"{i:06d}.npz")
    if os.path.exists(f):
        return 0
    import fullrange_sp5_gen as G
    assert G.OD >= 2 and not G.OD_POOL, "set FSP_OD=2 and unset FSP_OD_POOL"
    np.random.seed(1_000_000 + i)
    while True:
        pr = G.generate_pair_fsp("outdoor")
        if pr["matches"].shape[1] >= G._MIN_INLIERS:
            break
    np.savez_compressed(f + ".tmp.npz", **pr); os.replace(f + ".tmp.npz", f)
    return 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("--n", type=int, default=60000); ap.add_argument("--procs", type=int, default=16)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    with mp.get_context("spawn").Pool(a.procs) as pool:
        done = 0
        for k, r in enumerate(pool.imap_unordered(_job, [(a.out, i) for i in range(a.n)], chunksize=8)):
            done += r
            if (k + 1) % 2000 == 0:
                print(f"{k + 1}/{a.n} ({done} written)", flush=True)


if __name__ == "__main__":
    main()
