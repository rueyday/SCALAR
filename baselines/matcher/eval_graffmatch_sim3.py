#!/usr/bin/env python3
"""GraffMatch-Sim(3) (baselines/matcher/graffmatch_sim3.py) on a solver_sweep cache: same pairs, same matcher top-K.

    python baselines/matcher/eval_graffmatch_sim3.py --cache evaluation/fullrange_sp/solver_sweep/cache_v105_outdoor_all_cap8000.pkl \
        --tag v102 --procs 4 --out evaluation/graffmatch_sim3_v102.json [--cells spires] [--limit 20]

GraffMatch is deterministic (no sampling), so one run per pair.  Metrics as in solver_sweep / eval_matchers_real:
e_R (deg), scale error (%), translation error; per cell med e_R, rot<5, rot<10, strict (rot<5 and scale err<10%).
A pair the estimator cannot solve (too few associations / no non-parallel pair) scores e_R 180.
"""
import argparse
import json
import multiprocessing as mp
import os
import pickle
import sys
import time

import numpy as np

R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_G = {}


def _init(cache, tag, kw):
    sys.path.insert(0, R)
    d = pickle.load(open(cache, "rb"))
    _G.update(pairs=d["pairs"], corr=d["corr"][tag], kw=kw)


def _job(i):
    from baselines.matcher.graffmatch_sim3 import graffmatch_sim3
    p = _G["pairs"][i]
    q, r = _G["corr"][i][0], _G["corr"][i][1]
    t0 = time.time()
    try:
        out = graffmatch_sim3(p["Pq"], p["Pr"], q, r, **_G["kw"])
    except Exception as e:                                   # report, never crash the sweep
        print(f"  {p['cell']} {p['pid']}: {type(e).__name__}: {e}", flush=True)
        out = None
    dt = time.time() - t0
    if out is None:
        return i, (180.0, 1e9, 1e9, dt)
    Rm, t, s = out
    c = np.clip((np.trace(Rm.T @ p["Rg"]) - 1) / 2, -1, 1)
    return i, (float(np.degrees(np.arccos(c))), abs(float(s) / p["s"] - 1) * 100,
               float(np.linalg.norm(np.asarray(t).reshape(3) - p["t"])), dt)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cache", required=True)
    ap.add_argument("--tag", required=True, help="matcher tag in the cache (whose top-K feeds GraffMatch)")
    ap.add_argument("--topk", type=int, default=300)
    ap.add_argument("--ang_deg", type=float, default=5.0)
    ap.add_argument("--bw", type=float, default=0.05)
    ap.add_argument("--n_peaks", type=int, default=5)
    ap.add_argument("--cells", default="", help="comma list of cell substrings")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d = pickle.load(open(a.cache, "rb"))
    assert a.tag in d["corr"], f"tag {a.tag} not in cache: {list(d['corr'])}"
    meta = [(p["cell"], p["pid"]) for p in d["pairs"]]
    del d
    idx = [i for i, (c, _) in enumerate(meta) if not a.cells or any(k in c for k in a.cells.split(","))]
    idx = idx[:a.limit or None]
    kw = dict(topk=a.topk, ang_deg=a.ang_deg, bw=a.bw, n_peaks=a.n_peaks)
    print(f"[{time.strftime('%T')}] {len(idx)} pairs, tag {a.tag}, {kw}", flush=True)
    res = {}
    with mp.get_context("spawn").Pool(a.procs, initializer=_init, initargs=(a.cache, a.tag, kw)) as pool:
        for k, (i, e) in enumerate(pool.imap_unordered(_job, idx)):
            res[i] = e
            if (k + 1) % 50 == 0:
                print(f"[{time.strftime('%T')}] {k + 1}/{len(idx)}", flush=True)
    cells = {}
    for i in idx:
        cells.setdefault(meta[i][0], []).append(res[i])
    summary = {}
    for c, rows in cells.items():
        A = np.array(rows)
        summary[c] = dict(n=len(A), med_eR=float(np.median(A[:, 0])), rot5=int((A[:, 0] < 5).sum()),
                          rot10=int((A[:, 0] < 10).sum()), strict=int(((A[:, 0] < 5) & (A[:, 1] < 10)).sum()),
                          med_es=float(np.median(A[:, 1])), sec_per_pair=float(A[:, 3].mean()))
        s = summary[c]
        print(f"{c:22s} n={s['n']:4d}  med eR {s['med_eR']:6.2f}  rot<5 {s['rot5']}  rot<10 {s['rot10']}  "
              f"strict {s['strict']}  med es {s['med_es']:.1f}%  {s['sec_per_pair']:.2f}s/pair", flush=True)
    json.dump(dict(when=time.strftime("%F %T"), cache=a.cache, tag=a.tag, params=kw, summary=summary,
                   pairs=[meta[i] for i in idx], errors=[res[i] for i in idx]), open(a.out, "w"))
    print(f"-> {a.out}", flush=True)


if __name__ == "__main__":
    main()
