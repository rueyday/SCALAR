#!/usr/bin/env python3
"""Solver sweep per matcher checkpoint on the real cells (Ruey 2026-10-27: "tune the solver").

    # 1) matcher forward once per model -> cache (GPU; never while training runs)
    PAIRS_TAG=all MERGED_CAP=8000 python research/fullrange_sp/solver_sweep.py forward --ckpt v101=<path> ... --cache C.pkl
    # 2) solver grid on CPU workers, per pair the median-rotation seed (the table protocol)
    python research/fullrange_sp/solver_sweep.py sweep --cache C.pkl --seeds 3 --out S.json \
        [--grid topk=300,600,1000 nsamp=3000,8000 proj_thresh=1.95,1.984,1.99]

Same pairs, line preparation and solver as baselines/eval_matchers_real.py (it is imported); only the solve_sim3
arguments vary.  The cache keeps the top-1000 scored correspondences per pair, so topk <= 1000.
"""
import argparse
import itertools
import json
import multiprocessing as mp
import os
import pickle
import sys
import time

import numpy as np

R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def forward(a):
    sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), d) for d in ('baselines',)]   # repo layout 2026-11-06
    import eval_matchers_real as E
    pairs = E._load_pairs_cap4000()
    if os.environ.get("CELLS"):   # substring match on the cell name, as in eval_matchers_real; filtered BEFORE merging
        pairs = [p for p in pairs if any(k in p["cell"] for k in os.environ["CELLS"].split(","))]
    pairs = E._attach(pairs, E.PROTOCOL)
    print(f"[{time.strftime('%T')}] {len(pairs)} pairs prepared", flush=True)
    keep = ("cell", "pid", "Pq", "Pr", "s", "Rg", "t", "t500")
    out = dict(pairs=[{k: p[k] for k in keep} for p in pairs], corr={})
    for spec in a.ckpt:
        tag, path = spec.split("=", 1)
        C = E.forward_all(path, pairs)
        out["corr"][tag] = [C[(p["cell"], p["pid"])] for p in pairs]
        print(f"[{time.strftime('%T')}] {tag} forward done", flush=True)
    pickle.dump(out, open(a.cache, "wb"), protocol=4)


_G = {}


def _init(cache, configs, seeds):
    _G["d"] = pickle.load(open(cache, "rb"))
    _G["cfg"], _G["seeds"] = configs, seeds


def _job(task):
    sys.path.insert(0, f"{R}/third_party/ScalePluckerNet")
    from registration import solve_sim3   # the C++ solver when built (else numpy); same samples, same pose
    tag, i = task
    p = _G["d"]["pairs"][i]
    q, r, sc, shp = _G["d"]["corr"][tag][i]
    P = np.zeros(shp)
    P[r, q] = sc
    res = []
    for cfg in _G["cfg"]:
        es = []
        for sd in range(_G["seeds"]):
            try:
                Rm, t, s = solve_sim3(p["Pq"], p["Pr"], P, seed=sd, **cfg)
                c = np.clip((np.trace(np.asarray(Rm).T @ p["Rg"]) - 1) / 2, -1, 1)
                es.append((float(np.degrees(np.arccos(c))), abs(float(s) / p["s"] - 1) * 100,
                           float(np.linalg.norm(np.asarray(t).reshape(3) - p["t"]))))
            except Exception:
                es.append((180.0, 1e9, 1e9))
        A = np.array(es)
        res.append(A[np.argsort(A[:, 0], kind="stable")[len(A) // 2]].tolist())
    return tag, i, res


def sweep(a):
    if a.configs:   # explicit list, e.g. topk=300,nsamp=3000,proj_thresh=1.984 topk=600,nsamp=8000,proj_thresh=1.99
        conv = lambda x: float(x) if "." in x else int(x)
        configs = [{k: conv(v) for k, v in (kv.split("=") for kv in c.split(","))} for c in a.configs]
    grid = {}
    for g in ([] if a.configs else a.grid):
        k, v = g.split("=")
        grid[k] = [float(x) if "." in x else int(x) for x in v.split(",")]
    if not a.configs:
        configs = [dict(zip(grid, vals)) for vals in itertools.product(*grid.values())]
    d = pickle.load(open(a.cache, "rb"))
    tags, n = list(d["corr"]), len(d["pairs"])
    meta = [(p["cell"], p["pid"], bool(p["t500"])) for p in d["pairs"]]
    del d
    tasks = [(t, i) for t in tags for i in range(n)]
    print(f"[{time.strftime('%T')}] {len(configs)} configs x {a.seeds} seeds x {len(tasks)} (model, pair)", flush=True)
    out = {t: np.zeros((len(configs), n, 3)) for t in tags}
    ctx = mp.get_context("spawn")
    t0 = time.time()
    with ctx.Pool(a.procs, initializer=_init, initargs=(a.cache, configs, a.seeds)) as pool:
        for k, (tag, i, res) in enumerate(pool.imap_unordered(_job, tasks, chunksize=4)):
            out[tag][:, i] = res
            if (k + 1) % 500 == 0:
                print(f"[{time.strftime('%T')}] {k + 1}/{len(tasks)}  {time.time() - t0:.0f}s", flush=True)
    json.dump(dict(when=time.strftime("%F %T"), seeds=a.seeds, configs=configs, pairs=meta,
                   errors={t: out[t].tolist() for t in tags}), open(a.out, "w"))
    print(f"[{time.strftime('%T')}] wrote {a.out}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("forward")
    f.add_argument("--ckpt", action="append", required=True)
    f.add_argument("--cache", required=True)
    s = sub.add_parser("sweep")
    s.add_argument("--cache", required=True)
    s.add_argument("--seeds", type=int, default=3)
    s.add_argument("--procs", type=int, default=12)
    s.add_argument("--out", required=True)
    s.add_argument("--configs", nargs="+")
    s.add_argument("--grid", nargs="+", default=["topk=300,600,1000", "nsamp=3000,8000", "proj_thresh=1.95,1.984,1.99"])
    a = ap.parse_args()
    forward(a) if a.cmd == "forward" else sweep(a)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
