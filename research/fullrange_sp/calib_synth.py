#!/usr/bin/env python3
"""Structural statistics of real pairs (ScanNet++, space, Spires; query mapped by GT) and of a synthetic generator's
pairs, on one yardstick -- the calibration check for a new synthetic dataset (fsp9, 2026-11-03).

    python research/fullrange_sp/calib_synth.py real  --out R.pkl
    python research/fullrange_sp/calib_synth.py synth --gen fsp10 --n 400 --out S.pkl [--procs 12]
    python research/fullrange_sp/calib_synth.py report R.pkl S8.pkl S9.pkl

Statistics after the 4000 (real) / generator (synthetic) cap; the metrics come from the v114 failure inspection
(evaluation/v114_failure_inspect/): label count and density, query size, length ratio, query flatness, off-centre
queries, off-reference query lines (share, axis alignment, local coherence).
"""
import argparse
import glob
import multiprocessing as mp
import os
import pickle
import sys
import zlib

import numpy as np
from scipy.spatial import cKDTree

R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SPN = f"{R}/third_party/ScalePluckerNet"
# the CURRENT cells (2026-11-05): ScanNet++ rendered-mesh reference, Spires v1m reference with quarter-cropped submaps;
# CALIB_OLD=1 gives the cells fsp9 was calibrated on (crease ScanNet++, raw Spires TLS).
OLD = os.environ.get("CALIB_OLD") == "1"
CELLS = {"ScanNet++": f"{R}/evaluation/pairs_gt/scannetpp" + ("" if OLD else "_render")}
for c in ("cad", "flash_same", "flash_cross"):
    CELLS[f"space_{c}"] = f"{R}/test_data/space/pairs_best_cap4000_all/{c}"
for c in ("spires_submap", "spires_full"):
    CELLS[c] = f"{R}/test_data/spires/" + ("pairs_best_cap4000_all" if OLD else "pairs_v1m_q30") + f"/{c}"
# CALIB_Q3200=1: the q3200 cells (2026-11-07; queries split by time to <= 3200, Spires corridor reference, submaps only), cap 3200.
# CALIB_SCANNET overrides the ScanNet++ pair directory (e.g. while scannetpp_render_q3200 is being built).
Q3200 = os.environ.get("CALIB_Q3200") == "1"
CAP = 3200 if Q3200 else 4000
if Q3200:
    CELLS["ScanNet++"] = os.environ.get("CALIB_SCANNET", f"{R}/evaluation/pairs_gt/scannetpp_render_q3200")
    CELLS["spires_submap"] = os.environ.get("CALIB_SPIRES", f"{R}/test_data/spires/pairs_q3200/spires_submap")
    CELLS.pop("spires_full")


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def cap_idx(n, key, cap=None):
    cap = CAP if cap is None else cap
    return np.arange(n) if n <= cap else np.sort(np.random.default_rng(zlib.crc32(key.encode())).choice(n, cap, replace=False))


def axes3(d):
    d = unit(d); M = np.abs(d @ d.T) > np.cos(np.radians(10)); left = np.ones(len(d), bool); A = []
    for _ in range(3):
        c = (M & left[None]).sum(1) * left; k = int(np.argmax(c)); A.append(d[k]); left &= ~M[k]
    return np.array(A)


def stats(q1, q2, r1, r2, gq, gr):
    mq, mr = (q1 + q2) / 2, (r1 + r2) / 2
    c = np.median(mr, 0); ext = np.percentile(np.linalg.norm(mr - c, axis=1), 90) + 1e-9
    Lq, Lr = np.linalg.norm(q2 - q1, axis=1), np.linalg.norm(r2 - r1, axis=1)
    dmin, _ = cKDTree(mr).query(mq)
    cq = np.median(mq, 0)
    sv = np.linalg.svd(mq - mq.mean(0), compute_uv=False)
    o = dict(n_q=len(q1), n_r=len(r1), labels=len(gq),
             len_ratio=float(np.median(Lq) / np.median(Lr)),
             q_in=len(set(gq.tolist())) / len(q1), r_in=len(set(gr.tolist())) / len(r1),
             q_flat=float(sv[2] / max(sv[0], 1e-12)), q_ctr_off=float(np.linalg.norm(cq - c) / ext),
             q_ext=float(np.percentile(np.linalg.norm(mq - cq, axis=1), 90) / ext))
    off = dmin > 0.1 * ext
    o["q_off"] = float(off.mean())
    sel = np.random.default_rng(0).choice(len(r1), min(len(r1), 1500), replace=False)
    A = axes3((r2 - r1)[sel]); dq = unit(q2 - q1)
    al = (np.abs(dq @ A.T) > np.cos(np.radians(10))).any(1)
    o["align_off"] = float(al[off].mean()) if off.sum() >= 10 else np.nan
    if off.sum() >= 12:
        m, d = mq[off], dq[off]; _, idx = cKDTree(m).query(m, 9)
        o["coh_off"] = float(((np.abs((d[idx[:, 1:]] * d[:, None]).sum(-1)) > np.cos(np.radians(5))).sum(1) >= 2).mean())
    else:
        o["coh_off"] = np.nan
    if len(gq):
        o["len_ratio_lab"] = float(np.median(Lq[gq]) / np.median(Lr[gr]))
    return o


def _real_one(task):
    cell, f = task
    g = np.load(f)
    if not bool(g["usable"]):
        return None
    pid = os.path.basename(f)[:-4]
    qi_c, ri_c = cap_idx(len(g["q1"]), f"{pid}|q"), cap_idx(len(g["r1"]), f"{pid}|r")
    mq = -np.ones(len(g["q1"]), int); mq[qi_c] = np.arange(len(qi_c))
    mr = -np.ones(len(g["r1"]), int); mr[ri_c] = np.arange(len(ri_c))
    gq, gr = mq[g["qi"]], mr[g["ri"]]; k = (gq >= 0) & (gr >= 0)
    s, Rg, t = float(g["s_gt"]), np.asarray(g["R_gt"]), np.asarray(g["t_gt"]).reshape(3)
    q1 = s * g["q1"][qi_c].astype(float) @ Rg.T + t; q2 = s * g["q2"][qi_c].astype(float) @ Rg.T + t
    if len(q1) < 3:
        return None
    o = stats(q1, q2, g["r1"][ri_c].astype(float), g["r2"][ri_c].astype(float), gq[k], gr[k])
    o.update(cell=cell, pid=pid)
    return o


def _syn_one(args):
    gen, seed = args
    sys.path.insert(0, SPN)
    import synthetic_gen as M
    M._plucker = lambda S: np.concatenate([S[:, 0], S[:, 1]], 1).astype(np.float32)   # keep endpoints
    np.random.seed(seed)
    pair, ok = M.GENERATORS[gen]["pair"], M.GENERATORS[gen]["ok"]
    while True:
        try:
            pr, info = pair()
        except (ValueError, IndexError, np.linalg.LinAlgError):
            continue
        if ok(pr):
            break
    q, r, m = pr["plucker2"].astype(float), pr["plucker1"].astype(float), pr["matches"]
    o = stats(q[:, :3], q[:, 3:], r[:, :3], r[:, 3:], m[1], m[0])
    o.update(cell=gen, pid=str(seed), **{f"f_{k}": v for k, v in info.items()})
    return o


def report(files):
    import pandas as pd
    d = pd.concat([pd.DataFrame(pickle.load(open(f, "rb"))) for f in files])
    d["grp"] = d.cell.str.replace(r"^space_.*", "space", regex=True).str.replace(r"^spires_.*", "spires", regex=True)
    d["sliver"] = (d.r_in < 0.02) & (d.labels.between(5, 30))
    d["frag"] = d.len_ratio < 0.5
    d["flatq"] = d.q_flat < 0.3
    d["smallq"] = d.n_q < 150
    d["fewlab"] = d.labels < 30
    cols = ["n_q", "n_r", "labels", "r_in", "q_in", "len_ratio", "len_ratio_lab", "q_flat", "q_ctr_off", "q_off",
            "align_off", "coh_off"]
    pd.set_option("display.width", 250)
    for q in (10, 50, 90):
        print(f"\n-- p{q}")
        print(d.groupby("grp")[cols].quantile(q / 100).round(3).to_string())
    print("\n-- share of pairs in each regime")
    print(d.groupby("grp")[["fewlab", "sliver", "smallq", "frag", "flatq"]].mean().round(3).assign(
        n=d.groupby("grp").size()).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["real", "synth", "report"])
    ap.add_argument("files", nargs="*")
    ap.add_argument("--out")
    ap.add_argument("--gen", default="fsp10", help="synthetic_gen generator: fsp8 / fsp9 / fsp10 / fsp11 / fsp12")
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--procs", type=int, default=12)
    a = ap.parse_args()
    if a.cmd == "report":
        return report(a.files)
    if a.cmd == "real":
        tasks = [(c, f) for c, d in CELLS.items() for f in sorted(glob.glob(f"{d}/*.npz"))]
        fn = _real_one
    else:
        tasks = [(a.gen, 1000 + i) for i in range(a.n)]
        fn = _syn_one
    with mp.get_context("spawn").Pool(a.procs) as pool:
        rows = [r for r in pool.imap_unordered(fn, tasks, chunksize=4) if r is not None]
    pickle.dump(rows, open(a.out, "wb"))
    print(len(rows), "rows ->", a.out)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
