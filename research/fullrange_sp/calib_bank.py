#!/usr/bin/env python3
"""fsp14 calibration by MATCHING (2026-11-23, Ruey: "generate a synthetic dataset that mimics the distribution of our three
cells"): fit an empirical factor bank so synthetic pairs reproduce the cells' structural statistics.

    python research/fullrange_sp/calib_bank.py bank   --real R.pkl --pool P.pkl --out bank.npz [--k 5]
    python research/fullrange_sp/calib_bank.py report --real R.pkl S.pkl [S2.pkl ...]

R.pkl / P.pkl / S.pkl = calib_synth.py outputs (real: CALIB_Q3200=1; pool: --gen fsp14pool; S: --gen fsp14).  Real space /
Spires pairs pass the evaluator's per-query-map gate (MAP_GATE 0.3, test_data/query_map_quality.json).  Each real pair takes
its K nearest pool pairs in the standardised statistic space; the bank = those pairs' factor vectors (+ scene kind, flat flag),
weighted per cell group (ScanNet++ 0.5 / space 0.35 / Spires 0.15), each real pair sharing its group's weight equally.
"""
import argparse
import json
import os
import pickle

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
GATE = 0.3
SPIRES_GATE = float(os.environ.get("SPIRES_MAP_GATE", "0.3"))   # fsp15 (2026-11-27): 0.05 = the shipped Spires gate
GROUP_W = {"ScanNet++": 0.5, "space": 0.35, "spires": 0.15}
FEATS = ["l_nq", "l_nr", "l_lab", "r_in", "q_in", "l_lr", "q_flat", "q_ctr_off", "q_off", "align_off", "coh_off"]
SHOW = ["n_q", "n_r", "labels", "r_in", "q_in", "len_ratio", "q_flat", "q_ctr_off", "q_off", "align_off", "coh_off"]


def frame(f):
    d = pd.DataFrame(pickle.load(open(f, "rb")))
    d["grp"] = d.cell.str.replace(r"^space_.*", "space", regex=True).str.replace(r"^spires_.*", "spires", regex=True)
    d["l_nq"], d["l_nr"], d["l_lab"] = np.log(d.n_q), np.log(d.n_r), np.log1p(d.labels)
    d["l_lr"] = np.log(d.len_ratio.clip(1e-3))
    return d


def real(f):
    d = frame(f)
    q = json.load(open(f"{R}/test_data/query_map_quality.json"))
    def ok(r):
        if r.cell.startswith("space"):
            return q["space"]["__".join(r.pid.split("__")[:2])] >= GATE
        if r.cell.startswith("spires"):
            return q["spires"][r.pid] >= SPIRES_GATE
        return True
    return d[d.apply(ok, axis=1)].reset_index(drop=True)


def bank(a):
    re = real(a.real)
    po = pd.concat([frame(f) for f in a.pool.split(',')], ignore_index=True)
    mu, sd = re[FEATS].median(), re[FEATS].std() + 1e-9
    Z = lambda d: ((d[FEATS] - mu) / sd).fillna(0.0).to_numpy()   # NaN (too little clutter to measure) -> the median
    _, nn = cKDTree(Z(po)).query(Z(re), a.k)
    fcols = sorted(c[2:] for c in po.columns if c.startswith("f_") and c[2:] in FACTORS)
    w = np.zeros(len(po))
    for g, gw in GROUP_W.items():
        rows = np.nonzero((re.grp == g).to_numpy())[0]
        for i in rows:
            w[nn[i]] += gw / len(rows) / a.k
    use = np.nonzero(w > 0)[0]
    F = po.loc[use, [f"f_{c}" for c in fcols]].to_numpy(np.float64)
    np.savez(a.out, F=F, cols=np.array(fcols), kind=po.loc[use, "f_scene"].to_numpy().astype(int),
             flat=po.loc[use, "f_flat"].to_numpy().astype(int), w=w[use], pool_idx=use)
    print(f"real pairs {len(re)} ({re.grp.value_counts().to_dict()}), pool {len(po)}, bank entries {len(use)} "
          f"(effective {1 / (w[use] / w[use].sum()).__pow__(2).sum():.0f})")
    dist = np.linalg.norm(Z(po)[nn[:, 0]] - Z(re), axis=1)
    print("nearest-pool distance per group (median, p90):",
          {g: (round(float(np.median(dist[re.grp == g])), 2), round(float(np.percentile(dist[re.grp == g], 90)), 2))
           for g in GROUP_W})
    kind = po.loc[use, "f_scene"].to_numpy()
    print("bank scene kind share (prim/city/room):", [round(float(w[use][kind == k].sum() / w[use].sum()), 3) for k in (0, 1, 2)],
          "flat share:", round(float((w[use] * po.loc[use, "f_flat"].to_numpy()).sum() / w[use].sum()), 3))
    for g in GROUP_W:
        rows = np.nonzero((re.grp == g).to_numpy())[0]
        sub = po.loc[nn[rows].ravel()]
        print(f"\n-- {g}: factors of matched pool pairs, p10 / p50 / p90 (pool p50)")
        for c in fcols:
            x = sub[f"f_{c}"]
            print(f"  {c:12s} {x.quantile(.1):9.3g} {x.median():9.3g} {x.quantile(.9):9.3g}   ({po[f'f_{c}'].median():.3g})")


def report(a):
    re = real(a.real)
    ds = [re] + [frame(f) for f in a.files]
    for q in (10, 50, 90):
        print(f"\n-- p{q}")
        rows = []
        for g in GROUP_W:
            rows.append(re[re.grp == g][SHOW].quantile(q / 100).rename(f"real {g}"))
        for f, d in zip(a.files, ds[1:]):
            rows.append(d[SHOW].quantile(q / 100).rename(os.path.basename(f)))
            if "f_bank" in d and "f_scene" in d:
                pass
        print(pd.DataFrame(rows).round(3).to_string())
    # real mixture (group weights) vs synthetic, per statistic: share of the synthetic pairs below the real median
    print("\n-- real mixture median vs synthetic median")
    for f, d in zip(a.files, ds[1:]):
        wr = re.grp.map(lambda g: GROUP_W[g] / (re.grp == g).sum())
        out = {}
        for c in SHOW:
            x = re[c].to_numpy(); ok = np.isfinite(x)
            o = np.argsort(x[ok]); cw = np.cumsum(wr.to_numpy()[ok][o]); cw /= cw[-1]
            out[c] = (round(float(x[ok][o][np.searchsorted(cw, 0.5)]), 3), round(float(d[c].median()), 3))
        print(os.path.basename(f), out)


FACTORS = None


def main():
    global FACTORS
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["bank", "report"])
    ap.add_argument("files", nargs="*")
    ap.add_argument("--real", required=True)
    ap.add_argument("--pool")
    ap.add_argument("--out")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--group", help="fsp16: fit the bank to ONE cell group (ScanNet++ / space / spires) only")
    a = ap.parse_args()
    if a.group:
        GROUP_W.clear(); GROUP_W[a.group] = 1.0
    import sys
    sys.path.insert(0, f"{R}/third_party/ScalePluckerNet")
    import synthetic_gen as M
    FACTORS = set(M.FSP14_POOL["factors"])
    bank(a) if a.cmd == "bank" else report(a)


if __name__ == "__main__":
    main()
