"""Does prim_gen produce maps whose statistics sit inside the real cells' ranges?

    python research/primitives/validate_gen.py [--n 300]

Generates --n pairs with third_party/ScalePluckerNet/prim_gen.py (segment mode, NOPOSE)
and runs on them the SAME measurements as on the real cells:
  * range/noise  (research/primitives/range_noise.py pair_stats; noise from the GT pairs
                  under the same loose gate, perp = 0.03 of extent ~ the real cells' gate)
  * structure    (the census, research/primitives/prim_census.py analyse: Manhattan / plane / parallel
                  array / grid / corner / clutter line fractions, Q and L separately)
Prints real p10-p90 per domain next to synthetic p10/p50/p90 and flags synthetic
medians outside the pooled real p10-p90.  Writes evaluation/primitive_stats/validate_gen.json.
"""
import argparse
import json
import os
import pickle
import sys
from multiprocessing import Pool

import numpy as np

R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, f"{R}/third_party/ScalePluckerNet")
sys.path.append(f"{R}/attic/generators_2026-10-23")   # pre-fsp5 generators (moved out of the submodule 2026-10-23)

GROUP = lambda c: "indoor" if c == "scannetpp" else ("outdoor" if c.startswith("spires") else
                                                      ("space" if c.startswith("space") else c))
LABS = ["man", "plane", "array", "grid", "corner", "clutter"]


def gen(seed):
    import prim_gen as g
    np.random.seed(seed)
    p = g.generate_pair_prim(return_segs=True)
    # partner gate = the real domain's gate as a fraction of extent (real perp / median E):
    # indoor 0.15 m / 4.0 m, outdoor 0.25 m / 77 m, space 0.15 m / 4.3 m.  A fixed 0.03 was ~10x
    # too loose outdoors and matched wrong neighbours at outdoor line spacing.
    perp = {"indoor": 0.038, "outdoor": 0.0032, "space": 0.035}.get(p["domain"], 0.03)
    return dict(cell=f"syn_{p['domain']}", pid=str(seed), Q=p["Q"], L=p["L"], qi=p["pairs"][:, 1], ri=p["pairs"][:, 0],
                s_gt=1.0, perp=perp)


def census(item):
    import prim_census as ps
    out = {"group": GROUP(item["cell"])}
    for tag, S in (("Q", item["Q"]), ("L", item["L"])):
        r = ps.analyse(np.asarray(S, float), tag)
        out[tag] = {k: float(np.mean(v)) for k, v in r["labels"].items() if k in LABS}
    return out


def ranges(item):
    import range_noise as rn
    st = rn.pair_stats(item, np.random.default_rng(0))
    st["group"] = GROUP(item["cell"])
    return st


def pct(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return np.percentile(v, [10, 50, 90]) if len(v) else np.array([np.nan] * 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--procs", type=int, default=10)
    a = ap.parse_args()
    real = pickle.load(open(f"{R}/evaluation/primitive_stats/cells.pkl", "rb"))
    with Pool(a.procs) as pool:
        synth = pool.map(gen, range(10_000, 10_000 + a.n))
        items = real + synth
        cen = pool.map(census, items, chunksize=4)
        rng_ = pool.map(ranges, items, chunksize=4)
    real_g = ["indoor", "outdoor", "space"]
    syn_g = sorted({GROUP(i["cell"]) for i in synth})
    groups = real_g + syn_g
    table, flags = {}, []
    keys = ["ratio", "len_q", "len_r", "spacing", "f_q", "f_r", "locality", "frags"]
    for k in keys + ["dir_err", "off_rel", "len_ratio"]:
        table[k] = {}
        for g in groups:
            rows = [r for r in rng_ if r["group"] == g]
            vals = np.concatenate([r[k] for r in rows if len(r[k])]) if k in ("dir_err", "off_rel", "len_ratio") \
                else [r[k] for r in rows]
            table[k][g] = pct(vals).round(4).tolist()
    for side in ("Q", "L"):
        for lab in LABS:
            k = f"{side}_{lab}"
            table[k] = {g: pct([c[side][lab] for c in cen if c["group"] == g]).round(3).tolist() for g in groups}
    # each synthetic domain against ITS OWN real domain (syn_indoor vs indoor, ...); a pooled
    # generator ("syn_pooled") is checked against the pooled envelope, as for synthetic_prim1
    for k, row in table.items():
        for sg in syn_g:
            d = sg[4:]
            lo, hi = ((row[d][0], row[d][2]) if d in real_g else
                      (min(row[g][0] for g in real_g), max(row[g][2] for g in real_g)))
            med = row[sg][1]
            if not (lo <= med <= hi):
                flags.append(f"{sg} {k}: median {med} outside {d if d in real_g else 'pooled'} p10-p90 [{lo}, {hi}]")
    json.dump(dict(n_synth=a.n, table=table, flags=flags), open(f"{R}/evaluation/primitive_stats/validate_gen.json", "w"), indent=1)
    print(f"{'stat':12s} " + " ".join(f"{g:>24s}" for g in groups))
    for k, row in table.items():
        print(f"{k:12s} " + " ".join(f"{str(row[g]):>24s}" for g in groups))
    print("\nFLAGS:" if flags else "\nevery synthetic domain's medians inside its own real domain's p10-p90")
    for f in flags:
        print("  " + f)


if __name__ == "__main__":
    main()
