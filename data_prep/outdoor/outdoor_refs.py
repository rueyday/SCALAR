"""Outdoor (Oxford Spires) reference candidates side by side, for the matcher ranking (Ruey 2026-11-05: "a big reason we
went through all these trouble is to find good laser scan segmentation method for outdoor").

    python data_prep/outdoor/outdoor_refs.py refs                 # per walk: the 4 arms below (CPU, ~10 GB)
    python data_prep/outdoor/outdoor_refs.py oracle [--procs 3]   # GT oracle per pair and arm (merge_study.evaluate)
    python data_prep/outdoor/outdoor_refs.py report

Arms (walk-level TLS references; every pair of a walk shares one; query maps are never touched):
  v1   the current pair reference (pipeline.ref_tls), = the pair's r1/r2
  v2   data_prep/outdoor/ref_lines_v2 (thinned edge band, strongest-seed growing, twin suppression), ref_v2/v2/
  v1m  v1 + the stage-3 reference-only merge winner (merge_study: ang 10, tol 1%, gap 2% of extent, seed, median)
  v2m  v2 + the same merge
Read-only on test_data: references to evaluation/spires_ref_arms/<arm>/<seq>__tls.npz, oracle JSON to
evaluation/spires_ref_arms/oracle/<cell>/<pid>.json.
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np

R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SP = f"{R}/test_data/spires"
OUT = f"{R}/evaluation/spires_ref_arms"
CELLS = {c: f"{SP}/pairs_best_cap4000_all/spires_{c}" for c in ("submap", "full")}
ARMS = ("v1", "v2", "v1m", "v2m")
MERGE = dict(ang=10, tol=0.01, gap=0.02, link="seed", rep="median")


def usable_pairs():
    return [(c, f) for c, d in CELLS.items() for f in sorted(glob.glob(f"{d}/*.npz"))
            if bool(np.load(f.replace("/pairs_best_cap4000_all/", "/pairs_best_cap4000/"))["usable"])]


def walk_of(f):
    return os.path.basename(f)[:-4].split("__")[0]


def cmd_refs(a):
    from merge_study import Merger
    walks = {}
    for _, f in usable_pairs():
        walks.setdefault(walk_of(f), f)
    for seq, f in sorted(walks.items()):
        v2f = f"{SP}/ref_v2/v2/{seq}__tls.npz"           # the rejected v2 arm needs research/studies/outdoor/ref_lines_v2
        arms = [arm for arm in ARMS if os.path.exists(v2f) or not arm.startswith("v2")]   # output; reproducing needs v1m only
        if all(os.path.exists(f"{OUT}/{arm}/{seq}__tls.npz") for arm in arms):
            continue
        t0 = time.time()
        g = np.load(f)
        base = {"v1": np.hstack([g["r1"], g["r2"]]).astype(float)}
        if os.path.exists(v2f):
            base["v2"] = np.load(v2f)["lines"].astype(float)
        L = dict(base)
        for arm in base:
            A, B = Merger(base[arm][:, :3], base[arm][:, 3:], {"m": MERGE})(MERGE)
            L[arm + "m"] = np.hstack([A, B])
        for arm in arms:
            os.makedirs(f"{OUT}/{arm}", exist_ok=True)
            np.savez_compressed(f"{OUT}/{arm}/{seq}__tls.npz", lines=L[arm].astype(np.float32))
        print(seq, " ".join(f"{arm} {len(L[arm])}" for arm in arms), f"{time.time() - t0:.0f}s", flush=True)


def ref_lines(arm, f):
    return np.load(f"{OUT}/{arm}/{walk_of(f)}__tls.npz")["lines"].astype(float)


def one(task):
    from merge_study import evaluate
    c, f = task
    pid = os.path.basename(f)[:-4]
    path = f"{OUT}/oracle/{c}/{pid}.json"
    done = json.load(open(path)) if os.path.exists(path) else {}
    g = np.load(f)
    s, Rg, t, perp = float(g["s_gt"]), np.asarray(g["R_gt"]), np.asarray(g["t_gt"]).reshape(3), float(g["perp"])
    for arm in ARMS:
        if arm in done:
            continue
        L = ref_lines(arm, f)
        done[arm] = dict(evaluate(pid, g["q1"].astype(float), g["q2"].astype(float), L[:, :3], L[:, 3:], s, Rg, t, perp),
                         n_ref=int(len(L)))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        json.dump(done, open(path + ".tmp", "w")); os.replace(path + ".tmp", path)


def cmd_oracle(a):
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(a.procs) as ex:
        list(ex.map(one, usable_pairs()))
    cmd_report(a)


def cmd_report(a):
    def ok(r, k, strict=True):
        return bool(r.get(k)) and r[k][0] < 5 and (r[k][1] < 10 or not strict)
    for arm in ARMS:
        line, tot = f"{arm:4s}", 0
        for c in CELLS:
            rs = [json.load(open(p))[arm] for p in sorted(glob.glob(f"{OUT}/oracle/{c}/*.json"))]
            rs = [r for r in rs if r]
            st = sum(ok(r, k) for r in rs for k in ("shipped", "outdoor-tuned"))
            tot += st
            line += (f" | {c}: n {len(rs):2d} ref {np.median([r['n_ref'] for r in rs]):6.0f} "
                     f"GT {np.median([r['gt'] for r in rs]):4.0f} q_cov "
                     f"{np.median([r['gt_q_lines'] / r['n'][0] for r in rs]) * 100:4.1f}% strict {st:3d}")
        print(line + f" | strict total {tot} (shipped + outdoor-tuned)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["refs", "oracle", "report"])
    ap.add_argument("--procs", type=int, default=3)
    a = ap.parse_args()
    {"refs": cmd_refs, "oracle": cmd_oracle, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
