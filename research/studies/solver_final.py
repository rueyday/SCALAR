#!/usr/bin/env python3
"""Solver finalisation at the 10% GT oracle (Ruey 2026-12-16: "finalize our solver, going forward, target 10% correspondence",
"do it for all three real cells", "run it with python first").  NUMPY solvers only.
Correspondences = scoring_ablation.corr with INLIER 0.10 (every GT correspondence of the capped maps + random wrong ones to
10%), settled cells (ScanNet++ crease q3200 1129, Spires pr6k32 gate 0.05, space seg+ICP), cell thresholds ScanNet++ 1.97 /
Spires 1.987 / space 1.965, nsamp 3000, rank_min 1e-3, refit 1, 11 seeds, median-rotation seed per pair.
  famref   evaluation/solver_g24norm/sim3_solver_famref.py (family choice in the reference frame, no scale clamp; 2-line
           (t, s) in raw coordinates)
  tsref    lib/sim3_solver.py (= famref + the 2-line (t, s) solved in the reference frame)
    python solver_final.py run [--procs P]      python solver_final.py summary"""
import argparse, glob, importlib.util, json, os, sys, time
import numpy as np
from concurrent.futures import ProcessPoolExecutor
R0 = "/home/rueyday/scale-aware-cross-modal-registration"
sys.path.insert(0, f"{R0}/third_party/ScalePluckerNet"); sys.path.insert(0, f"{R0}/research/studies")
OUT = f"{R0}/evaluation/solver_final"
CELLS = {"scannetpp": ("pairs_crease_full", 3200, 1.97), "spires": ("spires_shipped", 4000, 1.987), "space": ("space_new", 4000, 1.965)}
ARMS = {"famref": f"{R0}/evaluation/solver_g24norm/sim3_solver_famref.py", "tsref": f"{R0}/third_party/ScalePluckerNet/lib/sim3_solver.py"}
SEEDS, NSAMP = 11, 3000
_MODS = {}


def mod(a):
    if a not in _MODS:
        spec = importlib.util.spec_from_file_location(f"solver_{a}", ARMS[a]); m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m); _MODS[a] = m
    return _MODS[a]


def rot_err(Ra, Rb):
    return float(np.degrees(np.arccos(np.clip((np.trace(np.asarray(Ra).T @ Rb) - 1) / 2, -1, 1))))


def one(job):
    f, cell = job
    pid = os.path.basename(f)[:-4]; fo = f"{OUT}/pairs/{cell}__{pid}.json"
    if os.path.exists(fo): return json.load(open(fo))
    import scoring_ablation as S
    S.INLIER = 0.10
    _, cap, thr = CELLS[cell]
    pid, ngt, d = S.corr(f, cap)
    res = dict(group=cell, pid=pid, gt=ngt, arms={}, ms={})
    if d is not None:
        for a in ARMS:
            E, T = [], []
            for sd in range(SEEDS):
                t0 = time.perf_counter()
                R, t, s = mod(a).solve_sim3(d["p_q"], d["p_r"], d["P"], topk=d["topk"], nsamp=NSAMP, proj_thresh=thr, seed=sd)
                T.append((time.perf_counter() - t0) * 1e3)
                E.append([rot_err(R, d["Rg"]), abs(float(s) / d["sg"] - 1) * 100])
            e = np.array(E); res["arms"][a] = e[np.argsort(e[:, 0], kind="stable")[len(e) // 2]].tolist()
            res["ms"][a] = float(np.mean(T))
    os.makedirs(os.path.dirname(fo), exist_ok=True); json.dump(res, open(fo, "w"))
    return res


def summary():
    from scipy.stats import binomtest
    Q = json.load(open(f"{R0}/test_data/query_map_quality.json"))["spires"]
    rows = [json.load(open(f)) for f in sorted(glob.glob(f"{OUT}/pairs/*.json"))]
    rows = [r for r in rows if r["arms"] and (r["group"] != "spires" or Q[r["pid"]] >= 0.05)]
    ok = lambda e: e[0] < 5 and e[1] < 10
    out = ["10% GT oracle, numpy, cell thresholds, nsamp 3000, 11 seeds, median seed; strict = rot < 5 and scale < 10%"]
    for g in ("scannetpp", "spires", "space", "ALL"):
        rs = [r for r in rows if g == "ALL" or r["group"] == g]
        if not rs: continue
        out.append(f"== {g} (n {len(rs)})   strict | rot<5 | med e_R | med e_s% (rot<5) | vs famref strict | ms/solve")
        for a in ARMS:
            x = [ok(r["arms"]["famref"]) for r in rs]; y = [ok(r["arms"][a]) for r in rs]
            up = sum(q and not p for p, q in zip(x, y)); dn = sum(p and not q for p, q in zip(x, y))
            es = [r["arms"][a][1] for r in rs if r["arms"][a][0] < 5]
            out.append(f"  {a:7s} {sum(y):5d} | {sum(r['arms'][a][0] < 5 for r in rs):5d} | {np.median([r['arms'][a][0] for r in rs]):6.2f} | "
                       f"{np.median(es) if es else float('nan'):5.2f} | +{up}/-{dn} p {binomtest(up, up + dn).pvalue if up + dn else 1:.3f} | "
                       f"{np.mean([r['ms'][a] for r in rs]):.0f}")
    print("\n".join(out)); open(f"{OUT}/summary.txt", "w").write("\n".join(out) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["run", "summary"])
    ap.add_argument("--procs", type=int, default=12); a = ap.parse_args()
    if a.mode == "summary": summary(); sys.exit()
    jobs = []
    for cell in CELLS:
        dd = CELLS[cell][0]
        fs = sorted(glob.glob(f"{R0}/evaluation/unified_ref/{dd}/*.npz")) or sorted(glob.glob(f"{R0}/evaluation/unified_ref/{dd}/*/*.npz"))
        jobs += [(f, cell) for f in fs]
    with ProcessPoolExecutor(a.procs) as ex:
        for i, _ in enumerate(ex.map(one, jobs, chunksize=1)):
            if i % 100 == 0: print(i, len(jobs), time.strftime("%H:%M:%S"), flush=True)
    summary()
