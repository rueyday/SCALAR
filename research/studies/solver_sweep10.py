#!/usr/bin/env python3
"""Solver parameter sweep for finalisation (Ruey 2026-12-16: "target 10% correspondence", "see which parameter have the best
performance without losing too much accuracy while having the best speed", "use the number of samples and top k").
C++ solver (the module at SWEEP_SO, default lib/), samples drawn with numpy exactly as registration.solve_sim3 does.
  oracle   10% GT oracle (scoring_ablation.corr, INLIER 0.10), settled cells (ScanNet++ crease q3200, Spires pr6k32 gate 0.05,
           space seg+ICP); one parameter at a time around base = cell threshold (ScanNet++ 1.97 / Spires 1.987 / space 1.965),
           nsamp 3000, rank_min 1e-3, refit 1:  thr<x> (same x on every cell), ns<n>, rk<x>, rf<n>
  real     real matcher top-1000 caches (evaluation/failure_<model>/fwd.pkl), topk x nsamp grid at the cell threshold, + the
           shipped cell preset ("preset")
11 seeds, median-rotation seed per pair; ms = mean C++ wall time per solve (measured under the sweep's own parallel load:
compare arms with each other, not with other timings).
    python solver_sweep10.py oracle|real [--model v156] [--procs P]      python solver_sweep10.py summary oracle|real [--model v156]"""
import argparse, glob, importlib.util, json, os, pickle, sys, time
import numpy as np
from concurrent.futures import ProcessPoolExecutor
R0 = "/home/rueyday/scale-aware-cross-modal-registration"
sys.path.insert(0, f"{R0}/third_party/ScalePluckerNet"); sys.path.insert(0, f"{R0}/research/studies")
SO = os.environ.get("SWEEP_SO", f"{R0}/third_party/ScalePluckerNet/lib/_sim3_solver_cpp.cpython-311-x86_64-linux-gnu.so")
BASE = f"{R0}/evaluation/solver_sweep10"
CELLS = {"scannetpp": ("pairs_crease_full", 3200, 1.97), "spires": ("spires_shipped", 4000, 1.987), "space": ("space_new", 4000, 1.965)}
THR = {"scannetpp": 1.97, "spires": 1.987, "space": 1.965}
GROUP = lambda cell: "scannetpp" if cell in ("ScanNet++", "scannetpp") else "spires" if cell.startswith("spires") else "space"
SEEDS = 11
O_ARMS = (["base"] + [f"thr{x:g}" for x in (1.95, 1.96, 1.965, 1.97, 1.975, 1.98, 1.985, 1.987, 1.99, 1.995, 1.998)]
          + [f"ns{n}" for n in (250, 500, 1000, 2000, 5000, 8000, 16000)]
          + [f"rk{x:g}" for x in (0, 1e-4, 3e-4, 3e-3, 1e-2, 3e-2)] + [f"rf{n}" for n in (0, 2, 3)])
TOPK, NSAMP = (100, 200, 300, 600, 1000), (500, 1000, 2000, 3000, 8000, 16000)
R_ARMS = ["preset"] + [f"k{k}_ns{n}" for k in TOPK for n in NSAMP]
# confirm (2026-12-16): combined shared settings picked from the one-at-a-time sweeps; name -> (topk, nsamp, thr; None = cell)
C_ARMS = {"preset": None, "k600_ns2000_cell": (600, 2000, None), "k600_ns2000_t1965": (600, 2000, 1.965),
          "k600_ns2000_t196": (600, 2000, 1.96), "k600_ns3000_t1965": (600, 3000, 1.965), "k1000_ns2000_t1965": (1000, 2000, 1.965),
          "k1000_ns3000_t1965": (1000, 3000, 1.965)}
if os.environ.get("SWEEP_CONFIRM"):
    O_ARMS = ["base", "ns2000_t1965", "ns2000_t196", "ns3000_t1965", "ns2000_cell"]
    R_ARMS = list(C_ARMS)
    BASE = f"{R0}/evaluation/solver_sweep10/confirm"
_M = None


def cpp():
    global _M
    if _M is None:
        spec = importlib.util.spec_from_file_location("_sim3_solver_cpp", SO); _M = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_M)
    return _M


def solve(p_q, p_r, P, topk, nsamp, thr, rank_min, refit, seed):
    k = min(topk, P.size)
    T = np.random.default_rng(seed).integers(0, k, (nsamp, 2))
    t0 = time.perf_counter()
    R, t, s = cpp().solve_sim3(p_q, p_r, P, topk=topk, proj_thresh=thr, rank_min=rank_min, refit_iters=refit, samples=T)
    return np.asarray(R), float(s), (time.perf_counter() - t0) * 1e3


def med_seed(E):
    e = np.array(E); return e[np.argsort(e[:, 0], kind="stable")[len(e) // 2]].tolist()


def rot_err(Ra, Rb):
    return float(np.degrees(np.arccos(np.clip((np.trace(np.asarray(Ra).T @ Rb) - 1) / 2, -1, 1))))


def o_params(a, g):
    kw = dict(nsamp=3000, thr=THR[g], rank_min=1e-3, refit=1)
    if a.startswith("ns") and "_" in a:
        n, t = a[2:].split("_"); kw["nsamp"] = int(n)
        if t != "cell": kw["thr"] = float("1." + t[2:])
        return kw
    if a.startswith("thr"): kw["thr"] = float(a[3:])
    elif a.startswith("ns"): kw["nsamp"] = int(a[2:])
    elif a.startswith("rk"): kw["rank_min"] = float(a[2:])
    elif a.startswith("rf"): kw["refit"] = int(a[2:])
    return kw


def o_one(job):
    f, g = job
    pid = os.path.basename(f)[:-4]; fo = f"{BASE}/oracle/{g}__{pid}.json"
    if os.path.exists(fo): return
    import scoring_ablation as S
    S.INLIER = 0.10
    pid, ngt, d = S.corr(f, CELLS[g][1])
    res = dict(group=g, pid=pid, gt=ngt, k=0 if d is None else int(d["topk"]), arms={}, ms={})
    if d is not None:
        for a in O_ARMS:
            kw = o_params(a, g); E, T = [], []
            for sd in range(SEEDS):
                R, s, ms = solve(d["p_q"], d["p_r"], d["P"], d["topk"], kw["nsamp"], kw["thr"], kw["rank_min"], kw["refit"], sd)
                E.append([rot_err(R, d["Rg"]), abs(s / d["sg"] - 1) * 100]); T.append(ms)
            res["arms"][a] = med_seed(E); res["ms"][a] = float(np.mean(T))
    os.makedirs(os.path.dirname(fo), exist_ok=True); json.dump(res, open(fo, "w"))


_PAIRS = None


def r_one(job):
    i, model = job
    global _PAIRS
    if _PAIRS is None: _PAIRS = pickle.load(open(f"{R0}/evaluation/failure_{model}/fwd.pkl", "rb"))
    p = _PAIRS[i]; g = GROUP(p["cell"])
    fo = f"{BASE}/real_{model}/{p['cell']}__{p['pid']}.json"
    if os.path.exists(fo): return
    q, r, sc, shp = p["fwd"]; P = np.zeros(shp); P[r, q] = sc
    res = dict(group=g, cell=p["cell"], pid=p["pid"], arms={}, ms={})
    for a in R_ARMS:
        if a == "preset": kw = p["kw"]; tk, ns, thr = kw["topk"], kw["nsamp"], kw["proj_thresh"]
        elif a in C_ARMS: tk, ns, thr = C_ARMS[a]; thr = THR[g] if thr is None else thr
        else: tk, ns = map(int, a[1:].split("_ns")); thr = THR[g]
        E, T = [], []
        for sd in range(SEEDS):
            R, s, ms = solve(p["Pq"], p["Pr"], P, tk, ns, thr, 1e-3, 1, sd)
            E.append([rot_err(R, p["Rg"]), abs(s / p["s"] - 1) * 100]); T.append(ms)
        res["arms"][a] = med_seed(E); res["ms"][a] = float(np.mean(T))
    os.makedirs(os.path.dirname(fo), exist_ok=True); json.dump(res, open(fo, "w"))


def summary(mode, model):
    from scipy.stats import binomtest
    d = f"{BASE}/oracle" if mode == "oracle" else f"{BASE}/real_{model}"
    rows = [json.load(open(f)) for f in sorted(glob.glob(f"{d}/*.json"))]
    if mode == "oracle":
        Q = json.load(open(f"{R0}/test_data/query_map_quality.json"))["spires"]
        rows = [r for r in rows if r["arms"] and (r["group"] != "spires" or Q[r["pid"]] >= 0.05)]
    arms = O_ARMS if mode == "oracle" else R_ARMS
    ok = lambda e: e[0] < 5 and e[1] < 10
    ref = "base" if mode == "oracle" else "preset"
    out = [f"{mode}{'' if mode == 'oracle' else ' ' + model}: strict | rot<5 | vs {ref} strict (paired sign test) | mean ms/solve "
           f"(C++, under parallel load)"]
    for g in ("scannetpp", "spires", "space", "ALL"):
        rs = [r for r in rows if g == "ALL" or r["group"] == g]
        if not rs: continue
        out.append(f"== {g} (n {len(rs)})")
        for a in arms:
            x = [ok(r["arms"][ref]) for r in rs]; y = [ok(r["arms"][a]) for r in rs]
            up = sum(q and not p for p, q in zip(x, y)); dn = sum(p and not q for p, q in zip(x, y))
            out.append(f"  {a:12s} {sum(y):5d} | {sum(r['arms'][a][0] < 5 for r in rs):5d} | +{up}/-{dn} p "
                       f"{binomtest(up, up + dn).pvalue if up + dn else 1:.3f} | {np.mean([r['ms'][a] for r in rs]):7.2f}")
    os.makedirs(BASE, exist_ok=True)
    fn = f"{BASE}/summary_{mode}{'' if mode == 'oracle' else '_' + model}.txt"
    print("\n".join(out)); open(fn, "w").write("\n".join(out) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["oracle", "real", "summary"])
    ap.add_argument("what", nargs="?", default="oracle"); ap.add_argument("--model", default="v156")
    ap.add_argument("--procs", type=int, default=14); a = ap.parse_args()
    if a.mode == "summary": summary(a.what, a.model); sys.exit()
    if a.mode == "oracle":
        jobs = []
        for g, (dd, _, _) in CELLS.items():
            fs = sorted(glob.glob(f"{R0}/evaluation/unified_ref/{dd}/*.npz")) or sorted(glob.glob(f"{R0}/evaluation/unified_ref/{dd}/*/*.npz"))
            jobs += [(f, g) for f in fs]
        fn = o_one
    else:
        n = len(pickle.load(open(f"{R0}/evaluation/failure_{a.model}/fwd.pkl", "rb"))); jobs = [(i, a.model) for i in range(n)]; fn = r_one
    with ProcessPoolExecutor(a.procs) as ex:
        for i, _ in enumerate(ex.map(fn, jobs, chunksize=4)):
            if i % 100 == 0: print(i, len(jobs), time.strftime("%H:%M:%S"), flush=True)
    summary(a.mode, a.model)
