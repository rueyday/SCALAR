#!/usr/bin/env python3
"""Scale-degeneracy gate on the 2-line samples, 15% GT oracle (oracle15 correspondences), shipped C2 C++ solver.
A 2-line sample cannot fix the scale when its lines (nearly) intersect: the (t, s) system A x = m_r, A = [-[v]x | R m_q] (6x4),
loses rank. sigma(A) does not depend on R or the line signs (orthogonal factors), so it is a property of the two QUERY lines:
sigma([-[dq1]x  mq1; -[dq2]x  mq2]) -- a pre-gate computed before any solve.
Arms (all draw from ONE sample stream per seed, rng(seed).integers(0, k, (6 * nsamp, 2)) -- prefix = the shipped draw -- and keep
the first M samples that pass the shipped skew gate + the arm's gate, M = what the shipped solver keeps from nsamp draws: equal
hypothesis budget):
  base            no extra gate (= the shipped solver; checked)
  rel<f>          sigma_min / sigma_max >= f  (relative rank tolerance, Ruey's version; frame-dependent, see degeneracy_sigma.py)
  drop<q>         per solve, among skew-passing samples drop the lowest q% by sigma_min (rank within the solve; frame-free)
  href<cm>        common-perpendicular distance of the two REFERENCE lines >= cm (metric reference; frame-free)
Cells at their oracle threshold (ScanNet++ / space 1.984, Spires 1.9995), nsamp 3000, 11 seeds, median-rotation seed.
    python scale_gate.py run [--procs P] [--cells ...]      python scale_gate.py summary"""
import argparse, glob, json, os, sys
import numpy as np
from concurrent.futures import ProcessPoolExecutor
R0 = "/home/rueyday/scale-aware-cross-modal-registration"
sys.path.insert(0, f"{R0}/third_party/ScalePluckerNet"); sys.path.insert(0, f"{R0}/research/studies")
OUT = f"{R0}/evaluation/scale_gate"
CELLS = {"scannetpp": ("pairs_crease_full", 3200, 1.984), "spires": ("spires_shipped", 4000, 1.9995), "space": ("space_new", 4000, 1.984)}
REL = (1e-3, 3e-3, 1e-2, 3e-2, 0.1); DROP = (10, 25, 50); HREF = (2, 5, 10, 20)
ARMS = ["base"] + [f"rel{f:g}" for f in REL] + [f"drop{q}" for q in DROP] + [f"href{c}" for c in HREF]
NSAMP, SEEDS = 3000, 11


def rot_err(Ra, Rb):
    return float(np.degrees(np.arccos(np.clip((np.trace(np.asarray(Ra).T @ Rb) - 1) / 2, -1, 1))))


def svals(dq, mq, T):
    """singular values (n, 4) of [-[dq_a]x mq_a; -[dq_b]x mq_b] for samples T (n, 2)."""
    from lib.sim3_solver import _skew
    D, M = dq[T], mq[T]                                                  # (n, 2, 3)
    A = np.concatenate([-_skew(D), M[..., None]], -1).reshape(len(T), 6, 4)
    return np.linalg.svd(A, compute_uv=False)


def hdist(d, f, T):
    n = np.cross(d[T[:, 0]], d[T[:, 1]]); n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12)
    return np.abs(((f[T[:, 1]] - f[T[:, 0]]) * n).sum(-1))


def one(job):
    f, cell = job
    pid = os.path.basename(f)[:-4]; fo = f"{OUT}/pairs/{cell}__{pid}.json"
    if os.path.exists(fo): return json.load(open(fo))
    import scoring_ablation as S
    from lib.sim3_solver import _dir_foot
    from lib import _sim3_solver_cpp as CPP
    _, cap, thr = CELLS[cell]
    pid, ngt, d = S.corr(f, cap)
    res = dict(cell=os.path.basename(os.path.dirname(f)), group=cell, pid=pid, gt=ngt, arms={}, kept={})
    if d is not None:
        P = np.ascontiguousarray(d["P"]); k = min(d["topk"], P.size)
        flat = np.sort(np.argpartition(P.ravel(), -k)[-k:]); ir, iq = np.divmod(flat, P.shape[1])
        Lq, Lr = d["p_q"][iq].astype(float), d["p_r"][ir].astype(float)
        dq, fq = _dir_foot(Lq); dr, fr = _dir_foot(Lr); mq = Lq[:, :3]
        E = {a: [] for a in ARMS}
        for sd in range(SEEDS):
            Tall = np.random.default_rng(sd).integers(0, k, (6 * NSAMP, 2))
            sk = lambda dd, T: np.linalg.norm(np.cross(dd[T[:, 0]], dd[T[:, 1]]), axis=-1)
            okb = (Tall[:, 0] != Tall[:, 1]) & (sk(dq, Tall) > 0.3) & (sk(dr, Tall) > 0.3)
            M = int(okb[:NSAMP].sum())                                     # the shipped budget
            cand = np.flatnonzero(okb)
            if M == 0:
                for a in ARMS: E[a].append([180.0, 100.0])
                continue
            sv = svals(dq, mq, Tall[cand]); smin, rel = sv[:, -1], sv[:, -1] / sv[:, 0]
            hr = hdist(dr, fr, Tall[cand])
            for a in ARMS:
                if a == "base": keep = cand[:M]
                elif a.startswith("rel"): keep = cand[rel >= float(a[3:])][:M]
                elif a.startswith("href"): keep = cand[hr >= float(a[4:]) / 100][:M]
                else:
                    q = int(a[4:]); n = min(len(cand), int(np.ceil(M / (1 - q / 100))))
                    w = np.argsort(smin[:n], kind="stable")[n - M:]           # drop the lowest q% of the first n
                    keep = cand[np.sort(w)]
                res["kept"].setdefault(a, []).append(int(len(keep)))
                if len(keep) == 0: E[a].append([180.0, 100.0]); continue
                Rm, t, s = CPP.solve_sim3(d["p_q"], d["p_r"], P, topk=d["topk"], proj_thresh=thr, skew_min=0.3,
                                          samples=np.ascontiguousarray(Tall[keep]))
                E[a].append([rot_err(Rm, d["Rg"]), abs(float(s) / d["sg"] - 1) * 100])
        for a in ARMS:
            e = np.array(E[a]); res["arms"][a] = e[np.argsort(e[:, 0], kind="stable")[len(e) // 2]].tolist()
    os.makedirs(os.path.dirname(fo), exist_ok=True); json.dump(res, open(fo, "w"))
    return res


def summary():
    from scipy.stats import binomtest
    Q = json.load(open(f"{R0}/test_data/query_map_quality.json"))["spires"]
    rows = [json.load(open(f)) for f in sorted(glob.glob(f"{OUT}/pairs/*.json"))]
    rows = [r for r in rows if r["group"] != "spires" or Q[r["pid"]] >= 0.05]
    ok = lambda e: e is not None and e[0] < 5 and e[1] < 10
    r5 = lambda e: e is not None and e[0] < 5
    sfail = lambda e: e is not None and e[0] < 5 and e[1] >= 10
    out = []
    for g in ("scannetpp", "spires", "space", "ALL"):
        rs = [r for r in rows if g == "ALL" or r["group"] == g]
        if not rs: continue
        out.append(f"== {g} (n {len(rs)})")
        for a in ARMS:
            x = [ok(r["arms"].get("base")) for r in rs]; y = [ok(r["arms"].get(a)) for r in rs]
            up = sum(q and not p for p, q in zip(x, y)); dn = sum(p and not q for p, q in zip(x, y))
            kept = [np.mean(r["kept"][a]) / max(np.mean(r["kept"]["base"]), 1) for r in rs if r.get("kept")]
            out.append(f"  {a:9s} strict {sum(y):4d} rot<5 {sum(r5(r['arms'].get(a)) for r in rs):4d} scale-fail {sum(sfail(r['arms'].get(a)) for r in rs):4d}"
                       f"   vs base +{up}/-{dn} p {binomtest(up, up + dn).pvalue if up + dn else 1:.3f}   budget kept {np.mean(kept):.2f}")
    print("\n".join(out)); open(f"{OUT}/summary.txt", "w").write("\n".join(out) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["run", "summary"])
    ap.add_argument("--procs", type=int, default=12); ap.add_argument("--cells", default="spires,space,scannetpp")
    a = ap.parse_args()
    if a.mode == "summary": summary(); sys.exit()
    jobs = []
    for cell in a.cells.split(","):
        d = CELLS[cell][0]
        fs = sorted(glob.glob(f"{R0}/evaluation/unified_ref/{d}/*.npz")) or sorted(glob.glob(f"{R0}/evaluation/unified_ref/{d}/*/*.npz"))
        jobs += [(f, cell) for f in fs]
    with ProcessPoolExecutor(a.procs) as ex:
        for i, _ in enumerate(ex.map(one, jobs, chunksize=1)):
            if i % 200 == 0: print(i, len(jobs), flush=True)
    summary()
