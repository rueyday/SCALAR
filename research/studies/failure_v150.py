#!/usr/bin/env python3
"""Why does v150 ep200 fail on the real cells with the shipped solver (2026-12-11: reference-frame G(2,4) scoring, L2 + exact
refit, rank check; cell presets)?  Ruey 2026-12-11: "can you analyse the case that failed".
Per pair (settled cells, the evaluator's pairs and gates):
  outcome      evaluation/solver_g24norm/models_new.json (v150_ep200, median-rotation seed of 11): strict / scale (rot < 5, scale
               >= 10%) / flip (> 150 deg) / wrong (other)
  matcher      in the solver's top-k (cell preset topk): correct = under the GT Sim(3) angle < 5 deg AND perpendicular offset < 2% of
               the reference extent (why.py rule); dir-correct = angle only; distinct correct query lines
  ceiling      share of query lines with ANY such partner in the reference under GT (what a perfect matcher could use)
  consensus    inliers among the top-k under the shipped scoring (reference frame, cell threshold) for the estimated (median
               seed) pose vs the GT pose; est >= GT on a failure = false consensus (the data prefer the wrong pose)
               + whole-map support (share of query lines with a partner) est vs GT
  oracle       the 15% GT oracle with the shipped solver (evaluation/rank_gate_frob, arm rk0.001): solved or not
  map          query-map quality score (space / Spires), line counts
    python failure_v150.py forward      (GPU: v150 ep200 forward on every pair -> OUT/fwd.pkl)
    python failure_v150.py run [--procs P]   python failure_v150.py summary"""
import argparse, json, os, pickle, sys
import numpy as np
from concurrent.futures import ProcessPoolExecutor
R0 = "/home/rueyday/scale-aware-cross-modal-registration"
sys.path.insert(0, f"{R0}/third_party/ScalePluckerNet"); sys.path.insert(0, f"{R0}/baselines")
# FAIL_MODEL=v156 -> evaluation/failure_v156 with v156 ep200 (main lib/model.py); default v150 ep200
MODEL = os.environ.get("FAIL_MODEL", "v150")
OUT = f"{R0}/evaluation/failure_{MODEL}"
CKPT = {"v150": f"{R0}/third_party/ScalePluckerNet/output/synthetic_fsp13/v150_fsp13_r5k4/checkpoint_ep200.pth@~/spn-r5k4/lib/model.py",
        "v156": f"{R0}/third_party/ScalePluckerNet/output/synthetic_fsp13/v156_fsp13_r4k4/checkpoint_ep200.pth"}[MODEL]
EV = f"{R0}/evaluation/solver_g24norm/models_new.json"
ANG, POS, SEEDS = np.cos(np.radians(5)), 0.02, 11
GROUP = lambda cell: "scannetpp" if cell == "ScanNet++" else "spires" if cell.startswith("spires") else "space"


def forward():
    import eval_matchers_real as E
    pairs = [p for p in E.load_pairs() if E.MAP_GATE <= 0 or E._map_ok(p, E.MAP_GATE)]
    C = E.forward_all(CKPT, pairs)
    keep = [dict(cell=p["cell"], pid=p["pid"], Pq=np.asarray(E.lines_of(p)[0], np.float32), Pr=np.asarray(E.lines_of(p)[1], np.float32),
                 Rg=np.asarray(p["Rg"]), s=float(p["s"]), t=np.asarray(p["t"]).reshape(3), fwd=C[(p["cell"], p["pid"])],
                 kw=E.solver_kwargs(p["cell"])) for p in pairs]
    os.makedirs(OUT, exist_ok=True); pickle.dump(keep, open(f"{OUT}/fwd.pkl", "wb"))
    print(len(keep), "pairs")


def split(P): return P[:, :3], P[:, 3:]
def feet(P): m, d = split(P); return np.cross(d, m)
def transform(P, s, Rm, t):
    m, d = split(P); d2 = d @ Rm.T; return np.c_[s * m @ Rm.T + np.cross(t[None], d2), d2]
def extent(Pr):
    f = feet(Pr); return float(np.linalg.norm(np.percentile(f, 95, 0) - np.percentile(f, 5, 0)))
def unit(P):
    P = np.asarray(P, float); n = np.linalg.norm(P[:, 3:], axis=1, keepdims=True); return P / n


def pair_ok(Pa, Pb, gate):
    da, db = split(Pa)[1], split(Pb)[1]
    c = np.abs((da * db).sum(1)) > ANG
    df = feet(Pa) - feet(Pb); perp = df - (df * db).sum(1, keepdims=True) * db
    return c, c & (np.linalg.norm(perp, axis=1) < gate)


def support(Pq2, Pr, gate, chunk=256):
    dq, dr = split(Pq2)[1], split(Pr)[1]; fq, fr = feet(Pq2), feet(Pr); hit = 0
    for i in range(0, len(Pq2), chunk):
        c = np.abs(dq[i:i + chunk] @ dr.T) > ANG
        df = fq[i:i + chunk, None] - fr[None]
        perp = df - (df * dr[None]).sum(-1, keepdims=True) * dr[None]
        hit += int((c & (np.linalg.norm(perp, axis=-1) < gate)).any(1).sum())
    return hit / max(len(Pq2), 1)


def one(p):
    from registration import solve_sim3
    from solver_legacy import _dir_foot, _ref_frame, _frame_feet, _basis, _overlap
    Pq, Pr = unit(p["Pq"]), unit(p["Pr"])
    q, r, sc, shp = p["fwd"]; kw = p["kw"]
    P = np.zeros(shp); P[r, q] = sc
    poses = []
    for sd in range(SEEDS):
        Rm, t, s = solve_sim3(p["Pq"], p["Pr"], P, seed=sd, **kw)
        Rm = np.asarray(Rm); t = np.asarray(t).reshape(3)
        eR = float(np.degrees(np.arccos(np.clip((np.trace(Rm.T @ p["Rg"]) - 1) / 2, -1, 1))))
        poses.append((eR, abs(float(s) / p["s"] - 1) * 100, Rm, t, float(s)))
    eR, es, Re, te, se = sorted(poses, key=lambda x: x[0])[SEEDS // 2]
    o = np.argsort(-sc)[:kw["topk"]]; qk, rk = q[o], r[o]
    gate = POS * extent(Pr)
    Pq_gt = transform(Pq, p["s"], p["Rg"], p["t"])
    dok, pok = pair_ok(Pq_gt[qk], Pr[rk], gate)
    # inliers among the top-k under the shipped scoring (reference frame, cell threshold), est vs GT
    dq, fq = _dir_foot(Pq[qk]); dr, fr = _dir_foot(Pr[rk])
    c, L = _ref_frame(*_dir_foot(Pr)); Yr = _basis(dr, _frame_feet(dr, fr, c, L))
    cnt = lambda R_, t_, s_: int((_overlap(R_[None], ((t_ - c) / L)[None], np.array([s_ / L]), dq, fq, Yr)[0] > kw["proj_thresh"]).sum())
    cat = "strict" if eR < 5 and es < 10 else "scale" if eR < 5 else "flip" if eR > 150 else "wrong"
    row = dict(cell=p["cell"], pid=p["pid"], nq=len(Pq), nr=len(Pr), eR=eR, es=es, cat=cat, topk=int(kw["topk"]),
               n_dir=int(dok.sum()), n_pos=int(pok.sum()), n_pos_q=int(len(np.unique(qk[pok]))),
               sup_gt=support(Pq_gt, Pr, gate), inl_gt=cnt(p["Rg"], p["t"], p["s"]), inl_est=cnt(Re, te, se))
    if cat != "strict":
        row["sup_est"] = support(transform(Pq, se, Re, te), Pr, gate)
    return row


def run(procs):
    pairs = pickle.load(open(f"{OUT}/fwd.pkl", "rb"))
    with ProcessPoolExecutor(procs) as ex:
        rows = list(ex.map(one, pairs, chunksize=4))
    pickle.dump(rows, open(f"{OUT}/rows.pkl", "wb"))
    summary()


def summary():
    rows = pickle.load(open(f"{OUT}/rows.pkl", "rb"))
    ev = json.load(open(EV))["models"]["v150_ep200" if MODEL == "v150" else MODEL]["per_pair"]
    Q = json.load(open(f"{R0}/test_data/query_map_quality.json"))
    mism = sum(abs(ev[f"{r['cell']}|{r['pid']}"][0] - r["eR"]) > 1e-6 for r in rows)
    out = [f"{MODEL} ep200, shipped solver, cell presets; {len(rows)} pairs; median-seed rotation differs from models_new.json on {mism}"]
    for r in rows:   # oracle + map quality
        f = f"{R0}/evaluation/rank_gate_frob/pairs/{GROUP(r['cell'])}__{r['pid']}.json"
        a = json.load(open(f))["arms"].get("rk0.001") if os.path.exists(f) else None
        r["oracle"] = None if not a else bool(a[0] < 5 and a[1] < 10)
        r["mq"] = (Q["space"].get("__".join(r["pid"].split("__")[:2])) if r["cell"].startswith("space")
                   else Q["spires"].get(r["pid"]) if r["cell"].startswith("spires") else None)
    cells = ["ScanNet++", "spires_submap", "space_cad", "space_flash_same", "space_flash_cross", "ALL"]
    med = lambda x: float(np.median(x)) if len(x) else float("nan")
    for cell in cells:
        rs = [r for r in rows if cell == "ALL" or r["cell"] == cell]
        n = len(rs); cnt = {k: sum(r["cat"] == k for r in rs) for k in ("strict", "scale", "flip", "wrong")}
        out.append(f"\n== {cell} (n {n}): strict {cnt['strict']}, FAIL {n - cnt['strict']} = flip {cnt['flip']} / wrong {cnt['wrong']} / scale {cnt['scale']}")
        out.append(f"   {'class':8s} {'n':>4s} | correct in top-k: med  =0   1-9  >=10 | distinct q | ceiling sup_gt | inl est>=GT (false cons.) | "
                   f"oracle solved | whole-map sup est>=GT | map q med")
        for k in ("strict", "flip", "wrong", "scale"):
            g = [r for r in rs if r["cat"] == k]
            if not g: continue
            npos = np.array([r["n_pos"] for r in g])
            fc = [r["inl_est"] >= r["inl_gt"] for r in g] if k != "strict" else []
            orc = [r["oracle"] for r in g if r["oracle"] is not None]
            se = [r.get("sup_est", 0) >= r["sup_gt"] for r in g] if k != "strict" else []
            mq = [r["mq"] for r in g if r["mq"] is not None]
            out.append(f"   {k:8s} {len(g):4d} | {med(npos):6.0f} {np.mean(npos == 0):5.0%} {np.mean((npos > 0) & (npos < 10)):5.0%} {np.mean(npos >= 10):5.0%}"
                       f" | {med([r['n_pos_q'] for r in g]):6.0f} | {med([r['sup_gt'] for r in g]):6.1%}"
                       f" | {(f'{np.mean(fc):5.0%}' if fc else '   --'):>12s}"
                       f" | {(f'{np.mean(orc):5.0%} of {len(orc)}' if orc else '--'):>12s}"
                       f" | {(f'{np.mean(se):5.0%}' if se else '   --'):>8s} | {(f'{med(mq):.2f}' if mq else '--')}")
        # the failure decomposition: matcher-bound vs consensus vs solvable
        f = [r for r in rs if r["cat"] != "strict"]
        if f:
            z = sum(r["n_pos"] == 0 for r in f); few = sum(0 < r["n_pos"] < 10 for r in f)
            fc = sum(r["n_pos"] >= 10 and r["inl_est"] >= r["inl_gt"] for r in f)
            rest = len(f) - z - few - fc
            out.append(f"   failures: no correct match in top-k {z} ({z / len(f):.0%}) | 1-9 correct {few} ({few / len(f):.0%}) | "
                       f">= 10 correct but est pose has >= GT inliers (false consensus) {fc} ({fc / len(f):.0%}) | >= 10 correct, GT pose wins the count "
                       f"but not found {rest} ({rest / len(f):.0%})")
    out.append("\nstrict-vs-correct curve (ALL): share strict by correct matches in top-k")
    for lo, hi in ((0, 1), (1, 5), (5, 10), (10, 20), (20, 50), (50, 100), (100, 10 ** 9)):
        g = [r for r in rows if lo <= r["n_pos"] < hi]
        if g: out.append(f"   {lo:>4d}-{min(hi, 9999) - 1:<5d} n {len(g):4d}  strict {np.mean([r['cat'] == 'strict' for r in g]):5.0%}  flip {np.mean([r['cat'] == 'flip' for r in g]):5.0%}")
    print("\n".join(out)); open(f"{OUT}/summary.txt", "w").write("\n".join(out) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["forward", "run", "summary"])
    ap.add_argument("--procs", type=int, default=12)
    a = ap.parse_args()
    {"forward": forward, "run": lambda: run(a.procs), "summary": summary}[a.mode]()
