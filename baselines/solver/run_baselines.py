#!/usr/bin/env python3
"""The baseline set on the current cells (ScanNet++ 948 rendered reference, Spires v1m_q30, space) -- 2026-11-06.

    python baselines/solver/run_baselines.py forward [--ckpt PATH --tag v114]    # matcher top-1000 (GPU frac 0.15)
    python baselines/solver/run_baselines.py run --methods ransac,line_icp_pca,point_icp_pca [--procs 8] [--cells ...]
    python baselines/solver/run_baselines.py report [--tag v114]

Pairs, GT poses and line maps are baselines/eval_matchers_real.py's (raw segments, uniform cap 4000).  Methods
(baselines/README.md; each tuned per cell in its favour, reported at its best config on that cell):
  ours           matcher top-K -> solve_sim3 shipped defaults (C++), seeds 0-4, per-pair median by rotation error
  ours_cell      the same with the per-cell solver preset (registration.CELL_PRESET, held-out tuned 2026-11-17)
  ransac         "RANSAC" (2026-11-17): PlueckerNet's RANSAC with the Bartoli Sim(3) solve (solvers.ransac_sim3: hemisphere
                 canon, 2-line samples, SVD rotation, linear (t, s), 6D L2 inlier test, refit) on the SAME top-K, seeds 0-2
                 (median); each map centred and scaled to unit RMS foot radius first so its L2 threshold is relative (pose
                 mapped back exactly).  PlueckerNet's own setting = top-200, 200 iterations, threshold 0.5.  A negative-scale
                 output is SCORED as (|s|, R, -t) -- the same map for unoriented lines (the algorithm is untouched).
  teaser_fpfh    TEASER++ exactly as its authors' FPFH example (voxel v; normals 2v, FPFH 5v, noise bound v),
                 v a fraction of each cloud's extent, scale estimation on; real clouds (build_clouds.py)
  line_icp_pca   6D line ICP on both full line maps, PCA start (the extent-ratio start was dropped, Ruey 2026-11-17)
  point_icp_pca  3D point ICP with scale on the real clouds, PCA start
Per run: rotation error (deg), scale error (%), |t - t_gt|, and the CENTROID error -- the query map's centroid placed by
the estimate vs by GT, in reference units (m on ScanNet++ / Spires) and as % of the reference diagonal.  A method that
returns nothing or raises scores as a failure (180 deg) and is counted, never dropped.
Results per (method, pair) in evaluation/baselines/runs/<method>/<cell>/<pid>.json (resumable).
"""
import argparse
import glob
import itertools
import json
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = f"{R}/evaluation/baselines"
CLOUDS = f"{R}/evaluation/baseline_clouds"
sys.path.insert(0, f"{R}/baselines"); sys.path.insert(0, f"{R}/third_party/ScalePluckerNet")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")


def grid(**kw):
    return [dict(zip(kw, v)) for v in itertools.product(*kw.values())]


METHODS = {
    "ours": [{}],
    "ours_cell": [{}],                                       # same, registration.CELL_PRESET solver preset (2026-11-17)
    "ransac": grid(topk=[200, 300, 1000], iters=[200, 2000], thr=[0.05, 0.1, 0.2, 0.5]),   # PN: 200 / 200 / 0.5
    "teaser_fpfh": grid(vox=[0.02, 0.03, 0.04]),             # their recipe has one knob; online-speed voxels
    "line_icp_pca": grid(trim=[0.6, 0.8]),
    # "kiss_fpfh": grid(vox=[0.02, 0.03, 0.04]),  # KISS-Matcher REMOVED 2026-12-11 (Ruey: SE(3) only, no Sim(3) formulation); runs kept in runs/kiss_fpfh
    # "point_icp_pca": grid(trim=[0.6, 0.8]),  # DROPPED from the baseline set 2026-12-04 (Ruey); runs kept in runs/point_icp_pca
}
NEEDS_CORR, NEEDS_CLOUDS = {"ours", "ours_cell", "ransac"}, {"teaser_fpfh", "point_icp_pca", "kiss_fpfh"}
LABEL = {"ours": "Ours", "ours_cell": "Ours (per-cell solver preset)", "ransac": "RANSAC", "teaser_fpfh": "TEASER++ (FPFH)",
         "line_icp_pca": "6D line ICP + PCA [F]", "point_icp_pca": "3D point ICP + PCA [F]",
         "kiss_fpfh": "KISS-Matcher [F]"}
FAIL = dict(eR=180.0, es=1e9, dt=1e9, dc=1e9, dcr=1e9)


def key(cfg):
    return ",".join(f"{k}={v}" for k, v in sorted(cfg.items())) or "default"


def rot_err(Ra, Rb):
    return float(np.degrees(np.arccos(np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1, 1))))


def errors(p, s, Rm, t):
    s, Rm, t = float(s), np.asarray(Rm, float), np.asarray(t, float).reshape(3)
    if not (np.isfinite(s) and s > 0 and np.all(np.isfinite(Rm)) and np.all(np.isfinite(t))):
        return dict(FAIL)
    M = p["M"]
    c = ((M[:, :3] + M[:, 3:]) / 2).mean(0)
    dc = float(np.linalg.norm((s * Rm @ c + t) - (p["s"] * p["Rg"] @ c + p["t"])))
    return dict(eR=rot_err(Rm, p["Rg"]), es=abs(s / p["s"] - 1) * 100, dt=float(np.linalg.norm(t - p["t"])),
                dc=dc, dcr=dc / p["diag"] * 100)


def normalize(Pl):
    """Plücker (N, 6) [m; d] under x' = (x - c) / D (c = foot-point centroid, D = RMS foot radius)."""
    m, d = Pl[:, :3], Pl[:, 3:]
    f = np.cross(d, m)
    c = f.mean(0); D = float(np.sqrt(((f - c) ** 2).sum(1).mean())) + 1e-12
    return np.hstack([(m - np.cross(c, d)) / D, d]), c, D


def run_one(task):
    method, p, corr, clouds = task
    import solvers as SV
    if isinstance(clouds, str):                     # loaded here, not in the parent: all pairs' clouds are ~40 GB
        z = np.load(clouds)
        clouds = (z["q"].astype(float), z["r"].astype(float))
    out_f = f"{OUT}/runs/{method}/{p['cell']}/{p['pid']}.json"
    res = json.load(open(out_f)) if os.path.exists(out_f) else {}
    Pq, Pr = p["Pq"], p["Pr"]
    for cfg in METHODS[method]:
        k = key(cfg)
        if k in res:
            continue
        t0 = time.time()
        try:
            if method in ("ours", "ours_cell"):
                from eval_matchers_real import solve_sim3
                from registration import SOLVER_PRESETS, CELL_PRESET
                kw = SOLVER_PRESETS[CELL_PRESET.get(p["cell"], "default") if method == "ours_cell" else "default"]
                q, r, sc, shp = corr
                P = np.zeros(shp); P[r, q] = sc
                runs = [errors(p, *(lambda o: (o[2], o[0], o[1]))(solve_sim3(Pq, Pr, P, seed=sd, **kw))) for sd in range(5)]
                e = sorted(runs, key=lambda x: x["eR"])[2]
            elif method == "ransac":
                q, r = corr[0][:cfg["topk"]], corr[1][:cfg["topk"]]
                nq, cq, Dq = normalize(Pq); nr, cr, Dr = normalize(Pr)
                runs = []
                for sd in range(3):
                    s_, R_, t_, _ = SV.ransac_sim3(nq[q].T, nr[r].T, max_iterations=cfg["iters"],
                                                   inlier_threshold=cfg["thr"], seed=sd)
                    if s_ < 0:   # scorer only (Ruey 2026-11-17): for unoriented lines (s, R, t) with s < 0 is the same line map
                        s_, t_ = -s_, -np.asarray(t_)   # as (|s|, R, -t) -- the hemisphere sign flip absorbed by the free scale
                    s = s_ * Dr / Dq
                    runs.append(errors(p, s, R_, cr + Dr * t_ - s * R_ @ cq))
                e = sorted(runs, key=lambda x: x["eR"])[1]
            elif method == "teaser_fpfh":
                o = SV.teaser_fpfh_points(clouds[0], clouds[1], vox_frac=cfg["vox"])
                e = dict(FAIL) if o is None else errors(p, o[0], o[1], o[2])
            elif method == "kiss_fpfh":
                o = SV.kiss_matcher_points(clouds[0], clouds[1], vox_frac=cfg["vox"])
                e = dict(FAIL) if o is None else errors(p, o[0], o[1], o[2])
            elif method in ("line_icp", "line_icp_pca"):
                fn = SV.line_icp_sim3_6d if method == "line_icp" else SV.line_icp_sim3_6d_pca
                o = fn(Pq.T.astype(float), Pr.T.astype(float), n_iter=50, trim=cfg["trim"])
                e = errors(p, o[0], o[1], o[2])
            else:
                fn = SV.point_icp_sim3 if method == "point_icp" else SV.point_icp_sim3_pca
                o = fn(clouds[0], clouds[1], n_iter=50, trim=cfg["trim"])
                e = errors(p, o[0], o[1], o[2])
            e["ret"] = e["eR"] < 180.0 or e["es"] < 1e9
        except Exception as ex:                       # counted as a failure, never dropped
            e = dict(FAIL, ret=False, err=f"{type(ex).__name__}: {ex}"[:200])
        e["sec"] = time.time() - t0
        res[k] = e
        os.makedirs(os.path.dirname(out_f), exist_ok=True)
        json.dump(res, open(out_f + ".tmp", "w")); os.replace(out_f + ".tmp", out_f)
    return method, p["cell"], p["pid"]


def load_pairs(cells):
    import eval_matchers_real as E
    ps = [p for p in E.load_pairs("raw") if not cells or p["cell"] in cells]
    for p in ps:
        L = p["L"]; pts = np.vstack([L[:, :3], L[:, 3:]])
        p["diag"] = float(np.linalg.norm(pts.max(0) - pts.min(0)))
    return ps


def cmd_forward(a):
    import eval_matchers_real as E
    os.environ.setdefault("GPU_MEM_FRAC", "0.15")
    ps = load_pairs(None)
    fw = E.forward_all(a.ckpt, ps)
    os.makedirs(OUT, exist_ok=True)
    pickle.dump(dict(ckpt=a.ckpt, corr=fw), open(f"{OUT}/corr_{a.tag}.pkl", "wb"))
    print(len(fw), "pairs ->", f"{OUT}/corr_{a.tag}.pkl")


def cmd_run(a):
    cells = a.cells.split(",") if a.cells else None
    ps = load_pairs(cells)
    corr = pickle.load(open(f"{OUT}/corr_{a.tag}.pkl", "rb"))["corr"] if set(a.methods.split(",")) & NEEDS_CORR else {}
    tasks = []
    for m in a.methods.split(","):
        for p in ps:
            f = f"{OUT}/runs/{m}/{p['cell']}/{p['pid']}.json"
            if os.path.exists(f) and len(json.load(open(f))) == len(METHODS[m]):
                continue
            cl = None
            if m in NEEDS_CLOUDS:
                cf = f"{CLOUDS}/{p['cell']}/{p['pid']}.npz"
                if not os.path.exists(cf):
                    print("no clouds yet:", p["cell"], p["pid"]); continue
                cl = cf
            q = {k: p[k] for k in ("cell", "pid", "M", "s", "Rg", "t", "Pq", "Pr", "diag")}
            tasks.append((m, q, corr.get((p["cell"], p["pid"])), cl))
    print(len(tasks), "tasks", flush=True)
    t0, n = time.time(), 0
    with ProcessPoolExecutor(a.procs) as ex:
        for m, c, pid in ex.map(run_one, tasks, chunksize=1):
            n += 1
            if n % 50 == 0:
                print(f"  {n}/{len(tasks)}  {(time.time() - t0) / 60:.1f} min", flush=True)


def summarize(rows):
    A = np.array([[r["eR"], r["es"], r["dc"], r["dcr"], r["sec"], r.get("ret", True)] for r in rows], float)
    ok = A[:, 5] > 0
    eR, es, dc, dcr = A[:, 0], A[:, 1], A[:, 2], A[:, 3]
    fin = lambda x: x[np.isfinite(x) & (x < 1e8)]
    return dict(n=len(A), returned=int(ok.sum()),
                **{f"rot{d}": int((eR < d).sum()) for d in (5, 10, 15, 20)},
                strict=int(((eR < 5) & (es < 10)).sum()),
                eR_mean=float(eR.mean()), eR_med=float(np.median(eR)),
                es_mean=float(fin(es).mean()) if len(fin(es)) else np.nan, es_med=float(np.median(es)),
                dc_mean=float(fin(dc).mean()) if len(fin(dc)) else np.nan, dc_med=float(np.median(dc)),
                dcr_med=float(np.median(dcr)), sec=float(A[:, 4].mean()))


def cmd_report(a):
    import eval_matchers_real as E
    n_cell = {}
    for p in E._load_pairs_cap4000():
        n_cell[p["cell"]] = n_cell.get(p["cell"], 0) + 1
    report = {}
    lines = [f"# Baselines on the current cells ({time.strftime('%F %T')})", "",
             "Best config per (method, cell) by strict, then rot<5. rot<k = rotation error < k deg; strict = rot<5 & "
             "scale err < 10%. e_t = centroid error (query centroid by estimate vs GT) in reference units "
             "(m for ScanNet++ / Spires) and % of the reference diagonal. Failures count (180 deg).", ""]
    for cell in n_cell:
        lines += [f"## {cell} (n = {n_cell[cell]})", "",
                  "| method | config | done | rot<5 | rot<10 | rot<15 | rot<20 | strict | e_R mean / med (deg) | "
                  "e_s mean / med (%) | e_t mean / med | e_t med (% diag) | s/pair |", "|" + "---|" * 13]
        for m in METHODS:
            files = glob.glob(f"{OUT}/runs/{m}/{cell}/*.json")
            if not files:
                continue
            per = [json.load(open(f)) for f in files]
            best = None
            for cfg in METHODS[m]:
                k = key(cfg)
                rows = [r[k] for r in per if k in r]
                if len(rows) < len(per):
                    continue
                S = summarize(rows)
                if best is None or (S["strict"], S["rot5"]) > (best[1]["strict"], best[1]["rot5"]):
                    best = (k, S)
            if best is None:
                continue
            k, S = best
            report.setdefault(cell, {})[m] = dict(config=k, **S)
            lines.append(f"| {LABEL[m]} | {k} | {S['n']}/{n_cell[cell]} | {S['rot5']} | {S['rot10']} | {S['rot15']} | "
                         f"{S['rot20']} | {S['strict']} | {S['eR_mean']:.1f} / {S['eR_med']:.1f} | "
                         f"{S['es_mean']:.0f} / {S['es_med']:.1f} | {S['dc_mean']:.3g} / {S['dc_med']:.3g} | "
                         f"{S['dcr_med']:.1f} | {S['sec']:.2f} |")
        lines.append("")
    open(f"{OUT}/report.md", "w").write("\n".join(lines))
    json.dump(report, open(f"{OUT}/report.json", "w"), indent=1)
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["forward", "run", "report"])
    ap.add_argument("--ckpt", default=f"{R}/third_party/ScalePluckerNet/output/synthetic_fsp11/v124_fsp11_ft_f8/best_val_checkpoint.pth@" + os.path.expanduser("~/spn-f8/lib/model.py"))  # v124 (ordinal_f8) needs ~/spn-f8 since main switched to ordinal_r5q 2026-12-04; shipped since 2026-11-17
    ap.add_argument("--tag", default="v114")
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--cells", default="")
    ap.add_argument("--procs", type=int, default=8)
    a = ap.parse_args()
    {"forward": cmd_forward, "run": cmd_run, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
