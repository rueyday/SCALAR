"""GT-correspondence oracle under the merge-first protocol with a uniform cap on the MERGED lines (Ruey 2026-10-29:
"if we pass through the 10% gt correspondence, how much can uniform sample capture, and how much can our solver find").

    OMP_NUM_THREADS=1 python research/studies/oracle_cap.py [--cells spires_submap,spires_full] [--caps 0,6000,5000,4000]
    -> evaluation/oracle_cap_<cells>.json

Per usable pair (the eval's pair list, pairs_best_cap4000/*.npz with usable=1), from its RAW segments
(pairs_best_cap4000_all, i.e. PAIRS_TAG=all):
  1. GT correspondences on the segments with the benchmark rule (space_common.gt_corr, the pair's own perp; reproduces
     the stored qi/ri exactly on capped pairs), computed in query chunks;
  2. merge both maps (data_prep/common/line_prep.merge_lines) and carry the GT through the merge labels (de-duplicated);
  3. uniform cap of the merged lines, seeded exactly as eval_matchers_real.cap_lines (crc32 of "<pid>|q" / "<pid>|r");
     GT pairs with both lines kept survive;
  4. --inlier share of inliers (default 10%): the surviving GT + uniformly random wrong pairs, all scored 1 (no ranking
     help, topk = the whole set), solved with registration.solve_sim3 (C++ when built) over --seeds seeds, median-rotation seed per pair.
--merge no skips step 2 (every raw segment is a line, GT = the segment pairs), so the cap samples raw segments; --merge
both runs the two side by side.  The solve runs on the lines that appear in the correspondence set only: a monotone reindex keeps the solver's sorted
top-k order, so the pose is the one on the full maps.  Strict = rot < 5 deg and scale error < 10%.
"""
import argparse
import glob
import json
import os
import sys
import zlib

import numpy as np
from concurrent.futures import ProcessPoolExecutor

R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SPN = os.environ.get("SPN", f"{R}/third_party/ScalePluckerNet")
sys.path.insert(0, SPN)
sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), d) for d in ('data_prep/common',)]   # repo layout 2026-11-06
from space_common import gt_corr  # noqa: E402
from line_prep import merge_lines, segments_to_plucker  # noqa: E402
from registration import solve_sim3  # noqa: E402

# 2026-12-16 cleanup: skew_min was removed from the solver (rank check since 2026-12-11); "shipped" = today's registration
# default, "outdoor-tuned" keeps its threshold / budget with the sample gate off (rank_min 0).  Results cached before this
# date were made with the old solver and settings: clear the cache before comparing.
CFGS = {"shipped": dict(proj_thresh=1.97, nsamp=3000),
        "outdoor-tuned": dict(proj_thresh=1.995, rank_min=0.0, nsamp=10000)}
CELL_DIRS = {"ScanNet++": "scannetpp", "spires_submap": "spires", "spires_full": "spires", "cad": "space", "flash_same": "space",
             "flash_cross": "space"}


def gt_segments(Q, L, s, Rg, t, perp, block=64):
    Mt = np.hstack([s * Q[:, :3] @ Rg.T + t, s * Q[:, 3:] @ Rg.T + t])
    qi, ri = [], []
    for i in range(0, len(Mt), block):
        a, b = gt_corr(Mt[i:i + block], L, perp=perp)
        qi.append(a + i); ri.append(b)
    return np.concatenate(qi), np.concatenate(ri)


def cap_idx(n, key, cap):
    if not cap or n <= cap:
        return np.arange(n)
    return np.sort(np.random.default_rng(zlib.crc32(key.encode())).choice(n, cap, replace=False))


def rot_err(Ra, Rb):
    return float(np.degrees(np.arccos(np.clip((np.trace(np.asarray(Ra).T @ Rb) - 1) / 2, -1, 1))))


def one(task):
    """Per-pair result, cached as JSON under evaluation/oracle_cap_cache/ so a killed run resumes."""
    f, cell, caps, seeds, inlier, merge = task
    pid = os.path.basename(f)[:-4]
    cache = (f"{R}/evaluation/oracle_cap_cache/in{round(inlier * 100)}_s{seeds}_caps{'-'.join(map(str, caps))}/"
             f"{cell}/{pid}_{'merged' if merge else 'raw'}.json")
    if os.path.exists(cache):
        return json.load(open(cache))
    out = _one(f, pid, cell, caps, seeds, inlier, merge)
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    json.dump(out, open(cache, "w"))
    return out


def _one(f, pid, cell, caps, seeds, inlier, merge):
    g = np.load(f)
    Q, L = np.hstack([g["q1"], g["q2"]]).astype(float), np.hstack([g["r1"], g["r2"]]).astype(float)
    s, Rg, t = float(g["s_gt"]), np.asarray(g["R_gt"]), np.asarray(g["t_gt"]).reshape(3)
    qi, ri = gt_segments(Q, L, s, Rg, t, float(g["perp"]))
    Pq, Pr = segments_to_plucker(Q[:, :3], Q[:, 3:6]), segments_to_plucker(L[:, :3], L[:, 3:6])
    lq, lr = np.arange(len(Pq)), np.arange(len(Pr))
    if merge:
        (Pq, lq), (Pr, lr) = merge_lines(Pq), merge_lines(Pr)
    gt = np.array(sorted(set(zip(lr[ri].tolist(), lq[qi].tolist()))), int).reshape(-1, 2)     # (ref, query)
    out = dict(cell=cell, pid=pid, merge=merge, n_seg=[len(Q), len(L)], n_merged=[len(Pq), len(Pr)], gt_seg=int(len(qi)),
               gt_merged=int(len(gt)), caps={})
    for cap in caps:
        kq, kr = cap_idx(len(Pq), f"{pid}|q", cap), cap_idx(len(Pr), f"{pid}|r", cap)
        mq = -np.ones(len(Pq), int); mq[kq] = np.arange(len(kq))
        mr = -np.ones(len(Pr), int); mr[kr] = np.arange(len(kr))
        G = np.stack([mr[gt[:, 0]], mq[gt[:, 1]]], 1) if len(gt) else np.zeros((0, 2), int)
        G = G[(G >= 0).all(1)]
        res = dict(gt=int(len(G)))
        if len(G) >= 3:
            rng = np.random.default_rng(zlib.crc32(f"{pid}|{cap}".encode()))
            S, extra = set(map(tuple, G.tolist())), []
            n_wrong = int(round(len(G) * (1 - inlier) / inlier))
            while len(extra) < n_wrong:
                a, b = int(rng.integers(len(kr))), int(rng.integers(len(kq)))
                if (a, b) not in S:
                    extra.append((a, b)); S.add((a, b))
            C = np.r_[G, np.array(extra, int)]
            ur, iR = np.unique(C[:, 0], return_inverse=True)          # monotone compaction to the used lines
            uq, iQ = np.unique(C[:, 1], return_inverse=True)
            P = np.zeros((len(ur), len(uq))); P[iR, iQ] = 1.0
            p_q, p_r = Pq[kq][uq], Pr[kr][ur]
            for name, cfg in CFGS.items():
                es = []
                for sd in range(seeds):
                    Rm, tt, ss = solve_sim3(p_q, p_r, P, topk=len(C), seed=sd, **cfg)
                    es.append((rot_err(Rm, Rg), abs(float(ss) / s - 1) * 100))
                A = np.array(es)
                res[name] = A[np.argsort(A[:, 0], kind="stable")[len(A) // 2]].tolist()
        out["caps"][str(cap)] = res
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", default="spires_submap,spires_full")
    ap.add_argument("--caps", default="0,6000,5000,4000")
    ap.add_argument("--seeds", type=int, default=11)
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--inlier", type=float, default=0.10, help="share of GT pairs in the correspondence set")
    ap.add_argument("--merge", default="yes", choices=["yes", "no", "both"])
    a = ap.parse_args()
    merges = {"yes": [True], "no": [False], "both": [True, False]}[a.merge]
    caps = [int(c) for c in a.caps.split(",")]
    tasks = []
    for cell in a.cells.split(","):
        d = (f"{R}/evaluation/pairs_cap4000/scannetpp" if cell == "ScanNet++" else
             f"{R}/test_data/{CELL_DIRS[cell]}/pairs_best_cap4000/{cell}")
        for f in sorted(glob.glob(f"{d}/*.npz")):
            if bool(np.load(f)["usable"]):
                raw = f.replace("/pairs_cap4000/", "/pairs_cap4000_all/").replace("/pairs_best_cap4000/", "/pairs_best_cap4000_all/")
                tasks += [(raw, cell, caps, a.seeds, a.inlier, m) for m in merges]
    with ProcessPoolExecutor(a.procs) as ex:          # a killed worker raises BrokenProcessPool instead of hanging
        rows = list(ex.map(one, tasks))
    json.dump(dict(caps=caps, cfgs=CFGS, seeds=a.seeds, inlier=a.inlier, pairs=rows),
              open(f"{R}/evaluation/oracle_cap_{a.cells.replace(',', '+')}_in{round(a.inlier * 100)}_merge{a.merge}.json",
                   "w"), indent=1)
    for cell, merge in [(c, m) for c in a.cells.split(",") for m in merges]:
        rs = [r for r in rows if r["cell"] == cell and r["merge"] == merge]
        print(f"== {cell} {'merged' if merge else 'NOT merged'}, {a.inlier:.0%} inliers: {len(rs)} usable pairs | median lines merged q {np.median([r['n_merged'][0] for r in rs]):.0f} "
              f"r {np.median([r['n_merged'][1] for r in rs]):.0f} | median GT: segments {np.median([r['gt_seg'] for r in rs]):.0f}, "
              f"merged {np.median([r['gt_merged'] for r in rs]):.0f}")
        for cap in caps:
            c = [r["caps"][str(cap)] for r in rs]
            kept = np.array([x["gt"] for x in c]); tot = np.array([r["gt_merged"] for r in rs])
            line = (f"  cap {cap or 'none':>5}: GT kept {kept.sum() / max(tot.sum(), 1) * 100:5.1f}% (median {np.median(kept):.0f}/pair, "
                    f"{(kept < 3).sum()} pairs < 3)")
            for name in CFGS:
                E = np.array([x.get(name, [180.0, 1e9]) for x in c])
                line += (f" | {name}: strict {int(((E[:, 0] < 5) & (E[:, 1] < 10)).sum()):2d} rot<5 {int((E[:, 0] < 5).sum()):2d} "
                         f"rot<10 {int((E[:, 0] < 10).sum()):2d} medR {np.median(E[:, 0]):5.1f}")
            print(line)


if __name__ == "__main__":
    main()          # run with OMP_NUM_THREADS=1 (set before numpy loads)
