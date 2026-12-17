#!/usr/bin/env python3
"""Several matcher checkpoints on every real cell, SAME session, current shipped solver.

    python baselines/eval_matchers_real.py --ckpt v93=<path> --ckpt v91=<path> --ckpt v89=<path> [--seeds 11]

Cells (only usable pairs):
  ScanNet++              evaluation/pairs_gt/scannetpp_crease_q3200 (1129: the 948 with every query > 3200 split into time halves /
                         pieces; MESH-CREASE reference since 2026-11-27; SCANNET_PAIRS=evaluation/pairs_gt/scannetpp_render_q3200 = the
                         previous rendered reference), also on TEST500 (by scene id)
  spires_submap          test_data/spires/pairs_best/spires_submap        (per-cell set chosen
  spires_full            test_data/spires/pairs/spires_full                by usable count)
  space_cad / flash_same / flash_cross   test_data/space/pairs_best/
Protocol: matcher forward once per (model, pair) -> top-1000 scored correspondences ->
solve_sim3 with the PER-CELL presets of registration.CELL_PRESET since 2026-11-17 (SOLVER_PRESET=default = the shipped defaults
topk 300 / nsamp 3000 / proj_thresh 1.97 / skew 0.3 / refit 1 since 2026-12-11 (before: 1.984 / refit 3 / sx_max 1e3, scored with feet from the origin); the C++ port, SOLVER=numpy for the reference), --seeds seeds, per pair the pose of the median-rotation seed (the
table protocol).  Metrics: med e_R, rot<5, rot<10, strict (rot<5 & scale err<10%).

LINE-CLOUD PROTOCOL, env PROTOCOL:
  raw (DEFAULT, 2026-10-30, Ruey: "ditch the merge idea since we're uniform sampling")  every raw segment of the full map
                       (PAIRS_TAG=all) is a line; a uniform, pair-seeded draw of LINE_CAP (4000) per map.  GT oracle at 15%
                       inliers / cap 4000 (evaluation/oracle_cap_in15_*.log): merging does not help the solver
                       (ScanNet++ strict 673 vs 660, space 51-57 vs 56-59 unmerged).
  merge4000 (default 2026-10-22 .. 10-30)  pairs capped at 4000 segments per map (uniform draw by default, see PAIRS_TAG; was the 4000 longest) (evaluation/pairs_cap4000/scannetpp = 809
                       ScanNet++ pairs with the benchmark GT poses, test_data/{space,spires}/pairs_best_cap4000),
                       then data_prep/common/line_prep.prepare_lines (merge near-identical lines 5 deg / 2%, both maps), then LINE_CAP
  legacy               the old protocol: 1500 longest, no merge (reproduces every number before 2026-10-22)
Every pair carries its prepared Plücker lines (Pq, Pr); the matcher and the solver only ever see those.

Every pair's line sets are REBUILT from the endpoints: the pickled ScanNet++ cache holds solver
objects from before the 2026-10-09 solver rewrite (alpha-scaled p_q/p_r), which would put
t in the wrong frame.  This tool deliberately does not import baselines/ (it imports the
solver lib only), so it runs while those are being edited.
"""
import argparse
import glob
import json
import os
import pickle
import sys
import time
import zlib

import numpy as np
import torch

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, f"{R}/third_party/ScalePluckerNet")
if os.environ.get("SOLVER") == "numpy":   # the numpy reference; the default C++ port gives the same pose (810/810,
    from lib.sim3_solver import solve_sim3  # noqa: E402    240/240 on the 948 cache 2026-11-06), ~20x faster
else:
    from registration import solve_sim3  # noqa: E402   (falls back to numpy itself when the extension is not built)
from registration import SOLVER_PRESETS, CELL_PRESET  # noqa: E402
# Solver parameters per cell (Ruey 2026-11-17, "Make a solver per cell case"): SOLVER_PRESET=cell (DEFAULT) uses
# registration.CELL_PRESET (held-out tuned for v124, evaluation/solver_tune_v124_cells/); SOLVER_PRESET=default = solve_sim3's
# shipped defaults for every cell (every result before 2026-11-17); any other SOLVER_PRESETS key forces that preset everywhere.
SOLVER_PRESET = os.environ.get("SOLVER_PRESET", "cell")


def solver_kwargs(cell):
    return SOLVER_PRESETS[CELL_PRESET.get(cell, "default") if SOLVER_PRESET == "cell" else SOLVER_PRESET]
sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), d) for d in ('data_prep/common',)]   # repo layout 2026-11-06
from line_prep import prepare_lines, segments_to_plucker  # noqa: E402

PROTOCOL = os.environ.get("PROTOCOL", "raw")   # CELLS=ScanNet++,spires limits the cells evaluated
# LINE SELECTION (Ruey 2026-10-23): the DEFAULT is `uni` = 4000 lines drawn UNIFORMLY at random from each map (both
# maps; seeded by the pair id), built by data_prep/common/recap_pairs.py --side both --variants sample:inf into
# pairs_cap4000_uni.  PAIRS_TAG=longest restores the old 4000-longest pairs; any other tag reads pairs_cap4000_<tag>.
# The PAIR LIST is always the longest-4000 usable list, so rules are compared on identical pairs.
# Sweep (v101, 11 seeds, 1075 pairs): strict 440 -> 444, space 39 -> 47, ScanNet++ unchanged, Spires 6 -> 2
# (long camera lines carry outdoor scale).  evaluation/fullrange_sp/recap/summary.txt
PAIRS_TAG = os.environ.get("PAIRS_TAG", "all")   # default = the full raw maps (merge first, then MERGED_CAP)
PAIRS_TAG = "" if PAIRS_TAG == "longest" else PAIRS_TAG
# ScanNet++ PAIR SET (Ruey 2026-11-01): `gt` = every scene whose GT transformation is valid from POSES alone
# (data_prep/indoor/build_scannetpp_pairs_gt.py, 919 pairs, full raw maps) instead of the old map-screened 809 (>= 12 GT corr).
# SCANNET_SET=screened restores the 809.  `gt` holds every raw segment, so it is used only with PAIRS_TAG=all.
SCANNET_SET = os.environ.get("SCANNET_SET", "gt")
# ScanNet++ REFERENCE (Ruey 2026-11-05): the DEFAULT is the rendered-mesh reference, evaluation/pairs_gt/scannetpp_render
# (data_prep/indoor/scannetpp_render_lines.py --views virtual --n_views 240 + data_prep/indoor/build_scannetpp_pairs_ref.py): the same 948 pairs,
# query maps and GT poses, only r1/r2 and qi/ri differ (v102 strict 376 -> 429, evaluation/eval_spp_crease_vs_render_*.json).
# SCANNET_PAIRS=evaluation/pairs_gt/scannetpp restores the mesh-crease reference; used with SCANNET_SET=gt only.
# DEFAULT since 2026-11-08 (Ruey: "let's try to evaluate with q3200 in the future"): scannetpp_render_q3200 = the 948 render pairs with each
# query > 3200 lines replaced by its time halves / pieces (SLAM per part, GT-pose rule per part; evaluation/splp_linematch/assemble_q3200.py).
# DEFAULT since 2026-11-27 (Ruey: "let's ship the crease method"; a traditional geometric reference instead of render-then-segment):
# scannetpp_crease_q3200 = the same 1129 pairs, queries, GT poses and perp, reference = the laser-mesh crease lines
# (data_prep/common/build_lidar_maps_scannetpp_crease.py, evaluation/lidar_maps_scannetpp/<scene>__crease.npz), qi/ri recomputed
# (research/studies/unified_ref/build_pairs.py). 15% GT oracle, default solver: strict 897 vs render 929 (+71/-107 p .009 on 1125;
# evaluation/unified_ref/full_crease.log). SCANNET_PAIRS=evaluation/pairs_gt/scannetpp_render_q3200 = every number before 2026-11-27.
SCANNET_PAIRS = os.environ.get("SCANNET_PAIRS", "evaluation/pairs_gt/scannetpp_crease_q3200")

# Oxford Spires REFERENCE (Ruey 2026-11-05): the DEFAULT is test_data/spires/pairs_v1m -- the same 97 pairs, query maps and
# GT poses, reference = the TLS lines + the reference-only merge (test_data/spires/ref_v1m, data_prep/outdoor/build_pairs_ref.py;
# GT oracle 59 -> 75 /194, matcher at the floor on every reference, evaluation/ref_arms_matcher.json).  The files hold
# every raw segment (no PAIRS_TAG).  SPIRES_PAIRS= (empty) restores test_data/spires/pairs_best_cap4000[_<PAIRS_TAG>].
# SUBMAP references are cropped to the quarter's own GT trajectory box + 30 m (pairs_v1m_q30, Ruey 2026-11-05 "option 1":
# the walk_area rule applied per unit; submap ref median 7700 -> 4749 lines, GT kept 99.7%); pairs_v1m = whole-walk reference.
# Spires default = the q3200 submap cell (Ruey 2026-11-07, "let's work with this new submap cell in the future"): 15 m corridor
# reference (build_pairs_tube.py) and every query <= 3200 (6 quarters split in time halves, bodleian q3 in 3 pieces); 84 pairs.
# SPIRES_PAIRS=test_data/spires/pairs_v1m_q30 = the previous cell (30 m box reference, unsplit queries).
# Spires DEFAULT since 2026-11-23 (Ruey: "ship"): pairs_q3200_pr6k32 = the same 84 pairs, queries and GT poses with the reference
# re-extracted by the denser TLS detector (cloud_edges planar_r 0.06, k 32) and the 3200 LONGEST segments within 15 m of the walk
# (research/studies/spires_ref/, build_variant.py SELECT=length); 15% GT oracle on the 68 gated pairs strict 41 -> 56.
# SPIRES_PAIRS=test_data/spires/pairs_q3200 = the previous cell (all Spires numbers before 2026-11-23).
SPIRES_PAIRS = os.environ.get("SPIRES_PAIRS", "test_data/spires/pairs_q3200_pr6k32")

# spires_full DROPPED (Ruey 2026-11-07, "if full map can't fit just ditch it"): full-walk references stay > 3200 lines even in a
# 4 m corridor around the walk; SPIRES_FULL=1 restores the cell.
SPIRES = {"spires_submap": "pairs_best"}   # depth cells removed 2026-10-14
if os.environ.get("SPIRES_FULL") == "1":
    SPIRES["spires_full"] = "pairs"
SPACE = ["cad", "flash_same", "flash_cross"]          # mono_cross removed (Ruey 2026-10-14)


def lines_of(p):
    """(Pq, Pr) Plücker line sets the matcher and solver use for pair p: the prepared ones if load_pairs attached them,
    else the raw segments converted (callers building their own pair dicts keep their old behaviour)."""
    if "Pq" in p:
        return p["Pq"], p["Pr"]
    return segments_to_plucker(p["M"][:, :3], p["M"][:, 3:6]), segments_to_plucker(p["L"][:, :3], p["L"][:, 3:6])


# lines per map after preparation (Ruey 2026-11-03: 4000 = the training cap; was 5000, before that 6000); MERGED_CAP is the old name, still read
LINE_CAP = int(os.environ.get("LINE_CAP", os.environ.get("MERGED_CAP", "4000")))
MERGED_CAP = LINE_CAP
# ScanNet++ has its own cap (Ruey 2026-11-07, "for scannet we can adapt 3200"): on the 120 pairs whose query exceeds 3200 lines
# (no reference does; max 2502) 3200 vs 4000 was n.s. for v114 / v117 (evaluation/splp_linematch/eval_old_{3200,4000}.json).
# SCANNET_CAP overrides; every other cell uses LINE_CAP.
SCANNET_CAP = int(os.environ.get("SCANNET_CAP", "3200"))


def cell_cap(cell):
    return SCANNET_CAP if cell == "ScanNet++" else LINE_CAP


def cap_lines(P, key, cap=None):
    """Uniform draw of `cap` lines (seeded by `key`) when a map is above the cap; a no-op otherwise."""
    cap = LINE_CAP if cap is None else cap
    if len(P) <= cap:
        return P
    return P[np.sort(np.random.default_rng(zlib.crc32(key.encode())).choice(len(P), cap, replace=False))]


# The merge (prepare_lines) is ~90% of an evaluation's wall clock (2026-10-29: 51 + 76 min of a 2.3 h chain) and its
# output depends only on the pair's raw segments and the merge settings -- never on a checkpoint or the cap.  So each
# map's MERGED lines (before cap_lines) are cached under PREP_CACHE/<settings>/<cell>/<pid>.npz with a CRC of the raw
# segments, and the cap is applied on load: every MERGED_CAP reuses one merge, a changed pair file misses.
# PREP_CACHE= (empty) disables it.
PREP_CACHE = os.environ.get("PREP_CACHE", f"{R}/evaluation/prepared_cache")


def _prep_dir(protocol):
    return os.path.join(PREP_CACHE, f"{protocol}_{PAIRS_TAG or 'longest'}_ang5.0_dist0.02_mean_merged")   # = prepare_lines


def _merged(p, protocol):
    """The pair's two maps after prepare_lines, from the cache when it holds them for these raw segments."""
    if PREP_CACHE:
        crc = zlib.crc32(np.ascontiguousarray(p["M"]).tobytes(), zlib.crc32(np.ascontiguousarray(p["L"]).tobytes()))
        f = os.path.join(_prep_dir(protocol), p["cell"], f"{p['pid']}.npz")
        if os.path.exists(f):
            z = np.load(f)
            if int(z["crc"]) == crc:
                return z["Pq"], z["Pr"]
    Pq, Pr = segments_to_plucker(p["M"][:, :3], p["M"][:, 3:6]), segments_to_plucker(p["L"][:, :3], p["L"][:, 3:6])
    Pq, Pr = prepare_lines(Pq), prepare_lines(Pr)
    if PREP_CACHE:
        os.makedirs(os.path.dirname(f), exist_ok=True)
        tmp = f[:-4] + f".{os.getpid()}.tmp.npz"
        np.savez(tmp, Pq=Pq, Pr=Pr, crc=np.int64(crc))
        os.replace(tmp, f)
    return Pq, Pr


def _attach(pairs, protocol):
    for p in pairs:
        if protocol in ("legacy", "raw"):
            Pq, Pr = segments_to_plucker(p["M"][:, :3], p["M"][:, 3:6]), segments_to_plucker(p["L"][:, :3], p["L"][:, 3:6])
        else:
            Pq, Pr = _merged(p, protocol)
        if protocol != "legacy":
            c = cell_cap(p["cell"])
            Pq, Pr = cap_lines(Pq, f"{p['pid']}|q", c), cap_lines(Pr, f"{p['pid']}|r", c)
        p["Pq"], p["Pr"] = Pq, Pr
    return pairs


def load_pairs(protocol=None):
    protocol = protocol or PROTOCOL
    if protocol != "legacy":
        return _attach(_load_pairs_cap4000(), protocol)
    return _attach(_load_pairs_legacy(), protocol)


def _load_pairs_cap4000():
    pairs = []
    T500 = set(open(f"{R}/evaluation/real_train/test_scenes_top500.txt").read().split())
    gt_set = SCANNET_SET == "gt"
    if gt_set and PAIRS_TAG != "all":
        raise ValueError("SCANNET_SET=gt holds the full raw maps: use PAIRS_TAG=all or SCANNET_SET=screened")
    sn_dir = f"{R}/evaluation/pairs_{'gt' if gt_set else 'cap4000'}/scannetpp"
    if gt_set and SCANNET_PAIRS:
        sn_dir = SCANNET_PAIRS if os.path.isabs(SCANNET_PAIRS) else f"{R}/{SCANNET_PAIRS}"
    sp_dir = (SPIRES_PAIRS if os.path.isabs(SPIRES_PAIRS) else f"{R}/{SPIRES_PAIRS}") if SPIRES_PAIRS else None
    roots = [("ScanNet++", sn_dir)] + \
            [(c, f"{sp_dir or R + '/test_data/spires/pairs_best_cap4000'}/{c}") for c in SPIRES] + \
            [(f"space_{c}", f"{R}/test_data/space/pairs_best_cap4000/{c}") for c in SPACE]
    for cell, d in roots:
        for f in sorted(glob.glob(f"{d}/*.npz")):
            if not bool(np.load(f)["usable"]):
                continue
            if PAIRS_TAG and not (gt_set and cell == "ScanNet++") and not (sp_dir and cell in SPIRES):
                f = f.replace("/pairs_cap4000/", f"/pairs_cap4000_{PAIRS_TAG}/").replace(
                    "/pairs_best_cap4000/", f"/pairs_best_cap4000_{PAIRS_TAG}/")
            g = np.load(f)
            pid = os.path.basename(f)[:-4]
            pairs.append(dict(cell=cell, pid=pid, M=np.hstack([g["q1"], g["q2"]]).astype(float),
                              L=np.hstack([g["r1"], g["r2"]]).astype(float), s=float(g["s_gt"]),
                              Rg=np.asarray(g["R_gt"]), t=np.asarray(g["t_gt"]).reshape(3),
                              t500=(cell == "ScanNet++" and pid[:10] in T500)))
    return pairs


def _load_pairs_legacy():
    pairs = []
    T500 = set(open(f"{R}/evaluation/real_train/test_scenes_top500.txt").read().split())
    for p in pickle.load(open(f"{R}/evaluation/pairs_cache/nocloud_all.pkl", "rb"))["pairs"]:
        if p["cell"] != "ScanNet++":
            continue
        pairs.append(dict(cell="ScanNet++", pid=str(p["pid"]), M=np.asarray(p["M"], float),
                          L=np.asarray(p["L"], float), s=float(p["sg"]), Rg=np.asarray(p["Rg"]),
                          t=np.asarray(p["tg"]).reshape(3), t500=str(p["pid"])[:10] in T500))
    roots = [(c, f"{R}/test_data/spires/{d}/{c}") for c, d in SPIRES.items()] + \
            [(f"space_{c}", f"{R}/test_data/space/pairs_best/{c}") for c in SPACE]
    for cell, d in roots:
        for f in sorted(glob.glob(f"{d}/*.npz")):
            if not bool(np.load(f)["usable"]):
                continue
            g = np.load(f)
            pairs.append(dict(cell=cell, pid=os.path.basename(f)[:-4], M=np.hstack([g["q1"], g["q2"]]).astype(float),
                              L=np.hstack([g["r1"], g["r2"]]).astype(float), s=float(g["s_gt"]),
                              Rg=np.asarray(g["R_gt"]), t=np.asarray(g["t_gt"]).reshape(3), t500=False))
    return pairs


def forward_all(path, pairs, k=1000):
    from registration import load_matcher, match      # no input normalization: the matcher is Sim(3)-invariant
    dev = torch.device("cuda")
    if os.environ.get("GPU_MEM_FRAC"):
        torch.cuda.set_per_process_memory_fraction(float(os.environ["GPU_MEM_FRAC"]))
    if "@" in path:   # ckpt@model.py: load with another (self-contained) model file, e.g. v102 with ~/spn-narrow/lib/model.py
        import importlib.util
        path, mfile = path.split("@", 1)
        spec = importlib.util.spec_from_file_location("model_alt", os.path.expanduser(mfile))
        mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
        model = mod.load_matcher(path, dev)
    else:
        model = load_matcher(path, dev)
    out = {}
    for p in pairs:
        prob = match(model, *lines_of(p), dev)
        kk = min(k, prob.size)
        flat = np.argpartition(prob.ravel(), -kk)[-kk:]
        flat = flat[np.argsort(-prob.ravel()[flat])]
        r, q = np.unravel_index(flat, prob.shape)
        out[(p["cell"], p["pid"])] = (q, r, prob.ravel()[flat].astype(np.float32), prob.shape)
    del model
    torch.cuda.empty_cache()
    return out


def rot_err(Ra, Rb):
    return float(np.degrees(np.arccos(np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1, 1))))


def solve_pair(p, c, seeds):
    q, r, sc, shp = c
    P = np.zeros(shp)
    P[r, q] = sc
    p_q, p_r = lines_of(p)
    es = []
    for sd in range(seeds):
        try:
            Rm, t, s = solve_sim3(p_q, p_r, P, seed=sd, **solver_kwargs(p["cell"]))
            es.append((rot_err(np.asarray(Rm), p["Rg"]), abs(float(s) / p["s"] - 1) * 100,
                       float(np.linalg.norm(np.asarray(t).reshape(3) - p["t"]))))
        except Exception:
            es.append((180.0, 1e9, 1e9))
    A = np.array(es)
    return A[np.argsort(A[:, 0], kind="stable")[len(A) // 2]]


def summarise(A):
    A = np.asarray(A).reshape(-1, 3)
    return dict(n=int(len(A)), rmed=round(float(np.median(A[:, 0])), 2), rot5=int((A[:, 0] < 5).sum()),
                rot10=int((A[:, 0] < 10).sum()), strict=int(((A[:, 0] < 5) & (A[:, 1] < 10)).sum()),
                smed=round(float(np.median(A[:, 1])), 1))


# DEFAULT 0.3 since 2026-11-22 (Ruey); MAP_GATE=0 = every usable pair (all earlier numbers)
MAP_GATE = float(os.environ.get("MAP_GATE", "0.3"))
# Spires gate SEPARATE since 2026-11-27 (Ruey: "0.05 look the best, let's ship this one"): outdoors the TLS misses much of what SLAM
# sees (trees, far facades), so correct maps score 0.1-0.3; 0.3 dropped 16/84 pairs incl. 4 the 15% oracle solves. 0.05 drops only
# the 5 broken maps (scores 0.008-0.04; 0-3 GT or a flip): 79 pairs, oracle strict 60 (= ungated) vs 56 of 68 at 0.3.
# SPIRES_MAP_GATE=0.3 = the 2026-11-22..27 cell. MAP_GATE=0 still disables every gate.
SPIRES_MAP_GATE = float(os.environ.get("SPIRES_MAP_GATE", "0.05"))
_MAPQ = None


def _map_ok(p, gate):
    """MAP_GATE=g keeps a space / Spires pair only if its QUERY map has >= g of its lines on the true surface (CAD mesh /
    TLS) under the GT pose (Ruey 2026-11-22: a per-map filter, reference ignored). ScanNet++ is not gated."""
    global _MAPQ
    if _MAPQ is None:
        _MAPQ = json.load(open(f"{R}/test_data/query_map_quality.json"))
    if p["cell"].startswith("space"):
        return _MAPQ["space"]["__".join(p["pid"].split("__")[:2])] >= gate
    if p["cell"].startswith("spires"):
        return _MAPQ["spires"][p["pid"]] >= SPIRES_MAP_GATE
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", action="append", required=True, help="tag=path")
    ap.add_argument("--seeds", type=int, default=11)
    ap.add_argument("--out", default=f"{R}/evaluation/eval_matchers_real.json")
    a = ap.parse_args()
    pairs = load_pairs()
    if os.environ.get("CELLS"):   # e.g. CELLS=ScanNet++,spires  (substring match on the cell name)
        keep = os.environ["CELLS"].split(",")
        pairs = [p for p in pairs if any(k in p["cell"] for k in keep)]
    if MAP_GATE > 0:   # per-QUERY-map accuracy gate (space / Spires; data_prep/common/query_map_quality.py)
        pairs = [p for p in pairs if _map_ok(p, MAP_GATE)]
    cells = list(dict.fromkeys(p["cell"] for p in pairs))
    print(f"[{time.strftime('%T')}] {len(pairs)} pairs: " + ", ".join(f"{c} {sum(p['cell'] == c for p in pairs)}"
                                                                      for c in cells), flush=True)
    res = dict(when=time.strftime("%F %T"), seeds=a.seeds, solver=f"solve_sim3, SOLVER_PRESET={SOLVER_PRESET}", models={})
    for spec in a.ckpt:
        tag, path = spec.split("=", 1)
        t0 = time.time()
        C = forward_all(path, pairs)
        rows = {(p["cell"], p["pid"]): solve_pair(p, C[(p["cell"], p["pid"])], a.seeds) for p in pairs}
        m = dict(ckpt=path, cells={})
        for c in cells:
            m["cells"][c] = summarise([rows[(p["cell"], p["pid"])] for p in pairs if p["cell"] == c])
        m["cells"]["ScanNet++ TEST500"] = summarise([rows[(p["cell"], p["pid"])] for p in pairs
                                                    if p["cell"] == "ScanNet++" and p["t500"]])
        m["per_pair"] = {f"{k[0]}|{k[1]}": v.tolist() for k, v in rows.items()}
        res["models"][tag] = m
        print(f"[{time.strftime('%T')}] {tag} done in {time.time() - t0:.0f}s", flush=True)
        json.dump(res, open(a.out, "w"), indent=1)
    order = [c for c in ["ScanNet++", "ScanNet++ TEST500"] if "ScanNet++" in cells] + [c for c in cells if c != "ScanNet++"]
    print(f"\n{'cell':22s}" + "".join(f"{t:>34s}" for t in res["models"]))
    print(f"{'':22s}" + "".join(f"{'n  Rmed  <5  <10 strict':>34s}" for _ in res["models"]))
    for c in order:
        line = f"{c:22s}"
        for t, m in res["models"].items():
            s = m["cells"][c]
            line += f"{s['n']:>8d} {s['rmed']:7.2f} {s['rot5']:4d} {s['rot10']:4d} {s['strict']:6d}  "
        print(line)


if __name__ == "__main__":
    main()
