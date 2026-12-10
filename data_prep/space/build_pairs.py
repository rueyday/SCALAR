"""Build the spacecraft-cell registration pairs (all three cases).

    python data_prep/space/build_pairs.py [--perp 0.15] [--cap 1500]

Inputs per sequence <model>__<pass> (pass A/B):
  test_data/space/seq/<seq>/gt_tum.txt         camera -> body frame G
  test_data/space/mono/<seq>.db                Structure-PLP-SLAM mono map
  test_data/space/ref/<model>__cad.npz         CAD crease+boundary lines (G)
  test_data/space/ref/<seq>__flash.npz         simulated flash-LiDAR lines (G)

Cases (query is ALWAYS a mono map; GT maps query -> reference, x_ref = s R x_q + t):
  cad          mono(P)  -> CAD(model)                 model-to-map
  flash_same   mono(P)  -> flash(P)   same pass, co-mounted sensor (KITTI-like)
  flash_cross  mono(P)  -> flash(P')  other pass: other viewpoints AND sun

GT: each mono map's own Sim(3) to G from its keyframe poses vs the rendered
camera poses (rotation-aware `align_to_gt`, as ScanNet++).

FRONT-ENDS (--frontend): splp (Structure-PLP-SLAM, written to pairs/) or
sfm_<detector> (SfM poses + multi-view line triangulation from
the SfM front-end (deleted 2026-11-24; tools now in research/studies/sfm_frontend/), written to pairs_sfm_<detector>/), or best
= the first map of FRONTEND_ORDER whose GT pose is valid (written to pairs_best/;
the name is kept because the evaluators read pairs_best_cap4000).  FRONTEND_ORDER
= Structure-PLP-SLAM ONLY (Ruey 2026-11-01: one front-end for every cell, as
ScanNet++): the stock map (63 valid of 110), then tuned SLAM runs
(data_prep/space/run_mono_variants.py: easyinit, lowtex, stock retry).  SfM+LSD is denser where it works (Hubble 16,048 vs
420 lines) and would add 31 more sequences, but it is a second front-end.
Until 2026-11-01 `best` picked, among SLAM and SfM, the map with the most lines
within 10 cm of the CAD mesh, which looked at the reference.

Output test_data/space/pairs/<case>/<pid>.npz in the KITTI-npz layout that
`tools/baseline_tables.kitti_npz` reads (q1,q2,r1,r2,s_gt,R_gt,t_gt), plus qi/ri
(GT correspondences, `gt_corr` 10 deg / perp / 0.3 overlap, computed in the
REFERENCE frame), and test_data/space/pairs/index.json with every
map's screen stats.  `usable` = the query map's GT pose is valid (the ScanNet++
rule, `pose_valid`: >= 10 keyframes matched, median keyframe-orientation residual
<= MAX_ROT_RES, median centre error <= MAX_ATE_REL x GT trajectory extent, >= 1
line) AND the reference has >= 8 lines.
Unusable pairs are written too (flagged) so the filter is visible, not silent.

INCLUSION BY GT POSE ONLY (Ruey 2026-11-01, as the ScanNet++ cell): until then a
map also needed >= 12 GT correspondences to the CAD reference and a pair >= 12
of its own -- a selection on whether matching could possibly work.  GT
correspondences and the null ratio are still computed and stored (corr,
ratio_pass), never used as a gate.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), d) for d in ('data_prep/common',)]   # repo layout 2026-11-06
from space_common import MIN_CORR, MIN_RATIO, align_to_gt, apply, gt_corr, load_gt, read_db, screen  # noqa: E402

R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SP = f"{R}/test_data/space"
OUT = f"{SP}/pairs"   # set in main(): pairs/ for the SLAM front-end, pairs_<frontend>/ otherwise
CHOSEN = {}           # --frontend best: which front-end each sequence's map came from
FRONTEND_ORDER = ("splp", "splp_easyinit", "splp_lowtex", "splp_retry")   # SLAM only (Ruey 2026-11-01): stock, then
# the tuned runs of data_prep/space/run_mono_variants.py (test_data/space/mono_<variant>/), as ScanNet++ MAP_DIRS
# GT-pose validity = data_prep/indoor/build_scannetpp_pairs_gt.py (Ruey 2026-11-01).  Replaced an absolute ATE <= 0.5 m gate.
MAX_ROT_RES, MAX_ATE_REL = 10.0, 0.10


def pose_valid(seq, mp):
    """-> (ok, align_to_gt result or None, rot_res_med, ate_rel): the ScanNet++ GT-pose rule for one map."""
    P, ts, C, Rwc = mp
    gtp = f"{SP}/seq/{seq}/gt_tum.txt"
    al = align_to_gt(ts, C, gtp, Rwc=Rwc) if len(ts) else None
    if al is None:
        return False, None, float("nan"), float("nan")
    gts, gpos, gR = load_gt(gtp)
    i = np.clip(np.searchsorted(gts, ts), 1, len(gts) - 1)
    i = np.where(np.abs(gts[i - 1] - ts) <= np.abs(gts[i] - ts), i - 1, i)
    m = np.abs(gts[i] - ts) < 0.05
    rot_res = float(np.median([np.degrees(np.arccos(np.clip((np.trace((al[1] @ A).T @ B) - 1) / 2, -1, 1)))
                               for A, B in zip(Rwc[m], gR[i[m]])]))
    ate_rel = al[3] / max(float(np.linalg.norm(gpos.max(0) - gpos.min(0))), 1e-9)
    return bool(rot_res <= MAX_ROT_RES and ate_rel <= MAX_ATE_REL and len(P) > 0), al, rot_res, ate_rel


def longest(X, cap):
    if len(X) <= cap:
        return X
    return X[np.argsort(-np.linalg.norm(X[:, 3:6] - X[:, :3], axis=1))[:cap]]


def save(case, pid, Q, L, s, Rm, t, perp_ref, meta, usable_map):
    qi, ri = gt_corr(apply(Q, s, Rm, t), L, perp=perp_ref)
    usable = bool(usable_map and len(L) >= 8)            # no GT-correspondence minimum (Ruey 2026-11-01)
    os.makedirs(f"{OUT}/{case}", exist_ok=True)
    np.savez_compressed(f"{OUT}/{case}/{pid}.npz",
                        q1=Q[:, :3], q2=Q[:, 3:6], r1=L[:, :3], r2=L[:, 3:6],
                        s_gt=s, R_gt=Rm, t_gt=t, qi=qi, ri=ri, perp=perp_ref, usable=usable)
    return dict(case=case, pid=pid, n_q=int(len(Q)), n_r=int(len(L)), n_corr=int(len(qi)),
                s_gt=float(s), usable=usable, **meta)


def load_map(seq, frontend):
    """-> (lines, keyframe ts, centres, Rwc) or None.  splp = Structure-PLP-SLAM .db;
    sfm_<detector> = the SfM front-end (deleted 2026-11-24; tools now in research/studies/sfm_frontend/) output (lines + SfM poses)."""
    if frontend.startswith("splp"):
        db = f"{SP}/mono/{seq}.db" if frontend == "splp" else f"{SP}/mono_{frontend[5:]}/{seq}.db"
        return read_db(db, with_rot=True) if os.path.exists(db) else None
    if frontend == "best":
        # FIXED order, judged by GT-pose validity only; nothing looks at the reference.  With no valid map the last
        # existing one is returned (and flagged REJECT by main) so its failure stays visible in the index.
        last = None
        for fe in FRONTEND_ORDER:
            mp = load_map(seq, fe)
            if mp is None:
                continue
            last = (mp, fe)
            if pose_valid(seq, mp)[0]:
                break
        if last is None:
            return None
        CHOSEN[seq] = last[1]
        return last[0]
    from scipy.spatial.transform import Rotation
    det = frontend.split("_", 1)[1]
    f, pz = f"{SP}/sfm/{seq}/lines_{det}.npz", f"{SP}/sfm/{seq}/poses_tum.txt"
    if not (os.path.exists(f) and os.path.exists(pz)):
        return None
    rows = np.loadtxt(pz, comments="#").reshape(-1, 8)
    return (np.load(f)["lines"].reshape(-1, 6), rows[:, 0], rows[:, 1:4],
            Rotation.from_quat(rows[:, 4:8]).as_matrix())


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--perp", type=float, default=0.15)
    ap.add_argument("--cap", type=int, default=1500)
    ap.add_argument("--frontend", default="splp", help="splp | sfm_lsd | best (fixed order FRONTEND_ORDER)")
    a = ap.parse_args()
    OUT = f"{SP}/pairs" if a.frontend == "splp" else f"{SP}/pairs_{a.frontend}"
    OUT += f"_cap{a.cap}" if a.cap != 1500 else ""          # --frontend best --cap 4000 -> pairs_best_cap4000

    maps = {}
    for seqdir in sorted(glob.glob(f"{SP}/seq/*__[A-Z]")):
        seq = os.path.basename(seqdir)
        model, pas = seq.split("__")
        st = dict(seq=seq, model=model, pas=pas)
        mp = load_map(seq, a.frontend)
        if seq in CHOSEN:
            st["frontend"] = CHOSEN[seq]
        if mp is None:
            maps[seq] = dict(st, status="no map")
            continue
        P, ts, C, Rwc = mp
        ok, al, rot_res, ate_rel = pose_valid(seq, mp)
        if al is None or not len(P):
            maps[seq] = dict(st, status="no lines" if not len(P) else "no GT overlap", lines=int(len(P)), kf=int(len(ts)))
            continue
        s, Rm, t, ate, nkf = al
        L = np.load(f"{SP}/ref/{model}__cad.npz")["lines"]
        sc = screen(apply(P, s, Rm, t), L, a.perp)          # recorded, never a gate
        maps[seq] = dict(st, status="OK" if ok else "REJECT", lines=int(len(P)), kf=int(len(ts)),
                         ate=ate, ate_rel=ate_rel, rot_res_med=rot_res, n_kf_matched=nkf,
                         ratio_pass=bool(sc["ratio"] > MIN_RATIO), **sc,
                         _P=longest(P, a.cap), _al=(s, Rm, t))

    rows = []
    for seq, m in maps.items():
        if "_P" not in m:
            continue
        Q, (s, Rm, t), model = m["_P"], m["_al"], m["model"]
        meta = dict(query=seq, query_status=m["status"], query_ate=m["ate"])
        ok = m["status"] == "OK"
        cad = longest(np.load(f"{SP}/ref/{model}__cad.npz")["lines"], a.cap)
        rows.append(save("cad", seq, Q, cad, s, Rm, t, a.perp, dict(meta, ref=f"{model}__cad"), ok))
        # every pass with a flash reference (Ruey 2026-11-01: 4 passes per model, flash_cross = all other passes)
        for fl in sorted(glob.glob(f"{SP}/ref/{model}__?__flash.npz")):
            other = os.path.basename(fl)[len(model) + 2]
            case = "flash_same" if other == m["pas"] else "flash_cross"
            L = longest(np.load(fl)["lines"], a.cap)
            rows.append(save(case, f"{seq}__to__{other}", Q, L, s, Rm, t, a.perp,
                             dict(meta, ref=f"{model}__{other}__flash"), ok))
        # mono_cross (mono A -> mono B) REMOVED 2026-10-14 (Ruey: RGB -> RGB does not make sense
        # for the cross-modal claim); recover from git history if ever needed.

    clean = {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")} for k, v in maps.items()}
    os.makedirs(OUT, exist_ok=True)
    json.dump(dict(frontend=a.frontend, perp=a.perp, cap=a.cap, maps=clean, pairs=rows),
              open(f"{OUT}/index.json", "w"), indent=1, default=float)
    for seq, m in clean.items():
        print(f"{seq:45s} {m['status']:14s} lines {m.get('lines', 0):5d} ate {m.get('ate', float('nan')):.3f} "
              f"ratio {m.get('ratio', float('nan')):.2f} corr {m.get('corr', 0)}")
    for case in ("cad", "flash_same", "flash_cross"):
        rr = [r for r in rows if r["case"] == case]
        print(f"{case:12s} pairs {len(rr):3d}  usable {sum(r['usable'] for r in rr):3d}  "
              f"median corr {np.median([r['n_corr'] for r in rr]) if rr else 0:.0f}")


if __name__ == "__main__":
    main()
