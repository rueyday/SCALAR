#!/usr/bin/env python3
"""
eval_registration_gt.py
=======================
Registration benchmark with GROUND-TRUTH SIM(3) error reporting.

For every 7-Scenes mono sequence, register the mono line map onto a
metric reference (the scene's RGBD SLAM map, or the scene mesh line map)
and compare the estimated SIM(3) against ground truth:

  GT mono->metric transform:
    * mesh ref : Umeyama SIM(3) of mono keyframe centres onto gt_tum.txt
                 (the mesh lives in the GT world frame).
    * rgbd ref : T_gt_rgbd^-1  o  T_gt_mono  — both maps aligned to GT,
                 then composed, because the RGBD map has its own SLAM frame.

  Reported per sequence:
    scale err %   |s_est - s_gt| / s_gt
    rot err deg   angle(R_est R_gt^T)
    kfc RMSE m    RMSE between est- and gt-transformed mono keyframe centres

Usage:
  python tools/eval_registration_gt.py \
      --checkpoint third_party/ScalePluckerNet/output/.../best_val_checkpoint.pth \
      --ref rgbd --scenes chess,fire,heads,office,pumpkin
"""

import argparse
import glob
import os
import sys

import msgpack
import numpy as np
import torch
from easydict import EasyDict as edict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPN = os.path.join(ROOT, "third_party/ScalePluckerNet")
sys.path.insert(0, os.path.join(SPN, "PlueckerNet"))
sys.path.insert(0, SPN)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:                                   # naive baseline removed from the compact solver
    from lib.sim3_solver import ransac_sim3
except ImportError:
    ransac_sim3 = None                 # only used by the --naive path (not the shipped register)
from lib.utils import load_model
from analyze_real_noise import (load_gt_tum, load_keyframes, load_segments,
                                read_db, umeyama_sim3)

BASE = os.path.join(ROOT, "test_data", "7scenes")


def _attic_import(name):
    """Legacy ablation solvers (ModeSolver, solve_two_stage) live in
    attic/solver_modes.py since the 2026-07-12 consolidation of the
    shipped solver into lib/sim3_solver.py."""
    import importlib
    attic = os.path.join(ROOT, "attic")
    if attic not in sys.path:
        sys.path.insert(0, attic)
    return getattr(importlib.import_module("solver_modes"), name)


def gt_alignment(db, gt_path, max_rmse):
    """Umeyama SIM(3) of a map's keyframe centres onto its gt_tum.txt.

    Returns (s, R, t, rmse) or (None, reason)."""
    kf_ts, kf_c = load_keyframes(db)
    if len(kf_ts) < 8:
        return None, f"only {len(kf_ts)} keyframes"
    gt_ts, gt_p = load_gt_tum(gt_path)
    idx = np.searchsorted(gt_ts, kf_ts).clip(0, len(gt_ts) - 1)
    idx_lo = (idx - 1).clip(0)
    pick = np.where(np.abs(gt_ts[idx_lo] - kf_ts)
                    < np.abs(gt_ts[idx] - kf_ts), idx_lo, idx)
    ok = np.abs(gt_ts[pick] - kf_ts) < 0.02
    if ok.sum() < 8:
        return None, f"only {ok.sum()} timestamp matches"
    s, R, t = umeyama_sim3(kf_c[ok], gt_p[pick][ok])
    aligned = (s * (R @ kf_c[ok].T)).T + t
    rmse = float(np.sqrt(((aligned - gt_p[pick][ok]) ** 2).sum(1).mean()))
    if rmse > max_rmse:
        return None, f"align RMSE {rmse:.2f} m (SLAM failed/drifted)"
    return (s, R, t, rmse, kf_c[ok]), None


def compose_gt(mono_al, rgbd_al):
    """GT mono->rgbd SIM(3) from the two per-map GT alignments."""
    s_m, R_m, t_m = mono_al[:3]
    s_r, R_r, t_r = rgbd_al[:3]
    s = s_m / s_r
    R = R_r.T @ R_m
    t = R_r.T @ (t_m - t_r) / s_r
    return s, R, t


def segments_to_plucker(p1, p2):
    d = p2 - p1
    ln = np.linalg.norm(d, axis=1, keepdims=True)
    d = d / ln
    m = np.cross((p1 + p2) * 0.5, d)
    pl = np.concatenate([m, d], axis=1).astype(np.float32)
    if bool(int(os.environ.get('CANON', '0'))):
        # LEGACY PATH ONLY (eval_kitti_submap / eval_kitti_sim3solver). The
        # shipped matcher input is Sim3Solver.matcher_input(canon=...), which
        # applies this canon itself in the correct order (canon BEFORE the
        # whitening std). One definition, imported — never re-implemented.
        from lib.sim3_solver import canonicalize_sign
        pl = canonicalize_sign(pl)
    return pl


def load_network(ckpt_path, device, dual_knn=None):
    # dual_knn: moment-space KNN graph (Phase-4 arch). None -> auto-detect
    # from the DUAL_KNN env var (so bench/KITTI runners can flip it per-ckpt).
    # load to CPU first, then move only the model to device — avoids pulling the
    # full checkpoint (incl. optimizer states) onto the GPU (OOM when the GPU is
    # busy, e.g. a concurrent training run).
    state = torch.load(ckpt_path, weights_only=False, map_location='cpu')
    ck_cfg = dict(state.get('config', {}) or {})
    # Read arch flags from the CHECKPOINT's own config so the architecture always
    # matches how it was trained. (A sign-invariant checkpoint loaded into a
    # sign-variant model silently drops the sign-even embedding via strict=False
    # and runs broken — the SIGN_INV=0 default previously crippled every
    # sign_inv=True checkpoint.) Env vars only override when the ckpt is silent.
    def _flag(key, env):
        if key in ck_cfg:
            return bool(ck_cfg[key])
        v = os.environ.get(env)
        return bool(int(v)) if v is not None else False
    if dual_knn is None:
        dual_knn = _flag('dual_knn', 'DUAL_KNN')
    sign_inv = _flag('sign_inv', 'SIGN_INV')
    dustbin = _flag('dustbin', 'DUSTBIN')
    geo_edge = _flag('geo_edge', 'GEO_EDGE')
    geo_knn = _flag('geo_knn', 'GEO_KNN')
    graff_knn = _flag('graff_knn', 'GRAFF_KNN')
    attn_heads = int(ck_cfg.get('attn_heads', 4))
    # SIGN HANDLING (shipped 2026-08-21): the hemisphere canon replaced the
    # sign-even embedding. A checkpoint uses exactly one of them, so canon is
    # the complement of sign_inv unless the ckpt records it explicitly. This is
    # attached to the model and MUST be passed to Sim3Solver.matcher_input():
    # canon-trained weights fed un-canonicalized lines (or v19 fed canonicalized
    # ones) is a silent train/test mismatch that scores garbage.
    canon = bool(ck_cfg['canon']) if 'canon' in ck_cfg else (not sign_inv)
    # architecture size from the checkpoint's own config (so 256ch/16-layer
    # models like v20 load correctly, not just the v19 128ch/12-layer default)
    net_nchannel = int(ck_cfg.get('net_nchannel', 128))
    gnn_layers = list(ck_cfg.get('GNN_layers') or (['self', 'cross'] * 6))
    cfg = edict(dict(
        model='KNNContextNormNet', net_depth=len(gnn_layers), net_nchannel=net_nchannel,
        GNN_layers=gnn_layers, net_gcnorm=True, net_batchnorm=True,
        net_topK=2000, net_lambda=0.1, net_maxiter=30, net_knn=10,
        in_channel=6, normalize_n_lines=200, normalize_n_inliers=60,
        gpu_inds=0, use_gpu=torch.cuda.is_available(), dual_knn=dual_knn,
        sign_inv=sign_inv, dustbin=dustbin, geo_edge=geo_edge,
        geo_knn=geo_knn, graff_knn=graff_knn, attn_heads=attn_heads,
    ))
    Model = load_model('PluckerNetKnn')
    model = Model(cfg).to(device)
    model.canon = canon
    missing, unexpected = model.load_state_dict(
        state.get("state_dict", state), strict=False)
    if unexpected:            # checkpoint weights the model has no slot for = arch mismatch
        print(f"  [WARN] {len(unexpected)} unexpected keys (arch mismatch?): "
              f"{unexpected[:3]}...")
    model.eval()
    print(f"Checkpoint: {ckpt_path}\n"
          f"  epoch={state.get('epoch', '?')}  "
          f"best_val={state.get('best_val', float('nan')):.2f}%  "
          f"sign_inv={sign_inv}  dual_knn={dual_knn}  "
          f"nch={net_nchannel}  layers={len(gnn_layers)}")
    return model


def register(p_mono, p_metric, model, device, args, return_matches=False,
             q_ends=None, r_ends=None):
    """Network correspondences + solver. Returns (s,R,t,ic,k).

    args.solver == 'modes' uses the decoupled rotation-mode solver
    (lib/solver_modes.py) instead of max-inlier RANSAC — requires the
    aligned segment endpoints q_ends=(q1,q2), r_ends=(r1,r2). Its 'ic'
    return is int(100 * segment score), not an inlier count.

    Input order matches training: net(plucker1=metric reference,
    plucker2=mono query), both normalized by the QUERY moment std.
    The mono cloud is tried at several pre-scales (mono SLAM scale is
    arbitrary; keeping the effective scale near the training median helps);
    the hypothesis with the most RANSAC inliers wins.

    If return_matches=True, also returns (i_qry, i_ref, inlier_mask): the
    original-index correspondences the winning hypothesis used, and which
    of those RANSAC counted as inliers under the final pose.
    """
    use_modes = getattr(args, "solver", "ransac") == "modes"
    # the mode solver handles scale itself (extent-ratio prior band) — no
    # prescale hypotheses needed, candidates from a single prescale-1 pass
    prescales = [1.0] if use_modes else \
        [float(f) for f in args.prescales.split(",")]
    best = (-1, None, None, None, None, None, None)
    for f in prescales:
        p_q = p_mono.copy()
        p_q[:, :3] *= f                        # scaling segments scales moments
        std_n = float((p_metric if args.v3_order else p_q)[:, :3].std()) + 1e-6
        def _norm(p):
            n = p.copy(); n[:, :3] /= std_n; return n
        t_ref = torch.from_numpy(_norm(p_metric)[None]).to(device)
        t_qry = torch.from_numpy(_norm(p_q)[None]).to(device)
        with torch.no_grad():
            if args.v3_order:
                prob, _, _ = model(t_qry, t_ref)   # (1, n_qry, n_ref)
            else:
                prob, _, _ = model(t_ref, t_qry)   # (1, n_ref, n_qry)
        k = min(args.topk, p_q.shape[0] * p_metric.shape[0])
        _, flat = torch.topk(prob.flatten(start_dim=-2), k=k, dim=-1)
        a = (flat // prob.size(-1))[0].cpu().numpy()
        b = (flat % prob.size(-1))[0].cpu().numpy()
        i_qry, i_ref = (a, b) if args.v3_order else (b, a)
        pl_q, pl_r = p_q[i_qry].T, p_metric[i_ref].T

        if use_modes:
            ModeSolver = _attic_import("ModeSolver")
            solver = ModeSolver(q_ends, r_ends)
            s, R, t, score = solver.solve(i_qry, i_ref)
            if s is not None:
                best = (int(score * 100), s, R, t, i_qry, i_ref,
                        np.ones(len(i_qry), bool))
            break

        if getattr(args, "solver", "ransac") == "twostage":
            solve_two_stage = _attic_import("solve_two_stage")
            s, R, t, ic = solve_two_stage(pl_q, pl_r,
                                          g24_thresh=args.threshold)
            if s is not None and ic > best[0]:
                best = (ic, s * f, R, t, i_qry, i_ref,
                        np.ones(len(i_qry), bool))
            continue

        for run_i in range(args.n_runs):
            R, t, s, mask, ic = ransac_sim3(pl_q, pl_r, n_iter=args.n_iter,
                                            inlier_threshold=args.threshold,
                                            seed=run_i)
            if ic > best[0] and s is not None and s > 0:
                best = (ic, s * f, R, t, i_qry, i_ref, mask)
    ic, s, R, t, i_qry, i_ref, mask = best
    result = (s, R, np.asarray(t).reshape(3) if t is not None else None, ic, args.topk)
    if return_matches:
        result = result + (i_qry, i_ref, mask)
    return result


def rot_err_deg(R_est, R_gt):
    c = (np.trace(R_est @ R_gt.T) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--solver", choices=["ransac", "modes", "twostage"],
                    default="ransac",
                    help="'modes' = decoupled rotation-mode solver with "
                         "segment verification; 'twostage' = plain "
                         "rotation-then-(t,s) consensus, no modes/ICP/"
                         "segments (lib/solver_modes.py)")
    ap.add_argument("--ref", choices=["rgbd", "mesh"], default="rgbd")
    ap.add_argument("--scenes", default="chess,fire,heads,office,pumpkin")
    ap.add_argument("--threshold", type=float, default=0.2)
    ap.add_argument("--n_iter", type=int, default=2000)
    ap.add_argument("--n_runs", type=int, default=10)
    ap.add_argument("--topk", type=int, default=200)
    ap.add_argument("--len-percentile", type=int, default=40)
    ap.add_argument("--max_ref", type=int, default=0,
                    help="random-subsample reference cloud to this many lines (0 = off)")
    ap.add_argument("--max_query", type=int, default=400,
                    help="random-subsample query cloud to this many lines (0 = off)")
    ap.add_argument("--prescales", default="1,0.3333",
                    help="comma-separated query pre-scale hypotheses")
    ap.add_argument("--v3_order", action="store_true",
                    help="synthetic-v3 native convention: net(query, ref), "
                         "normalize both clouds by the REFERENCE moment std")
    ap.add_argument("--max-align-rmse", type=float, default=0.30)
    args = ap.parse_args()

    device = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
    model = load_network(args.checkpoint, device)
    print(f"ref={args.ref}  threshold={args.threshold}  "
          f"len_pct={args.len_percentile}  topk={args.topk}  "
          f"runs x iters = {args.n_runs} x {args.n_iter}\n")

    rows = []
    for scene in args.scenes.split(","):
        scene_dir = os.path.join(BASE, scene)

        # ── metric reference ────────────────────────────────────────────
        if args.ref == "mesh":
            mesh_db = os.path.join(BASE, "mesh", f"{scene}_mesh.db")
            m1, m2 = load_segments(read_db(mesh_db), min_nfnd=0,
                                   len_percentile=args.len_percentile)
            p_metric = segments_to_plucker(m1, m2)
            r_ends = (m1, m2)
            rgbd_al = None
        else:
            rgbd_dbs = sorted(glob.glob(os.path.join(scene_dir, "*_rgbd.db")))
            if not rgbd_dbs:
                print(f"[skip] {scene}: no rgbd db")
                continue
            rgbd_db_path = rgbd_dbs[0]
            rgbd_seq = os.path.basename(rgbd_db_path).replace("_rgbd.db", "")
            rgbd_gt = os.path.join(scene_dir, rgbd_seq, "gt_tum.txt")
            rgbd_db = read_db(rgbd_db_path)
            rgbd_al, why = gt_alignment(rgbd_db, rgbd_gt, args.max_align_rmse)
            if rgbd_al is None:
                print(f"[skip] {scene}: rgbd map {why}")
                continue
            r1, r2 = load_segments(rgbd_db, len_percentile=args.len_percentile)
            p_metric = segments_to_plucker(r1, r2)
            r_ends = (r1, r2)

        if args.max_ref and p_metric.shape[0] > args.max_ref:
            keep = np.random.default_rng(0).choice(
                p_metric.shape[0], args.max_ref, replace=False)
            p_metric = p_metric[keep]
            r_ends = (r_ends[0][keep], r_ends[1][keep])

        # ── mono sequences ──────────────────────────────────────────────
        for mono_path in sorted(glob.glob(os.path.join(scene_dir, "*_mono.db"))):
            seq = os.path.basename(mono_path).replace("_mono.db", "")
            label = f"{scene}/{seq}"
            gt_path = os.path.join(scene_dir, seq, "gt_tum.txt")
            if not os.path.exists(gt_path):
                print(f"{label:<22} SKIP  no gt_tum.txt")
                continue
            mono_db = read_db(mono_path)
            mono_al, why = gt_alignment(mono_db, gt_path, args.max_align_rmse)
            if mono_al is None:
                print(f"{label:<22} SKIP  {why}")
                continue

            if args.ref == "mesh":
                s_gt, R_gt, t_gt = mono_al[:3]
            else:
                s_gt, R_gt, t_gt = compose_gt(mono_al, rgbd_al)

            q1, q2 = load_segments(mono_db, len_percentile=args.len_percentile)
            if len(q1) < 10:
                print(f"{label:<22} SKIP  only {len(q1)} lines")
                continue
            p_mono = segments_to_plucker(q1, q2)
            if args.max_query and p_mono.shape[0] > args.max_query:
                keep = np.random.default_rng(1).choice(
                    p_mono.shape[0], args.max_query, replace=False)
                p_mono = p_mono[keep]
                q1, q2 = q1[keep], q2[keep]   # keep endpoints row-aligned

            s, R, t, ic, k = register(p_mono, p_metric, model, device, args,
                                      q_ends=(q1, q2), r_ends=r_ends)
            if s is None or ic < 3:
                print(f"{label:<22} FAILED  ic={max(ic, 0)}/{k}")
                rows.append((label, None))
                continue

            se = abs(s - s_gt) / s_gt * 100
            re = rot_err_deg(R, R_gt)
            te = float(np.linalg.norm(t - np.asarray(t_gt).reshape(3)))
            kfc = mono_al[4]
            est_c = (s * (R @ kfc.T)).T + t
            gt_c = (s_gt * (R_gt @ kfc.T)).T + t_gt
            rmse = float(np.sqrt(((est_c - gt_c) ** 2).sum(1).mean()))
            rows.append((label, dict(s=s, s_gt=s_gt, se=se, re=re, te=te,
                                     rmse=rmse, ic=ic, k=k)))
            print(f"{label:<22} s={s:6.3f} (gt {s_gt:5.3f})  "
                  f"s_err={se:6.1f}%  rot_err={re:7.2f}°  t_err={te:6.3f}m  "
                  f"kfcRMSE={rmse:6.3f}m  ic={ic:>3}/{k}")

    good = [r for _, r in rows if r is not None]
    print(f"\n{'=' * 66}")
    print(f"SUMMARY  ({len(good)}/{len(rows)} registered, ref={args.ref}, "
          f"thr={args.threshold})")
    if good:
        for name, key, unit in (("scale err", "se", "%"),
                                ("rot err", "re", "°"),
                                ("trans err", "te", "m"),
                                ("kfc RMSE", "rmse", "m")):
            v = np.array([g[key] for g in good])
            print(f"  {name:<10} median={np.median(v):7.2f}{unit}   "
                  f"mean={v.mean():7.2f}{unit}   P90={np.percentile(v, 90):7.2f}{unit}")
        succ = [g for g in good if g["se"] < 10 and g["re"] < 10]
        print(f"  success (<10% scale err AND <10° rot err): "
              f"{len(succ)}/{len(rows)}")
        succ_p = [g for g in good if g["se"] < 10 and g["re"] < 5]
        print(f"  paper success (<10% scale err AND <5° rot err): "
              f"{len(succ_p)}/{len(rows)}")


if __name__ == "__main__":
    main()
