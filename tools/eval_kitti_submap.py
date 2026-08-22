#!/usr/bin/env python3
"""
eval_kitti_submap.py — submap localization stress test: register a ~25%
contiguous segment of the KITTI camera line map, expressed in its OWN
scrambled local frame (random rotation + translation + scale, simulating a
scale-ambiguous standalone mono session), against the FULL LiDAR line map.

This is the motivating use case (localize a short drive inside a prior
LiDAR map) and a genuine stress test: partial coverage breaks the
extent-ratio scale prior that full-map pairs satisfy.

Usage: eval_kitti_submap.py <ckpt> [--seqs 06,07] [--quarters 4]
       [--ref lidarv3] [--scale 2.0] [--corridor 40]
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, 'tools'); sys.path.insert(0, 'third_party/ScalePluckerNet')
from analyze_real_noise import load_segments, quat_to_R, read_db
from eval_kitti_registration import load_kitti_gt, umeyama_sim3
from eval_registration_gt import load_network, rot_err_deg, segments_to_plucker
from lib.sim3_solver import Sim3Solver

BASE = 'test_data/kitti'


def submap_segments(db, kf_ids, min_nfnd=3, min_len=0.01, len_percentile=40,
                    return_ref=False):
    """Line segments of a submap, built from that span's keyframes ALONE.

    A submap has to be exactly what a standalone session would have produced,
    so nothing here may consult the rest of the map:

      * membership is by OBSERVATION, not by proximity — a landmark is in the
        submap only if a keyframe of this span actually saw it. Selecting by
        distance to the trajectory would pull in lines that only the other
        quarters ever observed.
      * n_fnd is recounted within the span. The stored value accumulates over
        the whole run, so a line seen once here but forty times elsewhere
        would otherwise sail through the min_nfnd gate.
      * the length percentile is taken over this span's own lines, not the
        full map's.
    """
    kf_ids = set(kf_ids)
    seen = {}
    for kid, kf in db.get("keyframes", {}).items():
        if int(kid) not in kf_ids:
            continue
        for lid in kf.get("lm_line_ids", []):
            if lid is not None and lid >= 0:
                seen[lid] = seen.get(lid, 0) + 1

    lms = db.get("landmarks_line", {})
    raw = []
    for lid, n_local in seen.items():
        if n_local < min_nfnd:
            continue
        lm = lms.get(lid) if lid in lms else lms.get(str(lid))
        if lm is None:
            continue
        pw = lm.get("pos_w") or lm.get("pos")
        if pw is None or len(pw) < 6:
            continue
        p1 = np.asarray(pw[:3], np.float64)
        p2 = np.asarray(pw[3:6], np.float64)
        ln = float(np.linalg.norm(p2 - p1))
        if ln < min_len:
            continue
        rk = lm.get("ref_keyfrm", lm.get("1st_keyfrm", -1))
        raw.append((ln, p1, p2, rk if rk is not None else -1))
    if not raw:
        empty = np.zeros((0, 3)), np.zeros((0, 3))
        return empty + (np.zeros(0, np.int64),) if return_ref else empty
    lens = np.array([r[0] for r in raw])
    thr = np.percentile(lens, len_percentile) if len_percentile > 0 else 0.0
    keep = [(p1, p2, rk) for ln, p1, p2, rk in raw if ln >= thr]
    out = (np.array([k[0] for k in keep]), np.array([k[1] for k in keep]))
    if return_ref:
        return out + (np.array([k[2] for k in keep], np.int64),)
    return out


def gt_alignment_span(kf_ts, kf_c, times, pos, max_rmse):
    """Umeyama SIM(3) of one span of keyframe centres onto KITTI GT.

    Deliberately fitted per submap rather than once for the whole map. A
    monocular map's scale drifts, so a single global SIM(3) leaves 9-28 m of
    residual on these sequences while each quarter fits to a few metres — and
    a per-span fit is also what the use case means: the submap arrives in its
    own frame, with its own scale, and knows nothing about the rest of the run.
    """
    if len(kf_ts) < 8:
        return None, f"only {len(kf_ts)} keyframes"
    idx = np.searchsorted(times, kf_ts).clip(0, len(times) - 1)
    idx_lo = (idx - 1).clip(0)
    pick = np.where(np.abs(times[idx_lo] - kf_ts) < np.abs(times[idx] - kf_ts),
                    idx_lo, idx)
    ok = np.abs(times[pick] - kf_ts) < 0.05
    if ok.sum() < 8:
        return None, f"only {ok.sum()} timestamp matches"
    s, R, t = umeyama_sim3(kf_c[ok], pos[pick][ok])
    aligned = (s * (R @ kf_c[ok].T)).T + t
    rmse = float(np.sqrt(((aligned - pos[pick][ok]) ** 2).sum(1).mean()))
    if rmse > max_rmse:
        return None, f"align RMSE {rmse:.2f} m"
    return (s, R, t, rmse), None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('ckpt')
    ap.add_argument('--seqs', default='06,07')
    ap.add_argument('--ref', default='lidarv3')
    ap.add_argument('--query', default='camlines',
                    help='query db suffix: <seq>_<suffix>.db. Use mono_lines '
                         'for the camera-only maps, whose scale ambiguity is '
                         'real rather than simulated by --scale')
    ap.add_argument('--quarters', type=int, default=4)
    ap.add_argument('--max_rmse', type=float, default=8.0,
                    help='drop a submap whose GT alignment is worse than this '
                         '(m); catches spans where mono scale ran away')
    ap.add_argument('--corridor', type=float, default=40.0,
                    help='keep lines within this distance (m) of the '
                         'segment trajectory')
    ap.add_argument('--scale', type=float, default=0.0,
                    help='scramble scale (0 = random log-uniform [0.5, 3])')
    ap.add_argument("--max_query", type=int, default=400)
    ap.add_argument("--scale_band", type=float, default=1.8)
    ap.add_argument('--pcm_band', action='store_true',
                    help='enable the matcher-informed (PCM graph-median) '
                         'scale band in the solver')
    ap.add_argument('--device', default=None)
    args = ap.parse_args()

    dev = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    model = load_network(args.ckpt, torch.device(dev))
    rows = []
    for seq in args.seqs.split(','):
        qpath = os.path.join(BASE, f'{seq}_{args.query}.db')
        if not os.path.exists(qpath):
            print(f'{seq}: no {args.query} map, skip')
            continue
        qdb = read_db(qpath)
        gt_times, gt_pos = load_kitti_gt(seq)
        # keyframe ids alongside centres, so a span can be turned back into the
        # exact set of keyframes that built it
        kf_id = np.array([int(k) for k in qdb.get("keyframes", {})])
        kf_ts = np.array([float(v["ts"]) for v in qdb["keyframes"].values()])
        kf_c = np.array([-quat_to_R(v["rot_cw"]).T
                         @ np.asarray(v["trans_cw"], np.float64)
                         for v in qdb["keyframes"].values()])
        order = np.argsort(kf_ts)
        kf_id, kf_ts, kf_c = kf_id[order], kf_ts[order], kf_c[order]
        r1, r2 = load_segments(
            read_db(os.path.join(BASE, 'lidar_lines',
                                 f'{seq}_{args.ref}.db')),
            len_percentile=40)
        n_kf = len(kf_c)
        for qi in range(args.quarters):
            lo = qi * n_kf // args.quarters
            hi = (qi + 1) * n_kf // args.quarters
            traj = kf_c[lo:hi]
            al, err = gt_alignment_span(kf_ts[lo:hi], traj, gt_times, gt_pos,
                                        args.max_rmse)
            if al is None:
                print(f'{seq} Q{qi + 1}: dropped ({err})')
                continue
            s_g, R_g = al[0], np.asarray(al[1])
            t_g = np.asarray(al[2]).reshape(3)
            q1, q2 = submap_segments(qdb, kf_id[lo:hi])
            if len(q1) and args.corridor > 0:
                # optional geometric trim, applied only to lines this span
                # already owns — it can shrink the submap, never extend it
                mid = (q1 + q2) / 2
                near = np.linalg.norm(mid[:, None, :] - traj[None, :, :],
                                      axis=-1).min(1) < args.corridor
                q1, q2 = q1[near], q2[near]
            if len(q1) < 30:
                print(f'{seq} Q{qi + 1}: only {len(q1)} lines, skip')
                continue
            if len(q1) > args.max_query:
                k = np.random.default_rng(1).choice(len(q1), args.max_query,
                                                    replace=False)
                q1, q2 = q1[k], q2[k]

            # scramble into a local frame: q' = s_r * R_r (q - c)
            rng = np.random.default_rng(100 + qi)
            A = rng.normal(size=(3, 3))
            Q, Rz = np.linalg.qr(A)
            Q *= np.sign(np.diag(Rz))
            if np.linalg.det(Q) < 0:
                Q[:, 0] *= -1
            s_r = (args.scale if args.scale > 0
                   else float(np.exp(rng.uniform(np.log(0.5), np.log(3.0)))))
            c = traj.mean(0)
            scr = lambda p: (s_r * (Q @ (p - c).T)).T
            q1s, q2s = scr(q1), scr(q2)
            # composed GT: local -> query frame -> GT/LiDAR frame
            #   q = Q^T q'/s_r + c ;  gt(q) = s_g R_g q + t_g
            s_c = s_g / s_r
            R_c = R_g @ Q.T
            t_c = s_g * (R_g @ c) + t_g

            solver = Sim3Solver((q1s, q2s), (r1, r2), device=dev,
                                scale_band=args.scale_band)
            p_q = segments_to_plucker(q1s * solver.alpha, q2s * solver.alpha)
            p_r = segments_to_plucker(r1 * solver.alpha, r2 * solver.alpha)
            std = float(p_q[:, :3].std()) + 1e-6
            nrm = lambda x: np.concatenate([x[:, :3] / std, x[:, 3:]],
                                           1).astype(np.float32)
            with torch.no_grad():
                prob, _, _ = model(
                    torch.from_numpy(nrm(p_r)[None]).to(dev),
                    torch.from_numpy(nrm(p_q)[None]).to(dev))
            t0 = time.time()
            s, R, t, info = solver.register(prob=prob[0],
                                            pcm_scale_band=args.pcm_band)
            dt = time.time() - t0
            if s is None:
                print(f'{seq} Q{qi + 1}: FAILED')
                continue
            re = rot_err_deg(R, R_c)
            se = abs(s - s_c) / s_c * 100
            te = float(np.linalg.norm(np.asarray(t).reshape(3) - t_c))
            rows.append((f'{seq}-Q{qi + 1}', len(q1), s_r, se, re, te))
            print(f'{seq} Q{qi + 1}: {len(q1):4d} lines  scramble s={s_r:.2f}  '
                  f'-> s_err={se:6.1f}%  rot={re:7.2f} deg  t={te:7.2f} m  '
                  f'({dt:.1f}s, s0={info["s0"]:.3f} vs true {s_c:.3f})',
                  flush=True)

    if rows:
        a = np.array([(x, y, z) for _, _, _, x, y, z in rows])
        ok = ((a[:, 0] < 10) & (a[:, 1] < 5)).sum()
        print(f'\nsubmaps: {len(rows)}  med s_err={np.median(a[:, 0]):.1f}%  '
              f'med rot={np.median(a[:, 1]):.2f} deg  '
              f'med t={np.median(a[:, 2]):.2f} m  success {ok}/{len(rows)}')


if __name__ == '__main__':
    main()
