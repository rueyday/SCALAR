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
from analyze_real_noise import load_keyframes, load_segments, read_db
from eval_kitti_registration import gt_alignment_kitti
from eval_registration_gt import load_network, rot_err_deg, segments_to_plucker
from lib.sim3_solver import Sim3Solver

BASE = 'test_data/kitti'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('ckpt')
    ap.add_argument('--seqs', default='06,07')
    ap.add_argument('--ref', default='lidarv3')
    ap.add_argument('--quarters', type=int, default=4)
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
        qdb = read_db(os.path.join(BASE, f'{seq}_camlines.db'))
        al, err = gt_alignment_kitti(qdb, seq, max_rmse=15.0)
        if al is None:
            print(f'{seq}: GT alignment failed ({err})')
            continue
        s_g, R_g, t_g = al[0], np.asarray(al[1]), np.asarray(al[2]).reshape(3)
        kf_ts, kf_c = load_keyframes(qdb)
        order = np.argsort(kf_ts)
        kf_c = kf_c[order]
        q1f, q2f = load_segments(qdb, len_percentile=40)
        mid = (q1f + q2f) / 2
        r1, r2 = load_segments(
            read_db(os.path.join(BASE, 'lidar_lines',
                                 f'{seq}_{args.ref}.db')),
            len_percentile=40)
        n_kf = len(kf_c)
        for qi in range(args.quarters):
            lo = qi * n_kf // args.quarters
            hi = (qi + 1) * n_kf // args.quarters
            traj = kf_c[lo:hi]
            d = np.linalg.norm(mid[:, None, :] - traj[None, :, :],
                               axis=-1).min(1)
            keep = d < args.corridor
            q1, q2 = q1f[keep], q2f[keep]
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
