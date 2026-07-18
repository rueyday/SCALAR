#!/usr/bin/env python3
"""
eval_kitti_sim3solver.py — run the CURRENT shipped Sim3Solver on KITTI
LiDAR->RGB pairs (query = camera line map, reference = LiDAR LOAM/intensity
edge lines in the metric GT frame).

GT Sim(3) = Umeyama alignment of the query map's keyframes onto KITTI GT
poses (the reference already lives in the GT frame).

Usage: eval_kitti_sim3solver.py <ckpt> [--seqs 06,07] [--query camlines]
       [--matcher {v4,none,both}] [--max_query 400] [--len_pct 40]
"""
import argparse
import glob
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, 'tools'); sys.path.insert(0, 'third_party/ScalePluckerNet')
from analyze_real_noise import load_segments, read_db
from eval_kitti_registration import gt_alignment_kitti
from eval_registration_gt import load_network, rot_err_deg, segments_to_plucker
from lib.sim3_solver import Sim3Solver

BASE = 'test_data/kitti'


def perp_scores(solver, Rs, ts, ss, taus=(0.3, 0.6), ang=12.0, k=8,
                chunk=32):
    """Arm-free verification: fraction of query lines whose transformed
    infinite line passes within tau REAL metres of a direction-consistent
    reference line (p0-NN). The moment residual is arm-length-amplified
    (||dm|| ~ r sin(dtheta)) and unusable at street scale."""
    a = solver.alpha
    t_ref_p0 = torch.as_tensor(
        np.cross(solver.p_r[:, :3], solver.p_r[:, 3:]),
        dtype=torch.float32, device=solver.dev)
    t_ref_d = torch.as_tensor(solver.p_r[:, 3:], dtype=torch.float32,
                              device=solver.dev)
    P = len(Rs)
    Rt = torch.as_tensor(np.asarray(Rs), dtype=torch.float32,
                         device=solver.dev)
    tt = torch.as_tensor(np.asarray(ts, np.float32).reshape(P, 3),
                         device=solver.dev)
    st = torch.as_tensor(np.asarray(ss, np.float32), device=solver.dev)
    cosg = float(np.cos(np.deg2rad(ang)))
    out = torch.zeros(P, device=solver.dev)
    for lo in range(0, P, chunk):
        R_, t_, s_ = Rt[lo:lo+chunk], tt[lo:lo+chunk], st[lo:lo+chunk]
        d_out = torch.einsum('pij,nj->pni', R_, solver._t_qd)
        m_out = s_[:, None, None] * torch.einsum('pij,nj->pni', R_,
                                                 solver._t_qm)             + torch.cross(t_[:, None, :].expand_as(d_out), d_out, dim=-1)
        p0 = torch.cross(m_out, d_out, dim=-1)
        p, N, _ = p0.shape
        nn = torch.cdist(p0.reshape(-1, 3), t_ref_p0).topk(
            k, largest=False).indices
        rd = t_ref_d[nn].reshape(p, N, k, 3)
        rp = t_ref_p0[nn].reshape(p, N, k, 3)
        cos = (d_out[:, :, None, :] * rd).sum(-1)
        dp = rp - p0[:, :, None, :]
        perp = (dp - (dp * d_out[:, :, None, :]).sum(-1, keepdim=True)
                * d_out[:, :, None, :]).norm(dim=-1)
        ok = cos.abs() > cosg
        sc = torch.zeros(p, device=solver.dev)
        for tr in taus:
            sc += ((perp < tr * a) & ok).any(-1).float().mean(-1)
        out[lo:lo+chunk] = sc
    return out.cpu().numpy()


def round2_perp(solver, s, R, t_orig):
    """Position-aware second proposal round (outdoor protocol): associate
    query->ref by foot-point NN at the round-1 pose (8 m gate, 12 deg),
    PCM-filter, regenerate 2-pair proposals at the fixed rotation, select
    by the arm-free perpendicular score. Applied uniformly (no guard —
    guards chase verification noise at ~20% cross-modal overlap)."""
    a = solver.alpha
    t_n = t_orig * a
    t_ref_p0 = torch.as_tensor(
        np.cross(solver.p_r[:, :3], solver.p_r[:, 3:]),
        dtype=torch.float32, device=solver.dev)
    Rt = torch.as_tensor(R, dtype=torch.float32, device=solver.dev)
    tt = torch.as_tensor(t_n.astype(np.float32), device=solver.dev)
    d_out = solver._t_qd @ Rt.T
    m_out = float(s) * (solver._t_qm @ Rt.T)         + torch.cross(tt.expand_as(d_out), d_out, dim=-1)
    p0 = torch.cross(m_out, d_out, dim=-1)
    nn = torch.cdist(p0, t_ref_p0).topk(4, largest=False)
    iq = np.repeat(np.arange(len(solver.p_q)), 4)
    ir = nn.indices.cpu().numpy().reshape(-1)
    ok = (nn.values.cpu().numpy().reshape(-1) < 8 * a) &          (np.abs(((R @ solver.p_q[iq, 3:].T).T
                  * solver.p_r[ir, 3:]).sum(1))
          > np.cos(np.deg2rad(12.0)))
    iq, ir = iq[ok], ir[ok]
    if len(iq) < 10:
        return s, R, t_orig
    pl_q = solver.p_q[iq].T.astype(float)
    pl_r = solver.p_r[ir].T.astype(float)
    keep = solver.pcm_filter(pl_q, pl_r, keep_frac=0.3, min_keep=40)
    Rs2, ts2, ss2 = [R], [t_n], [float(s)]
    for tp, sp in solver._ts_proposals(R, pl_q[:, keep], pl_r[:, keep],
                                       bound_scale=True):
        Rs2.append(R); ts2.append(tp); ss2.append(sp)
    ss2 = np.asarray(ss2)
    sc = perp_scores(solver, Rs2, ts2, ss2)         * np.exp(-np.log(ss2 / solver.s0) ** 2
                 / (2 * solver.sigma_log ** 2))
    j = int(np.argmax(sc))
    return float(ss2[j]), Rs2[j], np.asarray(ts2[j]) / a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('ckpt')
    ap.add_argument('--seqs', default='06,07')
    ap.add_argument('--query', default='camlines',
                    help='query db suffix; falls back to rgbgt if missing')
    ap.add_argument('--ref', default='lidarv2')
    ap.add_argument('--matcher', default='both', choices=['v4', 'none', 'both'])
    ap.add_argument('--max_query', type=int, default=400)
    ap.add_argument('--len_pct', type=int, default=40)
    ap.add_argument('--verify', default=None,
                    help='override register verify mode (moment/perp/both)')
    ap.add_argument('--round2', action='store_true',
                    help='position-aware second proposal round selected by '
                         'the arm-free perpendicular score (outdoor protocol)')
    ap.add_argument('--arbitrate', action='store_true',
                    help='enable the matcher-free arbitration safety net '
                         '(register(arbitrate=True); 2x cost)')
    args = ap.parse_args()

    dev = torch.device('cpu') if os.environ.get('EVAL_CPU') else torch.device('cuda', 0)
    model = load_network(args.ckpt, dev) if args.matcher != 'none' else None

    for seq in args.seqs.split(','):
        qpath = os.path.join(BASE, f'{seq}_{args.query}.db')
        if not os.path.exists(qpath):
            qpath = os.path.join(BASE, f'{seq}_rgbgt.db')
        rpath = os.path.join(BASE, 'lidar_lines', f'{seq}_{args.ref}.db')
        if not os.path.exists(qpath) or not os.path.exists(rpath):
            print(f'{seq}: missing data ({qpath}, {rpath})'); continue
        qdb = read_db(qpath)
        al, err = gt_alignment_kitti(qdb, seq, max_rmse=15.0)
        if al is None:
            print(f'{seq}: GT alignment failed ({err})'); continue
        s_gt, R_gt, t_gt = al[0], al[1], np.asarray(al[2]).reshape(3)
        print(f'--- seq {seq}: query={os.path.basename(qpath)} '
              f'(align RMSE {al[3]:.2f} m, s_gt={s_gt:.3f}) '
              f'ref={os.path.basename(rpath)}')

        q1, q2 = load_segments(qdb, len_percentile=args.len_pct)
        r1, r2 = load_segments(read_db(rpath), len_percentile=args.len_pct)
        if len(q1) > args.max_query:
            k = np.random.default_rng(1).choice(len(q1), args.max_query,
                                                replace=False)
            q1, q2 = q1[k], q2[k]
        print(f'    query {len(q1)} lines, ref {len(r1)} lines')

        solver = Sim3Solver((q1, q2), (r1, r2), device=dev)
        modes = []
        if args.matcher in ('v4', 'both'):
            p_q = segments_to_plucker(q1 * solver.alpha, q2 * solver.alpha)
            p_r = segments_to_plucker(r1 * solver.alpha, r2 * solver.alpha)
            std2 = float(p_q[:, :3].std()) + 1e-6
            nrm = lambda x: np.concatenate([x[:, :3] / std2, x[:, 3:]],
                                           1).astype(np.float32)
            with torch.no_grad():
                prob, _, _ = model(
                    torch.from_numpy(nrm(p_r)[None]).to(dev),
                    torch.from_numpy(nrm(p_q)[None]).to(dev))
            modes.append(('matcher', prob[0]))
        if args.matcher in ('none', 'both'):
            modes.append(('corr-free', None))

        for tag, prob in modes:
            t0 = time.time()
            kw = {}
            if args.verify:
                kw['verify'] = args.verify
            if args.arbitrate and prob is not None:
                kw['arbitrate'] = True
            s, R, t, info = solver.register(prob=prob, **kw)
            if args.round2 and prob is None and s is not None:
                s, R, t = round2_perp(solver, s, R, np.asarray(t))
            dt = time.time() - t0
            if s is None:
                print(f'    [{tag:<9}] FAILED'); continue
            re = rot_err_deg(R, R_gt)
            se = abs(s - s_gt) / s_gt * 100
            te = float(np.linalg.norm(np.asarray(t) - t_gt))
            print(f'    [{tag:<9}] s_err={se:6.1f}%  rot={re:7.2f} deg  '
                  f't_err={te:7.2f} m   ({dt:.1f}s, '
                  f'{info["n_rot_candidates"]} rot cands, '
                  f'alpha={info["alpha"]:.4f}, s0={info["s0"]:.3f})')


if __name__ == '__main__':
    main()
