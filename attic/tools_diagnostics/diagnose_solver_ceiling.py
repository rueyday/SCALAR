#!/usr/bin/env python3
"""
diagnose_solver_ceiling.py — is the ONLINE solver leaving accuracy on the
table, and where do the remaining failures come from?

Per benchmark pair, four numbers:
  online   the shipped register() result (matcher-only defaults)
  L1       ORACLE-CORRESPONDENCE solve: direction-Procrustes + joint (t,s)
           LS directly on the GT correspondence set (perfect matcher) —
           the solver's ceiling given perfect correspondences; also the
           paper's "Oracle (GT assoc.)" row
  L2       POOL ORACLE: the best pose (min rotation error) among EVERY
           pose the online pipeline scored (spy on _verify_batch across
           round 1, beam re-proposal, polish) — if L2 is good but online
           is bad, SELECTION (verification) failed, not proposal
  L3       EXHAUSTIVE ORACLE: same spy under offline budgets — no PCM,
           full rotation budget (24k hyp / 16k grid / 12 peaks), topk 400
           — if L3 beats L2, the online BUDGET is the gap
  P@200    matcher precision on this pair (correspondence quality)

Usage: diagnose_solver_ceiling.py <ckpt> [--only-failures]
"""
import argparse
import glob
import os
import sys

import numpy as np
import torch

sys.path.insert(0, 'tools'); sys.path.insert(0, 'third_party/ScalePluckerNet')
from analyze_real_noise import read_db, load_segments
from eval_registration_gt import (gt_alignment, compose_gt, load_network,
                                  segments_to_plucker, rot_err_deg)
from lib.sim3_solver import Sim3Solver

VALIDITY_DROP = {'stairs/seq05', 'stairs/seq06'}
GTC = 'test_data/7scenes/gt_corr'


def oracle_corr_solve(z, s_gt, R_gt):
    """L1: solve from the GT correspondence set (sign-aligned via GT R)."""
    q1, q2, r1, r2 = z['q1'], z['q2'], z['r1'], z['r2']
    corr = z['corr']
    if len(corr) < 4:
        return None
    Lq = segments_to_plucker(q1, q2)[corr[:, 0]].astype(float)
    Lr = segments_to_plucker(r1, r2)[corr[:, 1]].astype(float)
    sgn = np.sign((Lq[:, 3:] @ np.asarray(R_gt).T * Lr[:, 3:]).sum(1))
    sgn[sgn == 0] = 1.0
    Lq = Lq * sgn[:, None]
    H = Lr[:, 3:].T @ Lq[:, 3:]
    U, _, Vt = np.linalg.svd(H)
    R = U @ np.diag([1., 1., float(np.linalg.det(U @ Vt))]) @ Vt
    Rd1 = R @ Lq[:, 3:].T
    Rm1 = R @ Lq[:, :3].T
    K = len(Lq)
    A = np.zeros((K, 3, 4))
    x, y, zz = Rd1[0], Rd1[1], Rd1[2]
    A[:, 0, 1], A[:, 0, 2] = zz, -y
    A[:, 1, 0], A[:, 1, 2] = -zz, x
    A[:, 2, 0], A[:, 2, 1] = y, -x
    A[:, :, 3] = Rm1.T
    sol, *_ = np.linalg.lstsq(A.reshape(-1, 4), Lr[:, :3].reshape(-1),
                              rcond=None)
    t, s = sol[:3], float(sol[3])
    if not np.isfinite(s) or s <= 0:
        return None
    return s, R, t


class PoseSpy:
    """Record every pose passed to _verify_batch, track min-rot-err pose."""

    def __init__(self, solver, R_gt, s_gt):
        self.solver, self.R_gt, self.s_gt = solver, np.asarray(R_gt), s_gt
        self.best = (1e9, None)          # (rot_err, (s, R, t))
        self.n = 0
        self.orig = solver._verify_batch

    def __enter__(self):
        spy = self

        def wrapped(Rs, ts, ss, verify, tau_ms, ang_deg):
            for R_, t_, s_ in zip(Rs, ts, ss):
                e = rot_err_deg(np.asarray(R_), spy.R_gt)
                spy.n += 1
                if e < spy.best[0]:
                    spy.best = (e, (float(s_), np.asarray(R_).copy(),
                                    np.asarray(t_).copy()))
            return spy.orig(Rs, ts, ss, verify, tau_ms, ang_deg)

        self.solver._verify_batch = wrapped
        return self

    def __exit__(self, *a):
        self.solver._verify_batch = self.orig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('ckpt')
    ap.add_argument('--device', default='cuda')
    args = ap.parse_args()
    dev = torch.device(args.device)
    model = load_network(args.ckpt, dev)

    print(f'{"pair":<20}{"online_rot":>10}{"onl_s%":>8}{"L1_rot":>8}'
          f'{"L1_s%":>8}{"L2_rot":>8}{"L3_rot":>8}{"P@200":>7}  verdict')
    summary = []
    for scene in ['chess', 'fire', 'heads', 'office', 'pumpkin',
                  'redkitchen', 'stairs']:
        sd = f'test_data/7scenes/{scene}'
        rdbs = sorted(glob.glob(os.path.join(sd, '*_rgbd.db')))
        if not rdbs:
            continue
        rgbd_db = read_db(rdbs[0])
        rseq = os.path.basename(rdbs[0]).replace('_rgbd.db', '')
        rgbd_al, _ = gt_alignment(rgbd_db,
                                  os.path.join(sd, rseq, 'gt_tum.txt'), 0.3)
        if rgbd_al is None:
            continue
        r1, r2 = load_segments(rgbd_db, len_percentile=40)
        for mp in sorted(glob.glob(os.path.join(sd, '*_mono.db'))):
            seq = os.path.basename(mp).replace('_mono.db', '')
            label = f'{scene}/{seq}'
            if label in VALIDITY_DROP:
                continue
            mdb = read_db(mp)
            mal, _ = gt_alignment(mdb, os.path.join(sd, seq, 'gt_tum.txt'),
                                  0.3)
            if mal is None:
                continue
            s_gt, R_gt, t_gt = compose_gt(mal, rgbd_al)
            q1, q2 = load_segments(mdb, len_percentile=40)
            if len(q1) < 10:
                continue
            sub = np.arange(len(q1))
            if len(q1) > 400:
                sub = np.random.default_rng(1).choice(len(q1), 400,
                                                      replace=False)
                q1s, q2s = q1[sub], q2[sub]
            else:
                q1s, q2s = q1, q2

            # L1 oracle-correspondence solve (full sets, no subsample)
            z = np.load(os.path.join(GTC, f'{scene}_{seq}.npz'))
            o = oracle_corr_solve(z, s_gt, R_gt)
            l1_rot = rot_err_deg(o[1], R_gt) if o else float('nan')
            l1_s = abs(o[0] - s_gt) / s_gt * 100 if o else float('nan')

            solver = Sim3Solver((q1s, q2s), (r1, r2), device=str(dev))
            p_q = segments_to_plucker(q1s * solver.alpha, q2s * solver.alpha)
            p_r = segments_to_plucker(r1 * solver.alpha, r2 * solver.alpha)
            std = float(p_q[:, :3].std()) + 1e-6
            nrm = lambda x: np.concatenate([x[:, :3] / std, x[:, 3:]],
                                           1).astype(np.float32)
            with torch.no_grad():
                prob, _, _ = model(torch.from_numpy(nrm(p_r)[None]).to(dev),
                                   torch.from_numpy(nrm(p_q)[None]).to(dev))
            prob = prob[0]

            # matcher precision on this pair (remap corr through subsample)
            pos = {int(v): i for i, v in enumerate(sub)}
            gt_pairs = {(pos[int(a)], int(b)) for a, b in z['corr']
                        if int(a) in pos}
            pt = torch.as_tensor(prob)
            k = min(200, pt.numel())
            _, flat = torch.topk(pt.flatten(), k)
            ir = (flat // pt.size(-1)).cpu().numpy()
            iq = (flat % pt.size(-1)).cpu().numpy()
            p200 = sum((int(q), int(r)) in gt_pairs
                       for q, r in zip(iq, ir)) / k * 100

            # online + L2 spy
            with PoseSpy(solver, R_gt, s_gt) as spy:
                s, R, t, info = solver.register(prob=prob)
            on_rot = rot_err_deg(R, R_gt)
            on_s = abs(s - s_gt) / s_gt * 100
            l2_rot = spy.best[0]

            # L3 exhaustive budgets
            with PoseSpy(solver, R_gt, s_gt) as spy3:
                solver.register(prob=prob, pcm=False, rot_hyp=24000,
                                rot_grid=16000, rot_peaks=12, topk=400)
            l3_rot = spy3.best[0]

            ok = on_s < 10 and on_rot < 5
            if ok:
                verdict = 'ok'
            elif l2_rot < 5 and on_rot >= 5:
                verdict = 'SELECTION (true pose scored, not chosen)'
            elif l3_rot < 5 and l2_rot >= 5:
                verdict = 'BUDGET (needs offline search)'
            elif np.isfinite(l1_rot) and l1_rot < 5 and l3_rot >= 5:
                verdict = 'CORRESPONDENCE (matcher too weak)'
            elif on_rot < 5 and on_s >= 10:
                verdict = ('SCALE-ONLY (rot fine; L1_s '
                           f'{l1_s:.1f}%)')
            else:
                verdict = 'DATA/GT (even oracle corr fails)'
            print(f'{label:<20}{on_rot:>10.2f}{on_s:>8.1f}{l1_rot:>8.2f}'
                  f'{l1_s:>8.1f}{l2_rot:>8.2f}{l3_rot:>8.2f}{p200:>7.1f}'
                  f'  {verdict}', flush=True)
            summary.append((label, on_rot, on_s, l1_rot, l1_s, l2_rot,
                            l3_rot, p200, ok, verdict))

    a = np.array([(r[1], r[2], r[3], r[4]) for r in summary])
    n = len(summary)
    print(f'\nn={n}  online: @5deg {sum(1 for r in summary if r[8])}/{n}  '
          f'@15deg {(np.array([r[1] for r in summary]) < 15).sum()}/{n} '
          f'(rot only: {( (a[:,0]<15) ).sum()})')
    print(f'L1 oracle-corr: med rot {np.nanmedian(a[:, 2]):.2f} deg  '
          f'med s {np.nanmedian(a[:, 3]):.1f}%  '
          f'rot<5: {(a[:, 2] < 5).sum()}/{n}  rot<15: {(a[:, 2] < 15).sum()}/{n}')
    l2 = np.array([r[5] for r in summary]); l3 = np.array([r[6] for r in summary])
    print(f'L2 pool oracle rot<5: {(l2 < 5).sum()}/{n}   '
          f'L3 exhaustive rot<5: {(l3 < 5).sum()}/{n}')
    from collections import Counter
    print('\nverdicts:', dict(Counter(r[9] for r in summary if not r[8])))


if __name__ == '__main__':
    main()
