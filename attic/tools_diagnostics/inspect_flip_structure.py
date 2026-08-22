#!/usr/bin/env python3
"""
inspect_flip_structure.py — characterize the real repetitive-room failure
so we can synthesize it correctly.

For each pair, measures:
  1. REF self-similarity under 90/180deg rotation about the vertical centroid
     axis: fraction of ref lines that have a near-twin (dir<15deg,
     perp<0.15m normalized) elsewhere in the SAME ref cloud after rotation.
     High -> the map is genuinely rotation-ambiguous (a single symmetric
     room), which is what makes the flip a valid alternative pose.
  2. Of the GT correspondences, how many are FLIP-DISTINCT: the true (query
     line -> ref line) match is consistent under the true Sim(3) but NOT
     under the best flipped Sim(3). These are the only lines that can
     disambiguate; a matcher must learn to weight them.
Compares failing pairs (chess/seq05, stairs/seq02, stairs/seq04) vs
successful ones.
"""
import numpy as np


def self_similarity(r1, r2, angs=(90, 180, 270), ang_tol=15.0, perp_tol=0.15):
    d = r2 - r1
    d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-12
    mid = (r1 + r2) / 2
    ctr = mid.mean(0)
    # normalize scale so perp_tol is comparable across maps
    scale = np.median(np.linalg.norm(mid - ctr, axis=1)) + 1e-9
    best = 0.0
    for a in angs:
        th = np.deg2rad(a)
        Rz = np.array([[np.cos(th), -np.sin(th), 0],
                       [np.sin(th), np.cos(th), 0], [0, 0, 1]])
        dm = (Rz @ (mid - ctr).T).T + ctr
        dd = (Rz @ d.T).T
        # nearest same-cloud line to each rotated line
        D = np.linalg.norm(dm[:, None, :] - mid[None, :, :], axis=-1)
        np.fill_diagonal(D, 1e9)
        nn = D.argmin(1)
        cos = np.abs((dd * d[nn]).sum(1))
        v = mid[nn] - r1  # to nearest orig line's start... approx perp
        perp = np.linalg.norm(np.cross(dm - r1[nn], d[nn]), axis=1)
        twin = (cos > np.cos(np.deg2rad(ang_tol))) & (perp < perp_tol * scale)
        best = max(best, twin.mean())
    return best


def flip_distinct(q1, q2, r1, r2, corr, s, R, t, Rflip,
                  ang_tol=15.0, perp_tol=0.15):
    """Fraction of GT matches consistent under true pose but not the flip."""
    def resid(Rp):
        a1 = (s * (Rp @ q1.T)).T + t
        a2 = (s * (Rp @ q2.T)).T + t
        qd = a2 - a1
        qd /= np.linalg.norm(qd, axis=1, keepdims=True) + 1e-12
        qm = (a1 + a2) / 2
        rd = r2 - r1
        rd /= np.linalg.norm(rd, axis=1, keepdims=True) + 1e-12
        i, j = corr[:, 0], corr[:, 1]
        cos = np.abs((qd[i] * rd[j]).sum(1))
        perp = np.linalg.norm(np.cross(qm[i] - r1[j], rd[j]), axis=1)
        sc = np.median(np.linalg.norm((r1 + r2) / 2
                       - ((r1 + r2) / 2).mean(0), axis=1)) + 1e-9
        return (cos > np.cos(np.deg2rad(ang_tol))) & (perp < perp_tol * sc)
    ok_true = resid(R)
    ok_flip = resid(Rflip)
    distinct = ok_true & ~ok_flip
    return distinct.mean(), ok_true.mean(), (ok_true & ok_flip).mean()


def main():
    import sys, glob, os, torch
    sys.path.insert(0, 'tools'); sys.path.insert(0, 'third_party/ScalePluckerNet')
    from analyze_real_noise import read_db, load_segments
    from eval_registration_gt import (gt_alignment, compose_gt, load_network,
                                      segments_to_plucker, rot_err_deg)
    from lib.sim3_solver import Sim3Solver
    dev = torch.device('cuda')
    model = load_network('third_party/ScalePluckerNet/output/synthetic_v6/'
                         'synthetic_v6/snap_ep8.pth', dev)
    labels = ['chess/seq05', 'stairs/seq02', 'stairs/seq04',
              'chess/seq02', 'redkitchen/seq12', 'fire/seq02']
    print(f'{"pair":<18}{"ref-symm":>9}{"flip-dist%":>11}'
          f'{"true-cons%":>11}{"ambig%":>8}  status')
    for label in labels:
        scene, seq = label.split('/')
        z = np.load(f'test_data/7scenes/gt_corr/{scene}_{seq}.npz')
        q1, q2, r1, r2 = z['q1'], z['q2'], z['r1'], z['r2']
        s_gt, R_gt, t_gt = float(z['s_gt']), z['R_gt'], z['t_gt'].reshape(3)
        corr = z['corr']
        sym = self_similarity(r1, r2)
        # get the flip pose the solver actually lands on
        qq1, qq2 = q1, q2
        if len(q1) > 400:
            k = np.random.default_rng(1).choice(len(q1), 400, replace=False)
            qq1, qq2 = q1[k], q2[k]
        solver = Sim3Solver((qq1, qq2), (r1, r2), device='cuda')
        p_q = segments_to_plucker(qq1 * solver.alpha, qq2 * solver.alpha)
        p_r = segments_to_plucker(r1 * solver.alpha, r2 * solver.alpha)
        std = float(p_q[:, :3].std()) + 1e-6
        nrm = lambda x: np.concatenate([x[:, :3] / std, x[:, 3:]], 1).astype(np.float32)
        with torch.no_grad():
            prob, _, _ = model(torch.from_numpy(nrm(p_r)[None]).to(dev),
                               torch.from_numpy(nrm(p_q)[None]).to(dev))
        _, Rsol, _, _ = solver.register(prob=prob[0])
        re = rot_err_deg(Rsol, R_gt)
        dist, cons, ambig = flip_distinct(q1, q2, r1, r2, corr,
                                          s_gt, R_gt, t_gt, np.asarray(Rsol))
        status = 'FAIL' if re >= 15 else 'ok'
        print(f'{label:<18}{sym:>9.2f}{dist * 100:>11.1f}{cons * 100:>11.1f}'
              f'{ambig * 100:>8.1f}  {status} (rot {re:.0f})', flush=True)


if __name__ == '__main__':
    main()
