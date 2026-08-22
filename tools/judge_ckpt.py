"""Judge matcher checkpoints on the REAL benchmarks (the v20 lesson: never select
by trainer val). For each given checkpoint: cache the matcher on 7-Scenes +
KITTI mono_best (CPU), run the SHIPPED solve_sim3 at frozen configs, and run
the ALIAS AUDIT (true-inlier vs angle-alias counts in the top-200 under GT —
the mechanism metric for the matcher's remaining failure mode; aliasing
diagnosis 2026-08-19). Prints one summary line per checkpoint; caches are kept next to
the checkpoint as <ckpt>.{7s,mono}.pkl so re-judging is free.

Usage:
  python tools/judge_ckpt.py <ckpt.pth> [<ckpt2.pth> ...] [--submap]
  (run from the repo root; CPU-only, safe alongside training)
"""
import argparse
import os
import pickle
import sys

import numpy as np
import torch

sys.path.insert(0, 'tools'); sys.path.insert(0, 'third_party/ScalePluckerNet')
from lib.sim3_solver import Sim3Solver, solve_sim3, SOLVE_SIM3_OUTDOOR, _feet
from cache_matcher import PAIRS, matcher_prob
from eval_registration_gt import load_network


def rerr(R, Rg):
    return float(np.degrees(np.arccos(np.clip((np.trace(R @ Rg.T) - 1) / 2, -1, 1))))


def build_cache(ckpt, dataset, out_pkl, args):
    if os.path.exists(out_pkl):
        return pickle.load(open(out_pkl, 'rb'))
    dev = torch.device('cpu')
    model = load_network(ckpt, dev)
    cache = {}
    for lab, q1, q2, r1, r2, s_gt, R_gt, t_gt, extra in PAIRS[dataset](args):
        solver = Sim3Solver((q1, q2), (r1, r2))
        prob, mr, mc = matcher_prob(model, dev, solver)
        cache[lab] = dict(q1=q1, q2=q2, r1=r1, r2=r2, prob=prob,
                          s_gt=s_gt, R_gt=R_gt, t_gt=t_gt)
    pickle.dump(cache, open(out_pkl, 'wb'))
    return cache


def alias_audit(solver, prob, d, k=200):
    nq = prob.shape[1]; k = min(k, prob.size)
    flat = np.argpartition(prob.ravel(), -k)[-k:]
    ir, iq = flat // nq, flat % nq
    plq, plr = solver.p_q[iq].astype(float), solver.p_r[ir].astype(float)
    dq, mq, dr, mr = plq[:, 3:], plq[:, :3], plr[:, 3:], plr[:, :3]
    R_gt = np.asarray(d['R_gt']); s_gt = float(d['s_gt'])
    a_gt = np.asarray(d['t_gt']).reshape(3) * solver.alpha
    # audit thresholds are a FRACTION OF SCENE RADIUS, and Sim3Solver puts the
    # reference median foot radius at 1, so they are already in that frame
    near, far = 0.15, 0.3
    ang = np.degrees(np.arccos(np.clip(
        np.abs((((R_gt @ dq.T).T) * dr).sum(1)), 0, 1)))
    fq_t = s_gt * (R_gt @ _feet(dq, mq).T).T + a_gt
    v = fq_t - _feet(dr, mr)
    perp = np.linalg.norm(v - dr * (v * dr).sum(1, keepdims=True), axis=1)
    return int(((ang < 10) & (perp < near)).sum()), \
        int(((ang < 10) & (perp > far)).sum())


def judge(cache, kw):
    SE, RE, TE, TI, AL, p5 = [], [], [], [], [], 0
    for seq, d in cache.items():
        solver = Sim3Solver((d['q1'], d['q2']), (d['r1'], d['r2']))
        R, t, s = solve_sim3(solver, d['prob'], **kw)
        se = abs(s - d['s_gt']) / d['s_gt'] * 100
        re = rerr(R, np.asarray(d['R_gt']))
        SE.append(se); RE.append(re)
        TE.append(float(np.linalg.norm(t - np.asarray(d['t_gt']).reshape(3))))
        ti, al = alias_audit(solver, d['prob'], d)
        TI.append(ti); AL.append(al)
        p5 += (se < 10 and re < 5)
    n = len(SE)
    return (f'@5={p5}/{n} rot={np.median(RE):.2f} s={np.median(SE):.1f}% '
            f't={np.median(TE):.3f} | inl={np.median(TI):.0f} '
            f'ALIAS={np.median(AL):.0f}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('ckpts', nargs='+')
    ap.add_argument('--query', default='mono_best')
    ap.add_argument('--seqs', default='03,04,05,06,07,10')
    ap.add_argument('--min_corr', type=int, default=50)
    args = ap.parse_args()
    torch.set_num_threads(8)
    for ck in args.ckpts:
        c7 = build_cache(ck, '7scenes', ck + '.7s.pkl', args)
        cm = build_cache(ck, 'kitti_v2', ck + '.mono.pkl', args)
        print(f'{os.path.basename(ck):22s} 7S:  {judge(c7, {})}')
        print(f'{"":22s} mono: {judge(cm, dict(SOLVE_SIM3_OUTDOOR))}')
