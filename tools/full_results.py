"""Full results table for the SHIPPED solver: matcher-fed, matcher-free
(GT corr + outliers), and oracle (pure GT corr), multi-seed."""
import glob, os, pickle, sys, time
import numpy as np
sys.path.insert(0, 'third_party/ScalePluckerNet')
from lib.sim3_solver import Sim3Solver, solve_sim3

def rerr(R, Rg):
    return float(np.degrees(np.arccos(np.clip((np.trace(R @ Rg.T) - 1) / 2, -1, 1))))

def cache_cases(pkl):
    for k, d in pickle.load(open(pkl, 'rb')).items():
        yield d['q1'], d['q2'], d['r1'], d['r2'], d['prob'], 200, \
              float(d['s_gt']), np.asarray(d['R_gt']), np.asarray(d['t_gt']).reshape(3)

def corr_cases(pat, pure=False):
    for f in sorted(glob.glob(pat)):
        d = np.load(f)
        c = d['corr']
        if pure and len(c) < 8:
            continue
        um = np.unique(c, axis=0)
        prob = np.zeros((len(d['r1']), len(d['q1'])), np.float32)
        prob[um[:, 1], um[:, 0]] = 1.0
        yield (d['q1'].astype(float), d['q2'].astype(float),
               d['r1'].astype(float), d['r2'].astype(float), prob, len(um),
               float(d['s_gt']), np.asarray(d['R_gt']),
               np.asarray(d['t_gt']).reshape(3))

def run(cases_fn, tau, nsamp, seeds):
    P5, P10, MED, R5, R10, R15, SE, TE, TM, N = [], [], [], [], [], [], [], [], [], 0
    for seed in seeds:
        se_, re_, te_, p5, p10 = [], [], [], 0, 0
        for q1, q2, r1, r2, prob, topk, s_gt, R_gt, t_gt in cases_fn():
            sv = Sim3Solver((q1, q2), (r1, r2))
            t0 = time.perf_counter()
            R, t, s = solve_sim3(sv, prob, topk=topk, tau_deg=tau,
                                 skew_min=0.05, nsamp=nsamp, seed=seed)
            TM.append(time.perf_counter() - t0)
            e = abs(s - s_gt) / s_gt * 100; r = rerr(R, R_gt)
            se_.append(e); re_.append(r)
            te_.append(float(np.linalg.norm(t - t_gt)))
            p5 += (e < 10 and r < 5); p10 += (e < 10 and r < 10)
        re_ = np.asarray(re_); N = len(re_)
        P5.append(p5); P10.append(p10); MED.append(np.median(re_))
        R5.append((re_ < 5).sum()); R10.append((re_ < 10).sum()); R15.append((re_ < 15).sum())
        SE.append(np.median(se_)); TE.append(np.median(te_))
    return dict(n=N, p5=(np.mean(P5), np.std(P5)), p10=np.mean(P10),
                med=np.mean(MED), r5=np.mean(R5), r10=np.mean(R10), r15=np.mean(R15),
                s=np.mean(SE), t=np.mean(TE), ms=np.mean(TM) * 1000)

def show(label, d, tau):
    print(f'  {label:26s} n={d["n"]:3d} tau={tau:<4g} @5={d["p5"][0]:5.1f}±{d["p5"][1]:.1f} '
          f'@10={d["p10"]:5.1f} | rot med={d["med"]:6.2f} <5={d["r5"]:5.1f} <10={d["r10"]:5.1f} '
          f'<15={d["r15"]:5.1f} | t={d["t"]:8.3f} s={d["s"]:5.1f}% | {d["ms"]:5.0f}ms')

S5, S3 = range(5), range(3)
print('=== A. MATCHER-FED (v27 checkpoint, shipped tau), 5 seeds')
show('7-Scenes',   run(lambda: cache_cases('scratchpad_7s_v27.pkl'), 2.5, 2000, S5), 2.5)
show('KITTI mono_best', run(lambda: cache_cases('scratchpad_kitti_monobest_v27.pkl'), 3, 4000, S5), 3)
show('KITTI submap',    run(lambda: cache_cases('scratchpad_kitti_submap_v27.pkl'), 3, 4000, S5), 3)
print('=== B. MATCHER-FREE (GT corr + outliers, 15% inliers), 3 seeds, tau retuned')
show('7-Scenes',   run(lambda: corr_cases('test_data/7scenes/noisy_corr_15/*.npz'), 8, 2000, S3), 8)
show('KITTI camlines', run(lambda: corr_cases('test_data/kitti/noisy_corr_15/*.npz'), 6, 4000, S3), 6)
show('KITTI mono_best', run(lambda: corr_cases('test_data/kitti/mono_noisy_corr_15/*.npz'), 6, 4000, S3), 6)
show('KITTI submap',    run(lambda: corr_cases('test_data/kitti/submap_noisy_corr_15/*.npz'), 6, 4000, S3), 6)
print('=== C. ORACLE (pure GT correspondences, no outliers), 3 seeds')
show('7-Scenes',   run(lambda: corr_cases('test_data/7scenes/gt_corr/*.npz', True), 8, 2000, S3), 8)
show('KITTI mono_best', run(lambda: corr_cases('test_data/kitti/gt_corr/*_mono_best.npz', True), 6, 4000, S3), 6)
show('KITTI submap',    run(lambda: corr_cases('test_data/kitti/submap_gt_corr/*_Q*.npz', True), 6, 4000, S3), 6)
