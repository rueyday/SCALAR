"""Full 7-Scenes benchmark for Sim3Solver variants.
Usage: bench_sim3_solver.py <ckpt> [variant: base|pcm|pcm_fast|...]

(Moved from session scratchpad 2026-07-11 so it survives session resets.)
2026-07-16 seq01-ref 37-pair set (v4 ckpt, same-session): `unified`
(=defaults, matcher-only) 14/37 @5deg 19/37 @10deg; `arb` 14/37 @5deg
22/37 @10deg, med 3.6%/5.12deg/0.22m. Numbers do NOT reproduce across
sessions (GPU-numerics-sensitive matcher forward) — same-session A/B only.
"""
import glob
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, 'tools'); sys.path.insert(0, 'third_party/ScalePluckerNet')
from analyze_real_noise import read_db, load_segments, load_keyframes
from eval_registration_gt import (gt_alignment, compose_gt, load_network,
                                  segments_to_plucker, rot_err_deg)
from lib.sim3_solver import Sim3Solver

CKPT = sys.argv[1]
VAR = sys.argv[2] if len(sys.argv) > 2 else 'base'
KW = dict(full=dict(refine=True, verify='segment'),
          hyb=dict(refine=False, verify='moment', bound_scale=True),
          top100=dict(topk=100),
          top50=dict(topk=50),
          t_tight=dict(verify_taus=(0.15, 0.3)),
          t_loose=dict(verify_taus=(0.3, 0.6)),
          t_tri=dict(verify_taus=(0.1, 0.2, 0.4)),
          t_wide=dict(verify_taus=(0.2, 0.4, 0.8)),
          a15=dict(verify_ang=15.0),
          a25=dict(verify_ang=25.0),
          combo=dict(verify_taus=(0.1, 0.2, 0.4), verify_ang=25.0),
          combo100=dict(verify_taus=(0.1, 0.2, 0.4), topk=100),
          # defaults now = matcher-driven (arbitrate=False), PCM proposal
          # filter + halved rotation budget
          base=dict(),                       # alias of unified since 07-16
          arb=dict(arbitrate=True),          # matcher-free safety net (2x)
          nor2=dict(round2=False, arbitrate=False),
          u_perp=dict(verify='perp'),
          u_perp_nor2=dict(verify='perp', round2=False),
          u_both=dict(verify='both', arbitrate=False),
          unified=dict(),   # bare defaults = the method
          traj0=dict(traj_weight=0.0),  # trajectory term OFF (pre-traj baseline)
          corrfree=dict(),  # register(prob=None): correspondence-free
                            # baseline (matcher output ignored entirely)
          noprior=dict(bound_scale=False),  # remove extent-ratio scale prior
                            # (no ±band, no log-normal reward; sweep s0/5..s0*5)
          ts_nopcm=dict(pcm=False),                       # PCM prefilter OFF
          ts_nopolish=dict(polish=False),                 # post-refinement OFF
          ts_noboth=dict(pcm=False, polish=False),        # both OFF
          oldprior=dict(bound_scale=True),                # reconstruct old prior
          oldprior_np=dict(bound_scale=True, polish=False),
          pf3_np=dict(polish=False),                      # prior-free, no polish
          u_both_ladder=dict(verify='both',
                             verify_taus=(0.025, 0.05, 0.1, 0.2, 0.4)),
          u_ladder=dict(verify='perp',
                        verify_taus=(0.0125, 0.025, 0.05, 0.1, 0.2, 0.4)),
          # ablations relative to the ARBITRATED variant (2026-07-16, v4):
          abl_moment=dict(arbitrate=True, verify='moment'),
          abl_perp=dict(arbitrate=True, verify='perp'),
          abl_nopolish=dict(arbitrate=True, polish=False),
          abl_nor2=dict(arbitrate=True, round2=False),
          abl_nopcm_full=dict(arbitrate=True, pcm=False, rot_hyp=24000,
                              rot_grid=16000, rot_peaks=12),
          abl_nopcm_fast=dict(arbitrate=True, pcm=False),
          # ablations relative to the SHIPPED matcher-only defaults (paper
          # tab:ablation, v5 ckpt, 37-pair seq01-ref set):
          m_moment=dict(verify='moment'),
          m_perp=dict(verify='perp'),
          m_nopolish=dict(polish=False),
          m_nor2=dict(round2=False),
          m_nopcm_full=dict(pcm=False, rot_hyp=24000, rot_grid=16000,
                            rot_peaks=12),
          m_nopcm_fast=dict(pcm=False),
          # solver-accuracy experiments (user 2026-07-19): stricter PCM +
          # tighter final-refit association
          grass=dict(verify='grass'),
          grass_t2=dict(verify='grass', verify_taus=(0.05,0.1,0.2)),
          hk3=dict(rot_hyp_k=3),
          hk5=dict(rot_hyp_k=5),
          hk10=dict(rot_hyp_k=10),
          pcm_s1=dict(pcm_keep_frac=0.3),
          pcm_s2=dict(pcm_sigma_ang=4.0, pcm_sigma_s=0.15),
          pcm_s3=dict(pcm_keep_frac=0.3, pcm_sigma_ang=4.0,
                      pcm_sigma_s=0.15),
          pol_t15=dict(polish_tau=0.15),
          pol_t10=dict(polish_tau=0.1),
          strict_combo=dict(pcm_keep_frac=0.3, pcm_sigma_ang=4.0,
                            pcm_sigma_s=0.15, polish_tau=0.15),
          # ablations relative to the shipped defaults:
          nopcm=dict(pcm=False, rot_hyp=24000, rot_grid=16000,
                     rot_peaks=12),          # pre-PCM full-budget method
          nopcm_fast=dict(pcm=False),        # reduced budget without PCM
          pcm_full=dict(rot_hyp=24000, rot_grid=16000, rot_peaks=12),
          pcm_nogrid=dict(rot_grid=0),
          hyb0=dict(refine=False, verify='moment', bound_scale=True,
                    rot_grid=0),
          lean=dict(refine=False, verify='moment', bound_scale=False))[VAR]
VALIDITY_DROP = {'stairs/seq05', 'stairs/seq06'}

dev = torch.device('cpu') if os.environ.get('EVAL_CPU') else torch.device('cuda', 0)
model = load_network(CKPT, dev)
rows = []
times = []
for scene in ['chess', 'fire', 'heads', 'office', 'pumpkin',
              'redkitchen', 'stairs']:
    sd = f'test_data/7scenes/{scene}'
    rdbs = sorted(glob.glob(os.path.join(sd, '*_rgbd.db')))
    if not rdbs:
        continue
    rgbd_db = read_db(rdbs[0])
    rseq = os.path.basename(rdbs[0]).replace('_rgbd.db', '')
    rgbd_al, _ = gt_alignment(rgbd_db, os.path.join(sd, rseq, 'gt_tum.txt'), 0.3)
    if rgbd_al is None:
        continue
    r1, r2 = load_segments(rgbd_db, len_percentile=40)
    _, r_kf = load_keyframes(rgbd_db)
    for mp in sorted(glob.glob(os.path.join(sd, '*_mono.db'))):
        seq = os.path.basename(mp).replace('_mono.db', '')
        label = f'{scene}/{seq}'
        mdb = read_db(mp)
        mal, _ = gt_alignment(mdb, os.path.join(sd, seq, 'gt_tum.txt'), 0.3)
        if mal is None:
            continue
        s_gt, R_gt, t_gt = compose_gt(mal, rgbd_al)
        t_gt = np.asarray(t_gt).reshape(3)
        q1, q2 = load_segments(mdb, len_percentile=40)
        if len(q1) < 10:
            continue
        if len(q1) > 400:
            k = np.random.default_rng(1).choice(len(q1), 400, replace=False)
            q1, q2 = q1[k], q2[k]
        _, q_kf = load_keyframes(mdb)
        solver = Sim3Solver((q1, q2), (r1, r2), device=dev,
                            q_traj=q_kf, r_traj=r_kf)
        p_q = segments_to_plucker(q1 * solver.alpha, q2 * solver.alpha)
        p_r = segments_to_plucker(r1 * solver.alpha, r2 * solver.alpha)
        std2 = float(p_q[:, :3].std()) + 1e-6
        nrm = lambda x: np.concatenate([x[:, :3] / std2, x[:, 3:]],
                                       1).astype(np.float32)
        with torch.no_grad():
            prob, _, _ = model(torch.from_numpy(nrm(p_r)[None]).to(dev),
                               torch.from_numpy(nrm(p_q)[None]).to(dev))
        t0 = time.time()
        s, R, t, info = solver.register(
            prob=None if VAR == 'corrfree' else prob[0], **KW)
        times.append(time.time() - t0)
        re = rot_err_deg(R, R_gt)
        se = abs(s - s_gt) / s_gt * 100
        te = float(np.linalg.norm(t - t_gt))
        rows.append((label, se, re, te))
        print(f'{label:<20} s_err={se:6.1f}%  rot={re:7.2f}  t={te:6.3f}m',
              flush=True)

kept = [(l, a, b, c) for l, a, b, c in rows if l not in VALIDITY_DROP]
a = np.array([(x, y, z) for _, x, y, z in kept])
print(f'\n[{VAR}] n={len(kept)} (validity-gated)  '
      f'med e_s={np.median(a[:,0]):.1f}%  med e_R={np.median(a[:,1]):.2f}  '
      f'med e_t={np.median(a[:,2]):.2f}m')
print(f'success @5deg: {((a[:,0]<10)&(a[:,1]<5)).sum()}/{len(kept)}   '
      f'@10deg: {((a[:,0]<10)&(a[:,1]<10)).sum()}/{len(kept)}   '
      f'@15deg: {((a[:,0]<10)&(a[:,1]<15)).sum()}/{len(kept)}   '
      f'avg {np.mean(times):.1f}s')
