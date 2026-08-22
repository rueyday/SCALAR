"""
Cache the matcher output per 7-Scenes pair ONCE (the only heavy step), so RANSAC
rotation parameter sweeps run instantly with no model / no register() in the loop.
Saves top-K matched directions (dq, dr), match weights, and R_gt per pair to
tools/_rot_cache.npz. Run: SIGN_INV=1 EVAL_CPU=1 python tools/cache_rotation_data.py <ckpt>
"""
import os, sys, glob
import numpy as np, torch
sys.path.insert(0, 'tools'); sys.path.insert(0, 'third_party/ScalePluckerNet')
from analyze_real_noise import read_db, load_segments
from eval_registration_gt import gt_alignment, compose_gt, load_network, segments_to_plucker
from lib.sim3_solver import Sim3Solver

CKPT = sys.argv[1]
TOPK = 400
VALIDITY_DROP = {'stairs/seq05', 'stairs/seq06'}
dev = torch.device('cpu') if os.environ.get('EVAL_CPU') else torch.device('cuda', 0)
model = load_network(CKPT, dev)

cache = {}
for scene in ['chess', 'fire', 'heads', 'office', 'pumpkin', 'redkitchen', 'stairs']:
    sd = f'test_data/7scenes/{scene}'
    rdbs = sorted(glob.glob(os.path.join(sd, '*_rgbd.db')))
    if not rdbs:
        continue
    rgbd_db = read_db(rdbs[0]); rseq = os.path.basename(rdbs[0]).replace('_rgbd.db', '')
    rgbd_al, _ = gt_alignment(rgbd_db, os.path.join(sd, rseq, 'gt_tum.txt'), 0.3)
    if rgbd_al is None:
        continue
    r1, r2 = load_segments(rgbd_db, len_percentile=40)
    for mp in sorted(glob.glob(os.path.join(sd, '*_mono.db'))):
        seq = os.path.basename(mp).replace('_mono.db', ''); label = f'{scene}/{seq}'
        if label in VALIDITY_DROP:
            continue
        mdb = read_db(mp); mal, _ = gt_alignment(mdb, os.path.join(sd, seq, 'gt_tum.txt'), 0.3)
        if mal is None:
            continue
        s_gt, R_gt, t_gt = compose_gt(mal, rgbd_al)
        q1, q2 = load_segments(mdb, len_percentile=40)
        if len(q1) < 10:
            continue
        if len(q1) > 400:
            k = np.random.default_rng(1).choice(len(q1), 400, replace=False); q1, q2 = q1[k], q2[k]
        solver = Sim3Solver((q1, q2), (r1, r2), device=dev)
        p_q = segments_to_plucker(q1 * solver.alpha, q2 * solver.alpha)
        p_r = segments_to_plucker(r1 * solver.alpha, r2 * solver.alpha)
        std2 = float(p_q[:, :3].std()) + 1e-6
        nrm = lambda x: np.concatenate([x[:, :3] / std2, x[:, 3:]], 1).astype(np.float32)
        with torch.no_grad():
            prob, _, _ = model(torch.from_numpy(nrm(p_r)[None]).to(dev),
                               torch.from_numpy(nrm(p_q)[None]).to(dev))
        pt = prob[0]
        _, f = torch.topk(pt.flatten(), min(TOPK, pt.numel())); W = pt.size(-1)
        ir = (f // W).cpu().numpy(); iq = (f % W).cpu().numpy()
        w = pt.flatten()[f].cpu().numpy().clip(min=0)
        du = lambda v: (v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-12)).astype(np.float32)
        dq = du(p_q[iq, 3:].astype(float)); dr = du(p_r[ir, 3:].astype(float))
        # foot points p0 = m x d (alpha-normalized frame), for the full G(2,4)
        # principal-angle inlier test (position-coupled, breaks 180 flips)
        p0q = np.cross(p_q[iq, :3], p_q[iq, 3:]).astype(np.float32)
        p0r = np.cross(p_r[ir, :3], p_r[ir, 3:]).astype(np.float32)
        cache[label + '|dq'] = dq
        cache[label + '|dr'] = dr
        cache[label + '|p0q'] = p0q
        cache[label + '|p0r'] = p0r
        cache[label + '|s0'] = np.float32(solver.s0)
        cache[label + '|w'] = w.astype(np.float32)
        cache[label + '|R'] = R_gt.astype(np.float32)
        print(f'cached {label}  (K={len(w)})', flush=True)

np.savez('tools/_rot_cache.npz', **cache)
print(f'\nwrote tools/_rot_cache.npz  ({len(cache)//4} pairs)')
