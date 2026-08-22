"""
Rotation-only experiment: can a SINGLE-rotation RANSAC replace the ~14-candidate
rotation stage now that the matcher is stronger?

Method (sign-invariant, principal-angle outlier rejection):
  * candidates = matcher top-K line pairs (query/ref directions), prob-weighted.
  * minimal sample = 2 correspondences -> rotation via Procrustes over
    [d_i, d_j, d_i x d_j] with all 4 sign combos (directions are sign-arbitrary).
  * inlier test = Grassmann distance on the 1-D DIRECTION subspaces, i.e. the
    principal angle  arccos(|R d_q . d_r|) < thresh  (sign-invariant by the |.|).
  * keep the single MAX-inlier rotation, then refine with sign-invariant L1 IRLS
    (EM sign alignment) on its inliers -> ONE optimal rotation.

A/B (same prob per pair) vs the shipped solver's rotation. Rotation error only.
Run: SIGN_INV=1 python tools/ransac_rotation.py <ckpt>
"""
import os, sys, glob
import numpy as np, torch
sys.path.insert(0, 'tools'); sys.path.insert(0, 'third_party/ScalePluckerNet')
from analyze_real_noise import read_db, load_segments, load_keyframes
from eval_registration_gt import (gt_alignment, compose_gt, load_network,
                                  segments_to_plucker, rot_err_deg)
from lib.sim3_solver import Sim3Solver, solve_rotation_l1

CKPT = sys.argv[1]
TOPK = 200
THRESH_DEG = 8.0
N_SAMPLES = 3000
VALIDITY_DROP = {'stairs/seq05', 'stairs/seq06'}
dev = torch.device('cpu') if os.environ.get('EVAL_CPU') else torch.device('cuda', 0)


def _rot_from_2(a1, a2, b1, b2):
    """4 sign-combo Procrustes rotations from 2 direction correspondences."""
    out = []
    for sa in (1.0, -1.0):
        for sb in (1.0, -1.0):
            A = np.stack([sa * a1, sb * a2, np.cross(sa * a1, sb * a2)], 1)
            B = np.stack([b1, b2, np.cross(b1, b2)], 1)
            U, _, Vt = np.linalg.svd(B @ A.T)
            R = U @ np.diag([1., 1., float(np.linalg.det(U @ Vt))]) @ Vt
            out.append(R)
    return out


def ransac_rotation(dq, dr, w=None, thresh_deg=THRESH_DEG, n_samples=N_SAMPLES, seed=0):
    """dq, dr: (N,3) unit directions of matched pairs. Returns (R, n_inliers)."""
    N = len(dq)
    if N < 2:
        return np.eye(3), 0
    rng = np.random.default_rng(seed)
    cosT = np.cos(np.deg2rad(thresh_deg))
    p = (w / w.sum()) if w is not None else None
    I = rng.choice(N, n_samples, p=p); J = rng.choice(N, n_samples, p=p)
    # build all hypotheses (4 sign combos each), then inlier-count them all at once
    Rs = []
    for it in range(n_samples):
        i, j = int(I[it]), int(J[it])
        if i == j:
            continue
        Rs.extend(_rot_from_2(dq[i], dq[j], dr[i], dr[j]))
    if not Rs:
        return np.eye(3), 0
    Rs = np.stack(Rs)                                   # (H, 3, 3)
    # |R d_q . d_r| for every hypothesis x correspondence, count inliers
    Rdq = np.einsum('hij,nj->hni', Rs, dq)              # (H, N, 3)
    c = np.abs(np.einsum('hni,ni->hn', Rdq, dr))        # (H, N)
    inl = (c > cosT).sum(1)                             # (H,)
    h = int(inl.argmax())
    R = Rs[h]
    # refine: sign-invariant L1 IRLS on this rotation's inliers
    ci = np.abs(np.einsum('ij,nj->ni', R, dq) * dr).sum(1) if False else \
         np.abs((dq @ R.T * dr).sum(1))
    mask = ci > cosT
    if mask.sum() >= 3:
        R = solve_rotation_l1(dq[mask].T, dr[mask].T)
    return R, int(mask.sum())


def unit(v):
    return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-12)


model = load_network(CKPT, dev)
rows = []
for scene in ['chess', 'fire', 'heads', 'office', 'pumpkin', 'redkitchen', 'stairs']:
    sd = f'test_data/7scenes/{scene}'
    rdbs = sorted(glob.glob(os.path.join(sd, '*_rgbd.db')))
    if not rdbs:
        continue
    rgbd_db = read_db(rdbs[0]); rseq = os.path.basename(rdbs[0]).replace('_rgbd.db', '')
    rgbd_al, _ = gt_alignment(rgbd_db, os.path.join(sd, rseq, 'gt_tum.txt'), 0.3)
    if rgbd_al is None:
        continue
    r1, r2 = load_segments(rgbd_db, len_percentile=40); _, r_kf = load_keyframes(rgbd_db)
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
        _, q_kf = load_keyframes(mdb)
        solver = Sim3Solver((q1, q2), (r1, r2), device=dev, q_traj=q_kf, r_traj=r_kf)
        p_q = segments_to_plucker(q1 * solver.alpha, q2 * solver.alpha)
        p_r = segments_to_plucker(r1 * solver.alpha, r2 * solver.alpha)
        std2 = float(p_q[:, :3].std()) + 1e-6
        nrm = lambda x: np.concatenate([x[:, :3] / std2, x[:, 3:]], 1).astype(np.float32)
        with torch.no_grad():
            prob, _, _ = model(torch.from_numpy(nrm(p_r)[None]).to(dev),
                               torch.from_numpy(nrm(p_q)[None]).to(dev))
        pt = prob[0]
        # shipped solver rotation (full pipeline)
        s_sh, R_sh, t_sh, info = solver.register(prob=pt)
        e_sh = rot_err_deg(R_sh, R_gt)
        # RANSAC rotation from the top-K matcher pairs
        _, f = torch.topk(pt.flatten(), min(TOPK, pt.numel())); W = pt.size(-1)
        ir = (f // W).cpu().numpy(); iq = (f % W).cpu().numpy()
        wgt = pt.flatten()[f].cpu().numpy().clip(min=0)
        dq = unit(p_q[iq, 3:].astype(float)); dr = unit(p_r[ir, 3:].astype(float))
        R_rs, ninl = ransac_rotation(dq, dr, w=wgt)
        e_rs = rot_err_deg(R_rs, R_gt)
        rows.append((label, e_sh, e_rs, ninl))
        flag = '  <== RANSAC worse' if e_rs > e_sh + 5 else ('  RANSAC better' if e_rs + 5 < e_sh else '')
        print(f'{label:<18} shipped_R={e_sh:6.1f}  ransac_R={e_rs:6.1f}  inliers={ninl:3d}{flag}', flush=True)

a = np.array([(x, y) for _, x, y, _ in rows])
print(f'\n=== rotation-only (n={len(rows)}) ===')
for tag, col in [('shipped', 0), ('ransac', 1)]:
    e = a[:, col]
    print(f'{tag:8s}  <5deg={int((e<5).sum()):2d}  <10deg={int((e<10).sum()):2d}  '
          f'<15deg={int((e<15).sum()):2d}  med={np.median(e):.2f}')
