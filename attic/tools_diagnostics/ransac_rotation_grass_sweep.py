"""
RANSAC rotation with FULL G(2,4) principal-angle outlier rejection (the actual
proposal: minimise Grassmann distance, principal angle for outlier rejection).
Rotation solved from 2 direction correspondences; inliers counted by the MAX
principal angle between the transformed query line and the ref line on the
affine Grassmannian Y_z embedding (foot points centred per cloud + query scaled
by s0 to remove translation & scale) — this SEES POSITION, so a 180 flip that
survives direction-only scoring is rejected here.
Reads tools/_rot_cache.npz (must include p0q/p0r/s0). Run: python tools/ransac_rotation_grass_sweep.py
"""
import sys, numpy as np
sys.path.insert(0, 'third_party/ScalePluckerNet')
from lib.sim3_solver import solve_rotation_l1


def rot_err(R, Rgt):
    return float(np.degrees(np.arccos(np.clip((np.trace(R @ Rgt.T) - 1) / 2, -1, 1))))


def _rot_from_2(a1, a2, b1, b2):
    out = []
    for sa in (1.0, -1.0):
        for sb in (1.0, -1.0):
            A = np.stack([sa * a1, sb * a2, np.cross(sa * a1, sb * a2)], 1)
            B = np.stack([b1, b2, np.cross(b1, b2)], 1)
            U, _, Vt = np.linalg.svd(B @ A.T)
            out.append(U @ np.diag([1., 1., float(np.linalg.det(U @ Vt))]) @ Vt)
    return out


def _yz(p0, d):                       # (...,3),(...,3) -> (...,4,2)
    one = np.ones_like(p0[..., :1]); zero = np.zeros_like(p0[..., :1])
    c0 = np.concatenate([p0, one], -1); c0 = c0 / (np.linalg.norm(c0, axis=-1, keepdims=True) + 1e-12)
    c1 = np.concatenate([d, zero], -1)
    c1 = c1 - c0 * (c1 * c0).sum(-1, keepdims=True)
    c1 = c1 / (np.linalg.norm(c1, axis=-1, keepdims=True) + 1e-12)
    return np.stack([c0, c1], -1)


def _s2(M):                           # smaller singular value of (...,2,2), analytic
    F = (M ** 2).sum((-1, -2))
    det = M[..., 0, 0] * M[..., 1, 1] - M[..., 0, 1] * M[..., 1, 0]
    disc = np.sqrt(np.clip(F * F - 4 * det * det, 0, None))
    return np.sqrt(np.clip((F - disc) * 0.5, 0, 1))     # = cos(max principal angle)


def ransac_grass(dq, dr, p0q, p0r, s0, w=None, thresh_deg=12.0, n_samples=800, seed=0):
    N = len(dq)
    if N < 2:
        return np.eye(3), 0
    rng = np.random.default_rng(seed)
    cosT = np.cos(np.deg2rad(thresh_deg))
    p0q = p0q - p0q.mean(0); p0r = p0r - p0r.mean(0)        # remove translation
    Qr = _yz(p0r, dr)                                       # (N,4,2)
    p = (w / w.sum()) if (w is not None and w.sum() > 0) else None
    I = rng.choice(N, n_samples, p=p); J = rng.choice(N, n_samples, p=p)
    Rs = []
    for it in range(n_samples):
        i, j = int(I[it]), int(J[it])
        if i != j:
            Rs.extend(_rot_from_2(dq[i], dq[j], dr[i], dr[j]))
    if not Rs:
        return np.eye(3), 0
    Rs = np.stack(Rs)                                       # (H,3,3)
    best_inl, bestR = -1, Rs[0]
    for lo in range(0, len(Rs), 400):                      # chunk hypotheses
        Rc = Rs[lo:lo + 400]                               # (h,3,3)
        dq_t = np.einsum('hij,nj->hni', Rc, dq)
        p0q_t = s0 * np.einsum('hij,nj->hni', Rc, p0q)
        Qq = _yz(p0q_t, dq_t)                              # (h,N,4,2)
        M = np.einsum('hnak,nal->hnkl', Qq, Qr)            # (h,N,2,2)
        inl = (_s2(M) > cosT).sum(1)                       # (h,)
        m = int(inl.argmax())
        if inl[m] > best_inl:
            best_inl, bestR = int(inl[m]), Rc[m]
    # refine on the G(2,4) inliers (direction L1 IRLS, sign-invariant)
    dq_t = dq @ bestR.T; p0q_t = s0 * (p0q @ bestR.T)
    s2 = _s2(np.einsum('nak,nal->nkl', _yz(p0q_t, dq_t), Qr))
    mask = s2 > cosT
    if mask.sum() >= 3:
        bestR = solve_rotation_l1(dq[mask].T, dr[mask].T)
    return bestR, best_inl


def main():
    z = np.load('tools/_rot_cache.npz')
    labels = sorted({k.split('|')[0] for k in z.files})
    print(f'loaded {len(labels)} pairs (G(2,4) principal-angle rejection)\n')
    print('=== per-pair (topK=200, thresh=12) ===')
    for lab in labels:
        dq, dr = z[lab+'|dq'][:200], z[lab+'|dr'][:200]
        p0q, p0r = z[lab+'|p0q'][:200], z[lab+'|p0r'][:200]
        s0, w, R = float(z[lab+'|s0']), z[lab+'|w'][:200], z[lab+'|R']
        Rr, n = ransac_grass(dq, dr, p0q, p0r, s0, w=w)
        e = rot_err(Rr, R); mark = ' <-- FAIL' if e > 15 else ''
        print(f'  {lab:<18} ransac_R={e:6.1f}  inliers={n:3d}{mark}')

    print('\n=== sweep: <5 / <10 / <15deg counts, median (n=%d) ===' % len(labels))
    print(f"{'thresh':>7}{'topK':>6}{'<5':>5}{'<10':>5}{'<15':>5}{'med':>7}")
    for topk in (100, 200, 400):
        for th in (8.0, 12.0, 16.0, 20.0):
            errs = []
            for lab in labels:
                Rr, _ = ransac_grass(z[lab+'|dq'][:topk], z[lab+'|dr'][:topk],
                                     z[lab+'|p0q'][:topk], z[lab+'|p0r'][:topk],
                                     float(z[lab+'|s0']), w=z[lab+'|w'][:topk], thresh_deg=th)
                errs.append(rot_err(Rr, z[lab+'|R']))
            e = np.array(errs)
            print(f'{th:>7.0f}{topk:>6}{int((e<5).sum()):>5}{int((e<10).sum()):>5}'
                  f'{int((e<15).sum()):>5}{np.median(e):>7.2f}')


if __name__ == '__main__':
    main()
