"""
Fast RANSAC-rotation parameter sweep from tools/_rot_cache.npz (no model/register).
Sweeps principal-angle inlier threshold x top-K; reports rotation-error gate counts.
Run after cache_rotation_data.py:  python tools/ransac_rotation_sweep.py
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


def ransac_rotation(dq, dr, w=None, thresh_deg=8.0, n_samples=3000, seed=0):
    N = len(dq)
    if N < 2:
        return np.eye(3), 0
    rng = np.random.default_rng(seed)
    cosT = np.cos(np.deg2rad(thresh_deg))
    p = (w / w.sum()) if (w is not None and w.sum() > 0) else None
    I = rng.choice(N, n_samples, p=p); J = rng.choice(N, n_samples, p=p)
    Rs = []
    for it in range(n_samples):
        i, j = int(I[it]), int(J[it])
        if i != j:
            Rs.extend(_rot_from_2(dq[i], dq[j], dr[i], dr[j]))
    if not Rs:
        return np.eye(3), 0
    Rs = np.stack(Rs)
    c = np.abs(np.einsum('hni,ni->hn', np.einsum('hij,nj->hni', Rs, dq), dr))
    inl = (c > cosT).sum(1)
    R = Rs[int(inl.argmax())]
    mask = np.abs((dq @ R.T * dr).sum(1)) > cosT
    if mask.sum() >= 3:
        R = solve_rotation_l1(dq[mask].T, dr[mask].T)
    return R, int(mask.sum())


def main():
    z = np.load('tools/_rot_cache.npz')
    labels = sorted({k.split('|')[0] for k in z.files})
    print(f'loaded {len(labels)} pairs from cache\n')
    # shipped rotation reference (bench_sim3_solver base, this session): only
    # chess05 (84) and stairs02 (45) fail <15deg; everything else <7deg.
    print('=== per-pair (topK=200, thresh=8) ===')
    for lab in labels:
        dq, dr, w, R = z[lab+'|dq'], z[lab+'|dr'], z[lab+'|w'], z[lab+'|R']
        Rr, n = ransac_rotation(dq[:200], dr[:200], w[:200])
        e = rot_err(Rr, R)
        mark = ' <-- FAIL' if e > 15 else ''
        print(f'  {lab:<18} ransac_R={e:6.1f}  inliers={n:3d}{mark}')

    print('\n=== sweep: <5 / <10 / <15deg counts, median (n=%d) ===' % len(labels))
    print(f"{'thresh':>7}{'topK':>6}{'<5':>5}{'<10':>5}{'<15':>5}{'med':>7}")
    for topk in (100, 200, 400):
        for th in (5.0, 6.0, 8.0, 10.0, 12.0):
            errs = []
            for lab in labels:
                dq, dr, w, R = z[lab+'|dq'], z[lab+'|dr'], z[lab+'|w'], z[lab+'|R']
                Rr, _ = ransac_rotation(dq[:topk], dr[:topk], w[:topk], thresh_deg=th)
                errs.append(rot_err(Rr, R))
            e = np.array(errs)
            print(f'{th:>7.0f}{topk:>6}{int((e<5).sum()):>5}{int((e<10).sum()):>5}'
                  f'{int((e<15).sum()):>5}{np.median(e):>7.2f}')


if __name__ == '__main__':
    main()
