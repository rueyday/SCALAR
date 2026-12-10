"""Shared helpers for the spacecraft cell -- SOLVER-INDEPENDENT on purpose.

`read_db`, `align_to_gt` (rotation-aware), `umeyama_sim3` and `gt_corr` (the benchmark GT-correspondence rule) live
here, independent of the solver, so the dataset builds while the solver is edited.  data_prep/indoor/validate_splp_maps.py,
research/studies/audit_cells.py and research/studies/isdf_scannetpp.py import them from here (all_cells_benchmark.py, the old home of
gt_corr, was deleted 2026-11-06).
"""
import msgpack
import numpy as np

MIN_RATIO, MIN_CORR, MIN_LINES = 2.0, 12, 20


def quat_to_R(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def read_db(path, min_len=0.05, with_rot=False):
    """-> (segments (n,6), keyframe timestamps, keyframe centres[, Rwc])."""
    with open(path, 'rb') as f:
        d = msgpack.unpack(f, raw=False, strict_map_key=False)
    P = np.array([v['pos_w'] for v in d.get('landmarks_line', {}).values()], float).reshape(-1, 6)
    if len(P):
        P = P[np.linalg.norm(P[:, 3:6] - P[:, :3], axis=1) > min_len]
    kfs = sorted(d['keyframes'].values(), key=lambda k: k['ts'])
    ts = np.array([k['ts'] for k in kfs], float)
    Rcw = [quat_to_R(k['rot_cw']) for k in kfs]
    C = np.array([-Rc.T @ np.asarray(k['trans_cw'], float) for Rc, k in zip(Rcw, kfs)]).reshape(-1, 3)
    if with_rot:
        return P, ts, C, np.array([Rc.T for Rc in Rcw])
    return P, ts, C


def load_gt(path):
    a = np.loadtxt(path, comments='#')
    return a[:, 0], a[:, 1:4], np.array([quat_to_R(q) for q in a[:, 4:8]])


def umeyama_sim3(src, dst):
    mu_s, mu_d = src.mean(0), dst.mean(0)
    Sc, Dc = src - mu_s, dst - mu_d
    U, Dg, Vt = np.linalg.svd((Dc.T @ Sc) / len(src))
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    Rm = U @ S @ Vt
    s = float((Dg * np.diag(S)).sum() / ((Sc ** 2).sum() / len(src) + 1e-12))
    return s, Rm, mu_d - s * (Rm @ mu_s)


def _rot_procrustes(Ra, Rb):
    M = sum(B @ A.T for A, B in zip(Ra, Rb))
    U, _, Vt = np.linalg.svd(M)
    D = np.eye(3)
    D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    return U @ D @ Vt


def align_to_gt(ts, C, gt_path, tol=0.05, Rwc=None):
    """SLAM world -> GT frame Sim(3) from keyframe poses (rotation-aware).
    -> (s, R, t, ate_median, n_matched) or None."""
    gts, gtp, gtR = load_gt(gt_path)
    if len(ts) < 10:
        return None
    i = np.clip(np.searchsorted(gts, ts), 1, len(gts) - 1)
    i = np.where(np.abs(gts[i - 1] - ts) <= np.abs(gts[i] - ts), i - 1, i)
    ok = np.abs(gts[i] - ts) < tol
    if ok.sum() < 10:
        return None
    A, B = C[ok], gtp[i[ok]]
    if Rwc is not None:
        Rm = _rot_procrustes(Rwc[ok], gtR[i[ok]])
        Aa = A @ Rm.T
        s = float(np.sqrt(((B - B.mean(0)) ** 2).sum() / max(((Aa - Aa.mean(0)) ** 2).sum(), 1e-12)))
        t = B.mean(0) - s * Aa.mean(0)
    else:
        s, Rm, t = umeyama_sim3(A, B)
    ate = float(np.median(np.linalg.norm(s * A @ Rm.T + t - B, axis=1)))
    return s, Rm, t, ate, int(ok.sum())


def apply(Q, s, Rm, t):
    return np.hstack([s * Q[:, :3] @ Rm.T + t, s * Q[:, 3:6] @ Rm.T + t])


def gt_corr(Mt, L, ang=10.0, perp=0.15, ov=0.3):
    """Same-infinite-line correspondences. Mt = query lines ALREADY in ref frame."""
    a, b = Mt[:, :3], Mt[:, 3:6]
    dm = b - a; dm = dm / (np.linalg.norm(dm, axis=1, keepdims=True) + 1e-9)
    c = L[:, :3]; dl = L[:, 3:6] - L[:, :3]
    ll = np.linalg.norm(dl, axis=1, keepdims=True); dq = dl / (ll + 1e-9)
    ok = np.abs(dm @ dq.T) > np.cos(np.deg2rad(ang))
    pa = np.linalg.norm(np.cross(a[:, None, :] - c[None], dq[None]), axis=2)
    pb = np.linalg.norm(np.cross(b[:, None, :] - c[None], dq[None]), axis=2)
    ok &= np.maximum(pa, pb) < perp
    ta = np.einsum('qld,ld->ql', (a[:, None, :] - c[None]).astype(float), dq)
    tb = np.einsum('qld,ld->ql', (b[:, None, :] - c[None]).astype(float), dq)
    lo, hi = np.minimum(ta, tb), np.maximum(ta, tb)
    ok &= (np.minimum(hi, ll.T) - np.maximum(lo, 0.0)) > ov * np.minimum(hi - lo, ll.T)
    sc = np.where(ok, -np.maximum(pa, pb), -np.inf)
    best = sc.argmax(1); has = np.isfinite(sc.max(1))
    return np.nonzero(has)[0], best[has]


def nn_perp(Q, L):
    c = L[:, :3]; dl = L[:, 3:6] - L[:, :3]
    dq = dl / (np.linalg.norm(dl, axis=1, keepdims=True) + 1e-9)
    pa = np.linalg.norm(np.cross(Q[:, None, :3] - c[None], dq[None]), axis=2)
    pb = np.linalg.norm(np.cross(Q[:, None, 3:6] - c[None], dq[None]), axis=2)
    return float(np.median(np.maximum(pa, pb).min(1)))


def rand_rot(rng):
    U, _, Vt = np.linalg.svd(rng.normal(size=(3, 3)))
    Rm = U @ Vt
    return Rm * np.sign(np.linalg.det(Rm))


def screen(Qt, L, perp, nnull=8, seed=0):
    """Map screen in the validate_splp_maps sense: align / null / ratio / corr.
    One random rotation per null draw applied to BOTH endpoints (the original
    draws a separate rotation per endpoint, which shreds the segments and
    inflates the null)."""
    align = nn_perp(Qt, L)
    rng = np.random.default_rng(seed)
    ctr = Qt[:, :3].mean(0)
    nulls = []
    for _ in range(nnull):
        Rr = rand_rot(rng)
        nulls.append(nn_perp(np.hstack([(Qt[:, :3] - ctr) @ Rr.T + ctr, (Qt[:, 3:6] - ctr) @ Rr.T + ctr]), L))
    null = float(np.median(nulls))
    qi, _ = gt_corr(Qt, L, perp=perp)
    return dict(align=align, null=null, ratio=null / max(align, 1e-9), corr=int(len(qi)))
