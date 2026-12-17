"""2-line minimal solves on GT correspondence samples (ScanNet++ crease q3200): does the init matter?
Arms (best over the arm's own candidates vs GT rotation):
  closed   4 sign Kabsch candidates (+ twins), (t,s) LS            [8 candidates]
  ship     closed + 3 alternating steps each (shipped)              [8]
  conv     closed + 50 alternating steps each                       [8]
  id       identity init (R=I, t=0, s=1) + 50 steps, then + its 180-deg twin about n  [2]
  id_rot   same, but the query map first rotated by a random rotation (identity is frame-dependent)  [2]
Also: G(2,4) 2-line cost (4 - 2*overlap summed) at each arm's best candidate, vs at the GT pose.
"""
import sys, glob, zlib
import numpy as np
R0 = "/home/rueyday/scale-aware-cross-modal-registration"
sys.path.insert(0, f"{R0}/third_party/ScalePluckerNet"); sys.path.insert(0, f"{R0}/data_prep/common")
from line_prep import segments_to_plucker
from solver_legacy import _dir_foot, _procrustes, _solve_ts, _overlap, _basis
from solver_legacy import _alternation_step_batch
from scipy.spatial.transform import Rotation as Rot

def rot_err(Ra, Rb):
    c = (np.einsum('...ij,ij->...', Ra, Rb) - 1) / 2
    return np.degrees(np.arccos(np.clip(c, -1, 1)))

def polish(dq, fq, dr, fr, R, t, s, it):
    live = np.ones(len(R), bool)
    for _ in range(it):
        i = np.flatnonzero(live)
        if not len(i): break
        Rn, tn, sn, ok = _alternation_step_batch(dq[i], fq[i], dr[i], fr[i], R[i], t[i], s[i], 1e3)
        R[i[ok]], t[i[ok]], s[i[ok]] = Rn[ok], tn[ok], sn[ok]; live[i[~ok]] = False
    return R, t, s

def cost(dq, fq, dr, fr, R, t, s):   # per sample, 2-line projection cost, (N,)
    out = []
    for n in range(len(R)):
        Yr = _basis(dr[n], fr[n])
        out.append(float((4 - 2 * _overlap(R[n][None], t[n][None], np.array([s[n]]), dq[n], fq[n], Yr)[0]).sum()))
    return np.array(out)

rng = np.random.default_rng(0)
files = sorted(glob.glob(f"{R0}/evaluation/pairs_gt/scannetpp_crease_q3200/*.npz"))
files = [files[i] for i in rng.choice(len(files), 120, replace=False)]
E = {k: [] for k in ["closed", "ship", "conv", "id", "id_rot"]}; S = {k: [] for k in E}; C = {k: [] for k in list(E) + ["gt"]}
SK = []
for f in files:
    g = np.load(f)
    if len(g["qi"]) < 5: continue
    Pq = segments_to_plucker(g["q1"].astype(float), g["q2"].astype(float))
    Pr = segments_to_plucker(g["r1"].astype(float), g["r2"].astype(float))
    Rg, sg, tg = np.asarray(g["R_gt"]), float(g["s_gt"]), np.asarray(g["t_gt"])
    dq_all, fq_all = _dir_foot(Pq[g["qi"]]); dr_all, fr_all = _dir_foot(Pr[g["ri"]])
    mq_all, mr_all = Pq[g["qi"], :3], Pr[g["ri"], :3]
    T = rng.integers(0, len(g["qi"]), (400, 2)); T = T[T[:, 0] != T[:, 1]]
    sk = lambda d: np.linalg.norm(np.cross(d[T[:, 0]], d[T[:, 1]]), axis=-1)
    T = T[(sk(dq_all) > 0.3) & (sk(dr_all) > 0.3)][:100]
    if not len(T): continue
    dq, fq, dr, fr, mq, mr = (a[T] for a in (dq_all, fq_all, dr_all, fr_all, mq_all, mr_all))
    N = len(T)
    SK.append(np.minimum(np.linalg.norm(np.cross(dq[:, 0], dq[:, 1]), axis=-1), np.linalg.norm(np.cross(dr[:, 0], dr[:, 1]), axis=-1)))
    n = np.cross(dr[:, 0], dr[:, 1]); n /= np.linalg.norm(n, axis=-1, keepdims=True)
    Fn = 2 * n[:, :, None] * n[:, None, :] - np.eye(3)
    Rpp = _procrustes(dq, dr); Rpm = _procrustes(dq * np.array([1., -1.])[None, :, None], dr)
    Rc = np.concatenate([Rpp, Fn @ Rpp, Rpm, Fn @ Rpm]); idx = np.tile(np.arange(N), 4)
    tc, sc = _solve_ts(dq[idx], mq[idx], dr[idx], mr[idx], Rc)
    def best(Rs, ss, ts, ix, key):
        e = rot_err(Rs, Rg).reshape(-1, N); k = e.argmin(0); j = k * N + np.arange(N)
        E[key].append(e.min(0)); S[key].append(np.abs(ss[j] / sg - 1) * 100)
        C[key].append(cost(dq, fq, dr, fr, Rs[j], ts[j], ss[j]))
    best(Rc, sc, tc, idx, "closed")
    R1, t1, s1 = polish(dq[idx], fq[idx], dr[idx], fr[idx], Rc.copy(), tc.copy(), sc.copy(), 3); best(R1, s1, t1, idx, "ship")
    R2, t2, s2 = polish(dq[idx], fq[idx], dr[idx], fr[idx], R1.copy(), t1.copy(), s1.copy(), 47); best(R2, s2, t2, idx, "conv")
    C["gt"].append(cost(dq, fq, dr, fr, np.tile(Rg, (N, 1, 1)), np.tile(tg, (N, 1)), np.full(N, sg)))
    for key, Q in (("id", np.eye(3)), ("id_rot", Rot.random(random_state=int(rng.integers(1 << 30))).as_matrix())):
        # rotate the query frame by Q: d -> Q d, f -> Q f ; GT becomes Rg Q^T
        dqq, fqq = dq @ Q.T, fq @ Q.T
        Ri, ti, si = polish(dqq, fqq, dr, fr, np.tile(np.eye(3), (N, 1, 1)), np.zeros((N, 3)), np.ones(N), 50)
        Ri2 = np.concatenate([Ri, Fn @ Ri]) @ Q          # back to the original query frame
        tt, ss = np.concatenate([ti, ti]), np.concatenate([si, si])
        e = rot_err(Ri2, Rg).reshape(2, N); k = e.argmin(0); j = k * N + np.arange(N)
        E[key].append(e.min(0)); S[key].append(np.abs(ss[j] / sg - 1) * 100)
        C[key].append(cost(dq, fq, dr, fr, Ri2[j], tt[j], ss[j]))
SK = np.concatenate(SK)
print(f"{len(SK)} GT samples from {len(files)} pairs (skew > 0.3)")
for k in E:
    e, s, c = np.concatenate(E[k]), np.concatenate(S[k]), np.concatenate(C[k])
    print(f"{k:7s} rot<2 {np.mean(e<2):.3f} <5 {np.mean(e<5):.3f} <10 {np.mean(e<10):.3f} med {np.median(e):6.2f}  "
          f"scale% med {np.median(s):6.2f}  pose<5&sc<10 {np.mean((e<5)&(s<10)):.3f}  2-line cost med {np.median(c):.2e}")
print(f"GT pose 2-line cost med {np.median(np.concatenate(C['gt'])):.2e}")
