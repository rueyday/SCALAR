"""Cost of the inlier TEST per (hypothesis, correspondence), ours vs the separate direction + foot tests (scoring_ablation.py).
All three share the transform (v = R dq, p = foot of s R fq + t), timed separately. float32 (as the C++ counter), numpy,
one thread, real hypothesis sets from the 15% oracle (C2 hypotheses, nsamp 3000).
  ours  overlap = (v.dr)^2 + (v.fr)^2 ir^2 + ((p.dr)^2 + (p.fr + 1)^2 ir^2) / (1 + |p|^2)  > thr   (the C++ expansion; sign-free)
  box   |v.dr| > cos(a)  AND  |p - fr|^2 < f^2                                                      (sign via |.|)
  ell   sg = sign(v.dr); |v - sg dr|^2 / A^2 + |p - fr|^2 / F^2 < 1                                  (sign per match)"""
import os, sys, time, glob
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
R0 = "/home/rueyday/scale-aware-cross-modal-registration"
sys.path.insert(0, f"{R0}/research/studies"); sys.path.insert(0, f"{R0}/third_party/ScalePluckerNet")
import scoring_ablation as S

def bench(fn, reps=5):
    best = 1e9
    for _ in range(reps):
        t0 = time.perf_counter(); fn(); best = min(best, time.perf_counter() - t0)
    return best

rows = []
fs = sorted(glob.glob(f"{R0}/evaluation/unified_ref/pairs_crease_full/*.npz"))[:400:40] + \
     sorted(glob.glob(f"{R0}/evaluation/unified_ref/space_new/*/*.npz"))[::60] + sorted(glob.glob(f"{R0}/evaluation/unified_ref/spires_shipped/*/*.npz"))[::20]
for f in fs:
    pid, ngt, d = S.corr(f, 3200)
    if d is None: continue
    C, H = S.hypotheses(d["p_q"], d["p_r"], d["P"], d["topk"], 0)
    if H is None: continue
    R, t, s = (x[:2048].astype(np.float32) for x in H)
    dq, fq, dr, fr = (x.astype(np.float32) for x in C)
    ir2 = (1.0 / (1.0 + (fr * fr).sum(-1))).astype(np.float32)
    ca, F2, A2 = np.float32(np.cos(np.radians(10))), np.float32(0.05 ** 2 * d["ext"] ** 2), np.float32((2 * np.sin(np.radians(5))) ** 2)
    def transform():
        v = np.einsum('hij,kj->hki', R, dq)
        p = s[:, None, None] * np.einsum('hij,kj->hki', R, fq) + t[:, None, :]
        p -= v * (v * p).sum(-1, keepdims=True)
        return v, p
    v, p = transform()
    dot = lambda a, b: np.einsum('hki,ki->hk', a, b)
    def ours():
        vd, vf, pd, pf = dot(v, dr), dot(v, fr), dot(p, dr), dot(p, fr)
        pp = np.einsum('hki,hki->hk', p, p)
        return ((vd * vd + vf * vf * ir2 + (pd * pd + (pf + 1) ** 2 * ir2) / (1 + pp)) > 1.984).sum(1)
    def box():
        e = p - fr
        return ((np.abs(dot(v, dr)) > ca) & (np.einsum('hki,hki->hk', e, e) < F2)).sum(1)
    def ell():
        sg = np.sign(dot(v, dr))
        u = v - sg[..., None] * dr; e = p - fr
        return (np.einsum('hki,hki->hk', u, u) / A2 + np.einsum('hki,hki->hk', e, e) / F2 < 1).sum(1)
    n = len(R) * len(dq)
    rows.append([n, bench(transform) / n * 1e9, bench(ours) / n * 1e9, bench(box) / n * 1e9, bench(ell) / n * 1e9])
    print(f"{os.path.basename(f)[:30]:30s} H {len(R)} K {len(dq)}  ns/test: transform {rows[-1][1]:.2f} ours {rows[-1][2]:.2f} "
          f"box {rows[-1][3]:.2f} ell {rows[-1][4]:.2f}", flush=True)
r = np.array(rows)
print(f"\nmedian ns per (hypothesis, correspondence) over {len(r)} pairs: transform {np.median(r[:,1]):.2f} | test: ours {np.median(r[:,2]):.2f} "
      f"box {np.median(r[:,3]):.2f} ell {np.median(r[:,4]):.2f} | total: ours {np.median(r[:,1]+r[:,2]):.2f} box {np.median(r[:,1]+r[:,3]):.2f} "
      f"ell {np.median(r[:,1]+r[:,4]):.2f}")
