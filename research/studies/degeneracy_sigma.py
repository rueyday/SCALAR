"""Does sigma_min of the 2-line (t, s) least-squares system identify degenerate minimal samples?
GT-correspondence 2-line samples (ScanNet++ crease q3200, 80 pairs, <= 100 skew-gated samples each), closed form with the
CORRECT sign family (as C2 would pick on exact data): rotation and scale error vs candidate degeneracy measures:
  smin_raw   sigma_min of A = [-[v]x | R m_q] (6x4), the system _solve_ts solves
  smin_col   sigma_min after column normalisation (removes the query-scale factor of the s column)
  skew       |d1 x d2| (the shipped gate's measure)
  h_r        common-perpendicular distance of the two REFERENCE lines, metres (reference is metric)
  h_q/ext    same on the query lines, / the query map's extent (scale-free within the query map)
and the frame dependence of smin: the same sample after shifting the query origin by 1 query-map extent / scaling the query x10.
Spearman rho of each measure with the scale error (negative = smaller measure -> larger error)."""
import sys, glob
import numpy as np
from scipy.stats import spearmanr
R0 = "/home/rueyday/scale-aware-cross-modal-registration"
sys.path.insert(0, f"{R0}/third_party/ScalePluckerNet"); sys.path.insert(0, f"{R0}/data_prep/common")
from line_prep import segments_to_plucker
from lib.sim3_solver import _dir_foot, _procrustes, _solve_ts, _skew


def rot_err(Ra, Rb):
    return np.degrees(np.arccos(np.clip((np.einsum('...ij,ij->...', Ra, Rb) - 1) / 2, -1, 1)))


def smin(dq, mq, R, col=False, rel=False):
    """sigma_min of A = [-[v]x | R m_q]; col: columns normalised first; rel: sigma_min / sigma_max (inverse condition)."""
    v = np.einsum('nij,nlj->nli', R, dq); w = np.einsum('nij,nlj->nli', R, mq)
    A = np.concatenate([-_skew(v), w[..., None]], -1).reshape(len(R), 6, 4)
    if col: A = A / np.linalg.norm(A, axis=1, keepdims=True)
    sv = np.linalg.svd(A, compute_uv=False)
    return sv[:, -1] / sv[:, 0] if rel else sv[:, -1]


def hdist(d, f):   # common-perpendicular distance of lines 0 and 1 (d unit, f foot): |(f1 - f0) . n|, n = unit(d0 x d1)
    n = np.cross(d[:, 0], d[:, 1]); n /= np.linalg.norm(n, axis=-1, keepdims=True)
    return np.abs(((f[:, 1] - f[:, 0]) * n).sum(-1))


rng = np.random.default_rng(0)
files = sorted(glob.glob(f"{R0}/evaluation/pairs_gt/scannetpp_crease_q3200/*.npz"))
files = [files[i] for i in rng.choice(len(files), 80, replace=False)]
M = {k: [] for k in ("rot", "scale", "smin_raw", "smin_col", "smin_rel", "skew", "h_r", "h_q/ext", "smin_raw_shift", "smin_raw_x10",
                     "smin_col_shift", "smin_rel_shift", "smin_rel_x10", "smin_rel_x01")}
for f in files:
    g = np.load(f)
    if len(g["qi"]) < 5: continue
    Pq = segments_to_plucker(g["q1"].astype(float), g["q2"].astype(float)); Pr = segments_to_plucker(g["r1"].astype(float), g["r2"].astype(float))
    Rg, sg = np.asarray(g["R_gt"]), float(g["s_gt"])
    qpts = np.r_[g["q1"], g["q2"]].astype(float); ext = float(np.linalg.norm(qpts.max(0) - qpts.min(0)))
    T = rng.integers(0, len(g["qi"]), (400, 2)); T = T[T[:, 0] != T[:, 1]]
    dq_a, fq_a = _dir_foot(Pq[g["qi"]]); dr_a, fr_a = _dir_foot(Pr[g["ri"]])
    sk = lambda d: np.linalg.norm(np.cross(d[T[:, 0]], d[T[:, 1]]), axis=-1)
    T = T[(sk(dq_a) > 0.3) & (sk(dr_a) > 0.3)][:100]
    if not len(T): continue
    dq, fq, dr, fr = dq_a[T], fq_a[T], dr_a[T], fr_a[T]
    mq, mr = Pq[g["qi"], :3][T], Pr[g["ri"], :3][T]
    # correct sign family: align query line signs to the reference under the GT rotation, then Kabsch (+ twin), best of 2
    sgn = np.sign(np.einsum('ij,nlj,nli->nl', Rg, dq, dr)); dq, mq, fq = dq * sgn[..., None], mq * sgn[..., None], fq
    Rk = _procrustes(dq, dr)
    n = np.cross(dr[:, 0], dr[:, 1]); n /= np.linalg.norm(n, axis=-1, keepdims=True)
    Rt = (2 * n[:, :, None] * n[:, None, :] - np.eye(3)) @ Rk
    Rb = np.where((rot_err(Rk, Rg) <= rot_err(Rt, Rg))[:, None, None], Rk, Rt)
    t, s = _solve_ts(dq, mq, dr, mr, Rb)
    M["rot"].append(rot_err(Rb, Rg)); M["scale"].append(np.abs(s / sg - 1) * 100)
    M["smin_raw"].append(smin(dq, mq, Rb)); M["smin_col"].append(smin(dq, mq, Rb, True)); M["smin_rel"].append(smin(dq, mq, Rb, rel=True))
    M["skew"].append(np.minimum(np.linalg.norm(np.cross(dq[:, 0], dq[:, 1]), axis=-1), np.linalg.norm(np.cross(dr[:, 0], dr[:, 1]), axis=-1)))
    M["h_r"].append(hdist(dr, fr)); M["h_q/ext"].append(hdist(dq, fq) / ext)
    c = rng.normal(size=3); c *= ext / np.linalg.norm(c)            # shift the query origin by one extent: m -> m + c x d
    mq_s = mq + np.cross(c, dq)
    M["smin_raw_shift"].append(smin(dq, mq_s, Rb)); M["smin_col_shift"].append(smin(dq, mq_s, Rb, True))
    M["smin_raw_x10"].append(smin(dq, mq * 10, Rb))
    M["smin_rel_shift"].append(smin(dq, mq_s, Rb, rel=True)); M["smin_rel_x10"].append(smin(dq, mq * 10, Rb, rel=True))
    M["smin_rel_x01"].append(smin(dq, mq * 0.1, Rb, rel=True))
M = {k: np.concatenate(v) for k, v in M.items()}
print(f"{len(M['rot'])} GT samples; scale err % median {np.median(M['scale']):.2f}, p90 {np.percentile(M['scale'], 90):.1f}; "
      f"share > 10%: {np.mean(M['scale'] > 10):.3f}; rot err median {np.median(M['rot']):.2f}")
for k in ("smin_raw", "smin_col", "smin_rel", "skew", "h_r", "h_q/ext"):
    rho = spearmanr(M[k], M["scale"]).statistic; rr = spearmanr(M[k], M["rot"]).statistic
    q = M[k] <= np.percentile(M[k], 10)
    print(f"  {k:9s} rho(scale err) {rho:+.3f}  rho(rot err) {rr:+.3f}  | lowest 10% by it: scale>10% {np.mean(M['scale'][q] > 10):.3f} "
          f"(rest {np.mean(M['scale'][~q] > 10):.3f})")
for a, b in (("smin_raw", "smin_raw_shift"), ("smin_raw", "smin_raw_x10"), ("smin_col", "smin_col_shift"),
             ("smin_rel", "smin_rel_shift"), ("smin_rel", "smin_rel_x10"), ("smin_rel", "smin_rel_x01")):
    r = M[b] / M[a]
    print(f"  frame dependence {b}: rank corr with {a} {spearmanr(M[a], M[b]).statistic:.3f}, ratio median {np.median(r):.3f} "
          f"p10 {np.percentile(r, 10):.3f} p90 {np.percentile(r, 90):.3f}")
