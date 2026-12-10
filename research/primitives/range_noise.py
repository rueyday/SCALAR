"""Ranges and noise of every real cell, in DIMENSIONLESS form (for a scale-free generator).

    python research/primitives/range_noise.py      # reads evaluation/primitive_stats/cells.pkl

Per pair, then p10 / p50 / p90 per cell group (indoor = scannetpp, outdoor = spires_*,
space = space_*):
  sizes      n_q, n_r, ratio n_r / n_q  (after the benchmark's 1500 cap)
  extent     E = p90 radius of the reference about its median foot point (metres; only
             to make the rest dimensionless)
  length     median line length / E, query and reference
  spacing    reference nearest-neighbour spacing (median foot-to-line distance between a
             line and its closest PARALLEL neighbour, < 10 deg) / E
  overlap    f_q = matched query fraction, f_r = matched reference fraction (benchmark gate)
  locality   radius of the MATCHED reference lines / radius of ALL reference lines
             (1 = scattered over the map, << 1 = a submap window)
  noise      on partners under a LOOSE gate (20 deg, 3 x perp) so the tails are not cut by
             the benchmark gate: direction error (deg), perpendicular offset / ref spacing,
             length ratio |q| / |r|, fragments = query lines per matched reference line
Writes evaluation/primitive_stats/range_noise.json.
"""
import json
import os
import pickle
import sys

import numpy as np

R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), d) for d in ('data_prep/common',)]   # repo layout 2026-11-06
from space_common import gt_corr  # noqa: E402

GROUP = lambda c: "indoor" if c == "scannetpp" else ("outdoor" if c.startswith("spires") else "space")


def unit(L):
    d = L[:, 3:6] - L[:, :3]
    return d / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-12)


def foot(L):
    u = unit(L)
    return L[:, :3] - np.einsum("ij,ij->i", L[:, :3], u)[:, None] * u   # closest point to origin


def perp_to(P, L):
    """distance of points P (n,3) to the infinite lines L (n,6), rowwise."""
    u = unit(L)
    return np.linalg.norm(np.cross(P - L[:, :3], u), axis=1)


def spacing(L, rng):
    """median distance from a line's midpoint to its nearest parallel (<10 deg) neighbour's line."""
    idx = rng.choice(len(L), min(len(L), 400), replace=False)
    u = unit(L)
    mid = (L[:, :3] + L[:, 3:6]) / 2
    out = []
    for i in idx:
        par = np.abs(u @ u[i]) > np.cos(np.deg2rad(10))
        par[i] = False
        if not par.any():
            continue
        d = np.linalg.norm(np.cross(mid[i] - L[par, :3], u[par]), axis=1)
        out.append(d.min())
    return float(np.median(out)) if out else np.nan


def pair_stats(p, rng):
    Q, L, qi, ri = p["Q"], p["L"], p["qi"], p["ri"]
    c = np.median(foot(L), 0)
    rad = np.linalg.norm((L[:, :3] + L[:, 3:6]) / 2 - c, axis=1)
    E = float(np.percentile(rad, 90))
    lq = np.linalg.norm(Q[:, 3:] - Q[:, :3], axis=1)
    lr = np.linalg.norm(L[:, 3:] - L[:, :3], axis=1)
    sp = spacing(L, rng)
    mr = (L[ri, :3] + L[ri, 3:6]) / 2
    loc = float(np.percentile(np.linalg.norm(mr - mr.mean(0), axis=1), 90) /
                max(np.percentile(np.linalg.norm((L[:, :3] + L[:, 3:6]) / 2 - c, axis=1), 90), 1e-9))
    # loose partners for noise
    lqi, lri = gt_corr(Q, L, ang=20.0, perp=3 * p["perp"], ov=0.3)
    ang = np.degrees(np.arccos(np.clip(np.abs(np.einsum("ij,ij->i", unit(Q[lqi]), unit(L[lri]))), 0, 1)))
    off = np.maximum(perp_to(Q[lqi, :3], L[lri]), perp_to(Q[lqi, 3:6], L[lri]))
    frag = np.bincount(np.bincount(ri)[np.unique(ri)]) if len(ri) else np.array([0])
    return dict(n_q=len(Q), n_r=len(L), ratio=len(L) / len(Q), E=E,
                len_q=float(np.median(lq) / E), len_r=float(np.median(lr) / E), spacing=sp / E,
                f_q=len(np.unique(qi)) / len(Q), f_r=len(np.unique(ri)) / len(L), locality=loc,
                n_corr=int(len(qi)),
                dir_err=ang.tolist(), off_rel=(off / sp).tolist() if sp > 0 else [],
                len_ratio=(lq[lqi] / lr[lri]).tolist(),
                frags=float(len(ri) / max(len(np.unique(ri)), 1)))


def pct(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return [round(float(x), 4) for x in np.percentile(v, [10, 50, 90])] if len(v) else None


def main():
    cells = pickle.load(open(f"{R}/evaluation/primitive_stats/cells.pkl", "rb"))
    rng = np.random.default_rng(0)
    per = {}
    for p in cells:
        per.setdefault(GROUP(p["cell"]), []).append(pair_stats(p, rng))
    out = {}
    keys = ["n_q", "n_r", "ratio", "E", "len_q", "len_r", "spacing", "f_q", "f_r", "locality", "n_corr", "frags"]
    for g, rows in per.items():
        out[g] = dict(n_pairs=len(rows), **{k: pct([r[k] for r in rows]) for k in keys})
        for k in ("dir_err", "off_rel", "len_ratio"):
            out[g][k] = pct(np.concatenate([r[k] for r in rows if r[k]]))
    json.dump(out, open(f"{R}/evaluation/primitive_stats/range_noise.json", "w"), indent=1)
    names = keys + ["dir_err", "off_rel", "len_ratio"]
    print(f"{'p10/p50/p90':12s} " + " | ".join(f"{g:^26s}" for g in out))
    for k in names:
        print(f"{k:12s} " + " | ".join(f"{str(out[g][k]):^26s}" for g in out))
    print("pairs", {g: out[g]["n_pairs"] for g in out})


if __name__ == "__main__":
    main()
