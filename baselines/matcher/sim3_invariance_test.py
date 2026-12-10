#!/usr/bin/env python3
"""Sim(3) invariance test on Semantic3D: does a matcher's correspondence quality survive a similarity transform?

Each of PlueckerNet's Semantic3D test pairs (their valid split = their test set, 288 pairs under their 3000-line
skip, stored signs) is matched once per transform of cloud 2, swept one axis at a time with the other two at
identity:
    scale        cloud 2 scaled about the origin by s = 10^L                       (L = --scales)
    rotation     cloud 2 rotated by theta about a random axis (fixed per pair)     (theta = --rots, degrees)
    translation  cloud 2 shifted by tau x its radius in a random direction        (tau = --trans)
Lines are [m; d]: d' = R d, m' = s R m + t x d'.  The GT matches do not change under the transform, so the metric is
their top-200 precision (inlier ratio, main_test.py: k = min(200, n1 n2)) against the stored GT matches.  An
invariant matcher gives a flat line in all three panels.

    python baselines/matcher/sim3_invariance_test.py                         # case 2 + original PlueckerNet
    python baselines/matcher/sim3_invariance_test.py --ckpt v108=spn:<ckpt>  # add models (tag=<pluckernet_sem3d spec>)
    python baselines/matcher/sim3_invariance_test.py --plot_only             # re-plot from the saved JSON
Results are cached in <out>.json (default evaluation/invariance/sim3_invariance.json) per model and sweep value:
only values not already there are computed (--force recomputes all), so extending a sweep or adding a --ckpt only
runs the new points.

Models and inference: pluckernet_sem3d.py (next to this file).  "original" = PlueckerNet's pretrained weights, lines
as-is (their protocol; the transforms keep their signs consistent); "case2" = PlueckerNet retrained with Sim(3)
augmentation, lines through the hemisphere sign canon as it was trained; "spn:<ckpt>" = ScalePluckerNet.  Output: <out>.json (per-pair precisions) and <out>.png.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[2]                           # repo root
sys.path.insert(0, str(Path(__file__).resolve().parent))
from pluckernet_sem3d import load_split, matcher, prec200  # noqa: E402
sys.path.insert(0, str(R))                                           # baselines.matcher.graffmatch_sim3
MODELS = ["case2=case2", "original=original",                       # tag=spec, run by default
          "ours=spn:third_party/ScalePluckerNet/output/semantic3D/spn_sem3d_pnsched_mw0/best_val_checkpoint.pth"]
# GraffMatch is opt-in (--ckpt graffmatch=graffmatch): the 2026-10-30 run was stopped -- ~2.4 days at a 50-line cap
LABELS = {"case2": "Sim(3) PlueckerNet", "original": "PlueckerNet", "ours": "ScalePluckerNet - Semantic3D",
          "ours_v116": "ScalePluckerNet (ours)", "graffmatch": "GraffMatch-Sim(3)"}
# "ours" = ScalePluckerNet trained on Semantic3D; "ours_v116" = the current synthetic-trained model (v116, fsp10
# fine-tune; run with --ckpt ours_v116=spn:<ckpt>, Ruey 2026-11-06)
# GraffMatch finds correspondences from scratch: ALL-TO-ALL associations -> CLIPPER (no descriptors, no prior).  Its
# cost is quadratic in n1*n2 associations (~2 TB at Semantic3D's p90 pair), so for GraffMatch ONLY each cloud is
# uniformly capped at GRAFF_CAP lines (seeded per pair, independent of the transform); associations are ranked by
# CLIPPER's membership u of the winning scale hypothesis and the top 200 are scored against the FULL GT, so GT
# matches lost to the cap count against it.  Measured 5.5 s per call at 30 lines, 87 s at 50 (one CPU thread).
GRAFF_CAP = 50
TRAINED = {"case2": dict(scale=(0.0, 1.0), rotation=(0.0, 90.0))}   # case 2's training range (log10 s, degrees)

COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#e87ba4"]               # categorical slots 1-3 + 5 (slot 4 yellow would
                                                                     # read as the trained-range band), fixed order
AXES = [("scale", "log$_{10}$ scale of cloud 2"), ("rotation", "extra rotation of cloud 2 (deg)"),
        ("translation", "translation of cloud 2 (cloud radii)")]


def _unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def _rot(axis, deg):
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    th = np.radians(deg)
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def transform(p, s=1.0, Rm=np.eye(3), t=np.zeros(3)):
    """Similarity x -> s R x + t applied to [m; d] lines."""
    d = p[:, 3:] @ Rm.T
    return np.c_[s * p[:, :3] @ Rm.T + np.cross(t, d), d]


def radius(p):
    d = _unit(p[:, 3:])
    f = np.cross(d, p[:, :3])                                       # foot points
    return float(np.median(np.linalg.norm(f - np.median(f, 0), axis=1)))


def _cloud2(pr, ax, v, axis, tdir, rad):
    if ax == "scale":
        return transform(pr["p2"], s=10.0 ** v)
    if ax == "rotation":
        return transform(pr["p2"], Rm=_rot(axis, v))
    return transform(pr["p2"], t=v * rad * tdir)


def _setup(pr):
    rng = np.random.RandomState(7000 + pr["i"])                      # same axis / direction for every model and value
    return _unit(rng.randn(3)), _unit(rng.randn(3)), radius(pr["p2"])


def _graff_job(job):
    """GraffMatch top-200 inlier ratio for one pair at one (axis, value)."""
    from baselines.matcher.graffmatch_sim3 import graffmatch_sim3
    pr, ax, v = job
    rng = np.random.RandomState(9000 + pr["i"])
    i1 = np.sort(rng.choice(len(pr["p1"]), min(GRAFF_CAP, len(pr["p1"])), replace=False))
    i2 = np.sort(rng.choice(len(pr["p2"]), min(GRAFF_CAP, len(pr["p2"])), replace=False))
    r, q = (x.ravel() for x in np.meshgrid(np.arange(len(i1)), np.arange(len(i2)), indexing="ij"))
    axis, tdir, rad = _setup(pr)
    u = graffmatch_sim3(_cloud2(pr, ax, v, axis, tdir, rad)[i2], pr["p1"][i1], q, r, topk=len(q), return_scores=True)
    P = np.zeros((len(pr["p1"]), len(pr["p2"])))                    # unscored = 0, like a network's low scores
    P[i1[r], i2[q]] = u + 1e-12                                     # every capped association ranks above the rest
    return pr["i"], ax, v, prec200(P, pr["m"])


def _graff_points(pairs, todo, procs, partial):
    """{(axis, value): [per-pair precision]} for the todo points, resumable from the jsonl `partial`."""
    done = {}
    if partial.exists():
        for line in open(partial):
            j = json.loads(line)
            done[(j["i"], j["ax"], j["v"])] = j["p"]
    jobs = [(pr, ax, v) for ax, vs in todo.items() for v in vs for pr in pairs if (pr["i"], ax, v) not in done]
    print(f"graffmatch: {len(done)} cached, {len(jobs)} to run on {procs} processes", flush=True)
    if jobs:
        from multiprocessing import Pool
        with Pool(procs) as pool, open(partial, "a") as f:
            for k, (i, ax, v, p) in enumerate(pool.imap_unordered(_graff_job, jobs)):
                done[(i, ax, v)] = p
                f.write(json.dumps(dict(i=i, ax=ax, v=v, p=p)) + "\n")
                f.flush()
                if k % 200 == 0:
                    print(f"[{time.strftime('%T')}] graffmatch {k}/{len(jobs)}", flush=True)
    return {(ax, v): [done[(pr["i"], ax, v)] for pr in pairs] for ax, vs in todo.items() for v in vs}


def run(a):
    pairs = load_split()[: a.limit or None]
    sweeps = dict(scale=a.scales, rotation=a.rots, translation=a.trans)
    out = dict(when=time.strftime("%F %T"), n_pairs=len(pairs), sweeps=sweeps, models={})
    cache = Path(f"{a.out}.json")
    old = json.load(open(cache)) if cache.exists() and not a.force else None
    if old and old["n_pairs"] != len(pairs):
        old = None
    for spec in MODELS + a.ckpt:
        tag, path = spec.split("=", 1)
        # cached columns: (axis, value) -> per-pair precisions, reused whenever the value is still in the sweep
        have = {} if not old or tag not in old["models"] else {
            (ax, v): [row[j] for row in old["models"][tag][ax]]
            for ax in old["sweeps"] for j, v in enumerate(old["sweeps"][ax])}
        todo = {ax: [v for v in vals if (ax, v) not in have] for ax, vals in sweeps.items()}
        if any(todo.values()):
            t0 = time.time()
            new = {k: [] for k in ((ax, v) for ax, vs in todo.items() for v in vs)}
            if path == "graffmatch":                                 # CPU, one (pair, point) per job, resumable
                new = _graff_points(pairs, todo, a.procs, Path(f"{a.out}_graffmatch_partial.jsonl"))
            else:
                fw = matcher(path, "cpu" if a.cpu else "cuda")
                for pr in pairs:
                    axis, tdir, rad = _setup(pr)
                    for ax, v in new:
                        new[(ax, v)].append(prec200(fw(pr["p1"], _cloud2(pr, ax, v, axis, tdir, rad)), pr["m"]))
            have.update(new)
            print(f"[{time.strftime('%T')}] {tag}: {len(new)} new sweep points x {len(pairs)} pairs in "
                  f"{time.time() - t0:.0f} s", flush=True)
        else:
            print(f"{tag}: cached in {cache}", flush=True)
        res = {ax: [list(r) for r in zip(*(have[(ax, v)] for v in vals))] for ax, vals in sweeps.items()}
        out["models"][tag] = res
        print(f"  {tag} mean P@200 " + "  ".join(f"{ax} {np.mean(res[ax], 0).round(1).tolist()}" for ax in sweeps),
              flush=True)
    if old:                                                          # keep models not named in this call
        for tag, res in old["models"].items():
            if tag not in out["models"] and old["sweeps"] == sweeps:
                out["models"][tag] = res
    json.dump(out, open(cache, "w"))
    return out


def _add_partial(out, partial, tag="graffmatch"):
    """A still-running GraffMatch sweep: points that every pair has finished, the rest NaN (not drawn)."""
    if tag in out["models"] or not partial.exists():
        return
    done = {}
    for line in open(partial):
        j = json.loads(line)
        done[(j["i"], j["ax"], j["v"])] = j["p"]
    ids = sorted({i for i, _, _ in done})
    pairs = [p["i"] for p in load_split()]
    out["models"][tag] = {ax: [[done.get((i, ax, v), np.nan) for v in vals] for i in pairs]
                          for ax, vals in out["sweeps"].items()}
    out.setdefault("running", {})[tag] = len(ids) < len(pairs) or len(done) < len(pairs) * sum(map(len, out["sweeps"].values()))


def plot(out, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, muted, grid = "#2b2b2a", "#6f6e69", "#e6e5e0"
    fig, axs = plt.subplots(3, 1, figsize=(6.4, 8.6), constrained_layout=True)
    tags = list(out["models"])
    for ax, (key, xlabel) in zip(axs, AXES):
        for tag, c in zip(tags, COLORS):
            y = np.asarray(out["models"][tag][key], float)          # (pairs, values); NaN = not finished yet
            done = ~np.isnan(y).any(0)
            x, y = np.asarray(out["sweeps"][key], float)[done], y[:, done]
            if not len(x):
                continue
            lo, hi = np.percentile(y, [25, 75], axis=0)
            ax.fill_between(x, lo, hi, color=c, alpha=0.15, linewidth=0)
            ax.plot(x, y.mean(0), color=c, lw=2, marker="o", ms=4,
                    label=LABELS.get(tag, tag) + (" (running)" if out.get("running", {}).get(tag) else ""))
        rng_ = TRAINED.get(tags[0], {}).get(key)
        if rng_:
            ax.axvspan(*rng_, color="#f2b632", alpha=0.22, linewidth=0, zorder=0)
            for xe in rng_:
                ax.axvline(xe, color="#c98a00", lw=1.2, ls="--", zorder=3)
            ax.text(np.mean(rng_), 0.97, "Sim(3) PlueckerNet trained range",
                    transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=9, color="#8a5d00")
        if key == "translation":
            ax.set_xscale("symlog", linthresh=0.25)
            ax.set_xlim(-0.02, max(out["sweeps"][key]) * 1.25)
        elif key == "scale":
            ax.set_xlim(min(out["sweeps"][key]) - 0.25, max(out["sweeps"][key]) + 0.25)   # same range while a model runs
        elif key == "rotation":
            ax.set_xticks(np.arange(0, 181, 30))
            ax.set_xlim(-4, 184)
        ax.set_xlabel(xlabel, color=ink)
        ax.set_ylabel("top-200 inlier ratio (%)", color=ink)
        ax.set_ylim(bottom=0)
        ax.grid(True, color=grid, lw=0.8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(muted)
        ax.tick_params(colors=muted)
    if len(tags) > 1:
        for ax in axs:
            ax.set_ylim(0, 64)                                       # headroom for the legend
        axs[0].legend(loc="lower right", frameon=True, facecolor="#fcfcfb", edgecolor="#e6e5e0", framealpha=0.9,
                      fontsize=9)
    fig.suptitle(f"Sim(3) invariance on Semantic3D ({out['n_pairs']} pairs; mean, IQR band)"
                 + ("" if len(tags) > 1 else f" — {tags[0]}"), color=ink, fontsize=11)
    fig.savefig(path, dpi=150, facecolor="#fcfcfb")
    print(f"-> {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ckpt", action="append", default=[], help="extra model, tag=outdoor|<PN ckpt>|spn:<ckpt>")
    ap.add_argument("--scales", type=float, nargs="+", default=[-2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2, 2.5, 3])
    ap.add_argument("--rots", type=float, nargs="+", default=list(range(0, 181, 15)))
    ap.add_argument("--trans", type=float, nargs="+", default=[0, 0.25, 0.5, 1, 2, 4, 8, 16, 32, 64, 128])
    ap.add_argument("--limit", type=int, default=0, help="first N pairs only (0 = all)")
    ap.add_argument("--out", default=str(R / "evaluation/invariance/sim3_invariance"))
    ap.add_argument("--plot_only", action="store_true")
    ap.add_argument("--force", action="store_true", help="recompute models already in <out>.json")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--procs", type=int, default=14, help="CPU processes for GraffMatch")
    a = ap.parse_args()
    out = json.load(open(f"{a.out}.json")) if a.plot_only else run(a)
    if a.plot_only:
        _add_partial(out, Path(f"{a.out}_graffmatch_partial.jsonl"))
    plot(out, f"{a.out}.png")


if __name__ == "__main__":
    main()
