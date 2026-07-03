#!/usr/bin/env python3
"""Render a mesh.db line cloud to PNG images (top-down XZ and side XY views).

Usage:
  python render_line_cloud.py test_data/kitti/mesh/00_mesh.db
  python render_line_cloud.py test_data/kitti/mesh/00_mesh.db --out /tmp/kitti_lines.png
"""
import argparse
import msgpack
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path


def load_segments(path):
    with open(path, "rb") as f:
        data = msgpack.unpackb(f.read(), raw=False)
    segs = []
    lm = data.get("landmarks_line", {})
    for v in lm.values():
        pw = v["pos_w"]
        p0 = np.array(pw[:3], dtype=float)
        p1 = np.array(pw[3:], dtype=float)
        segs.append((p0, p1))
    return segs


def length(p0, p1):
    return np.linalg.norm(p1 - p0)


def render(segs, out_path):
    # Separate short/long lines for coloring
    lengths = np.array([length(p0, p1) for p0, p1 in segs])
    p50 = np.percentile(lengths, 50)

    fig, axes = plt.subplots(1, 2, figsize=(20, 9))
    titles = ["Top-down (X–Z)", "Side (X–Y)"]
    idx_pairs = [(0, 2), (0, 1)]   # KITTI: X=right, Y=down, Z=forward

    for ax, (xi, yi), title in zip(axes, idx_pairs, titles):
        ax.set_aspect("equal")
        ax.set_facecolor("#111")
        ax.set_title(title, color="white", fontsize=13)
        ax.tick_params(colors="grey")
        for spine in ax.spines.values():
            spine.set_edgecolor("#444")

        # subsample if huge
        idx = np.arange(len(segs))
        if len(idx) > 80000:
            idx = np.random.choice(idx, 80000, replace=False)

        for i in idx:
            p0, p1 = segs[i]
            c = "#44aaff" if lengths[i] >= p50 else "#ff8844"
            ax.plot([p0[xi], p1[xi]], [p0[yi], p1[yi]],
                    color=c, lw=0.4, alpha=0.6)

    fig.patch.set_facecolor("#1a1a1a")
    for ax in axes:
        ax.set_xlabel(["X", "X"][0], color="grey")

    plt.suptitle(f"{Path(out_path).stem}  —  {len(segs):,} lines  "
                 f"(blue=long ≥{p50:.2f}m, orange=short)",
                 color="white", fontsize=14, y=1.01)
    plt.tight_layout()
    plt.savefig(out_path, dpi=130, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    print(f"Saved → {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("db")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    db = Path(args.db)
    out = Path(args.out) if args.out else db.with_suffix(".png")

    print(f"Loading {db} …")
    segs = load_segments(db)
    print(f"  {len(segs):,} segments")
    render(segs, str(out))


if __name__ == "__main__":
    main()
