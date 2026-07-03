#!/usr/bin/env python3
"""
Visualize raw ScalePluckerNet correspondences between
Chess seq01 (RGBD metric) and seq02 (mono) — no RANSAC.

Lines are colored by match probability (bright = high confidence).
"""
import argparse, os, sys
import numpy as np
import msgpack
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

ROOT = os.path.dirname(os.path.abspath(__file__))
SPN  = os.path.join(ROOT, "ScalePluckerNet")
sys.path.insert(0, SPN)

from lib.utils import load_model
from easydict import EasyDict as edict

DEFAULT_CKPT = os.path.join(SPN, "output", "joint", "synthetic-v5",
                            "best_val_checkpoint.pth")
SEQ01 = os.path.join(ROOT, "test_data", "7scenes", "chess", "seq01_rgbd.db")
SEQ02 = os.path.join(ROOT, "test_data", "7scenes", "chess", "seq02_mono.db")


def load_plucker(db_path, len_percentile=40, min_nfnd=3):
    with open(db_path, "rb") as f:
        data = msgpack.unpack(f, raw=False)
    raw = []
    for lm in data.get("landmarks_line", {}).values():
        if lm.get("n_fnd", 0) < min_nfnd:
            continue
        pw = lm.get("pos_w") or lm.get("pos")
        if pw is None or len(pw) < 6:
            continue
        p1, p2 = np.array(pw[:3], np.float32), np.array(pw[3:6], np.float32)
        ln = float(np.linalg.norm(p2 - p1))
        if ln < 0.01:
            continue
        raw.append((ln, p1, p2))
    if not raw:
        return np.zeros((0, 6), np.float32), np.zeros((0, 6), np.float32)
    lengths = np.array([r[0] for r in raw])
    thresh  = float(np.percentile(lengths, len_percentile))
    pool, pts = [], []
    for ln, p1, p2 in raw:
        if ln < thresh:
            continue
        d = (p2 - p1) / ln
        m = np.cross((p1 + p2) * 0.5, d)
        pool.append(np.concatenate([m, d]))
        pts.append(np.concatenate([p1, p2]))
    return np.array(pool, np.float32), np.array(pts, np.float32)


def norm_plucker(p):
    s = np.linalg.norm(p[:, :3], axis=1).mean() + 1e-6
    n = p.copy(); n[:, :3] /= s
    return n


def midpoint(pts):
    return (pts[:, :3] + pts[:, 3:]) * 0.5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=DEFAULT_CKPT)
    ap.add_argument("--topk", type=int, default=200,
                    help="Top-K correspondences to draw")
    ap.add_argument("--out", default="chess_seq01_seq02_raw_matches.png")
    args = ap.parse_args()

    device = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")

    # ── Load model ────────────────────────────────────────────────────────────
    print(f"Loading: {args.checkpoint}")
    state = torch.load(args.checkpoint, weights_only=False, map_location=device)
    print(f"  epoch={state.get('epoch','?')}  "
          f"best_val={state.get('best_val', float('nan')):.2f}%")

    cfg = edict(dict(
        model='KNNContextNormNet', net_depth=12, net_nchannel=128,
        GNN_layers=['self', 'cross'] * 6, net_gcnorm=True, net_batchnorm=True,
        net_topK=2000, net_lambda=0.1, net_maxiter=30, net_knn=10,
        in_channel=6, normalize_n_lines=200, normalize_n_inliers=60,
        gpu_inds=0, use_gpu=torch.cuda.is_available(),
    ))
    model = load_model('PluckerNetKnn')(cfg).to(device)
    model.load_state_dict(state.get("state_dict", state), strict=False)
    model.eval()

    # ── Load maps ─────────────────────────────────────────────────────────────
    p_metric, pts_metric = load_plucker(SEQ01)
    p_mono,   pts_mono   = load_plucker(SEQ02)
    print(f"\nseq01 (metric RGBD): {len(p_metric)} lines")
    print(f"seq02 (mono):         {len(p_mono)} lines")

    # ── Forward pass ──────────────────────────────────────────────────────────
    t1 = torch.from_numpy(norm_plucker(p_mono)[None]).to(device)
    t2 = torch.from_numpy(norm_plucker(p_metric)[None]).to(device)
    with torch.no_grad():
        prob, _, _ = model(t1, t2)   # (1, N_mono, N_metric)

    # Top-K matches and their probabilities
    k = min(args.topk, p_mono.shape[0] * p_metric.shape[0])
    prob_flat = prob.flatten(start_dim=-2)
    topk_probs, topk_flat = torch.topk(prob_flat, k=k, dim=-1)
    idx_mono   = (topk_flat // prob.size(-1))[0].cpu().numpy()
    idx_metric = (topk_flat  %  prob.size(-1))[0].cpu().numpy()
    match_probs = topk_probs[0].cpu().numpy()          # (k,)
    match_probs = (match_probs - match_probs.min()) / (match_probs.max() - match_probs.min() + 1e-9)

    mid_mono   = midpoint(pts_mono[idx_mono])
    mid_metric = midpoint(pts_metric[idx_metric])
    all_mono   = midpoint(pts_mono)
    all_metric = midpoint(pts_metric)

    print(f"Top-{k} correspondences  "
          f"prob range [{topk_probs[0,-1].item():.3f}, {topk_probs[0,0].item():.3f}]")

    # ── Figure: 3 projection views ────────────────────────────────────────────
    AXES = [("Top-down  X–Z", 0, 2),
            ("Front     X–Y", 0, 1),
            ("Side      Z–Y", 2, 1)]
    AXIS_LABELS = ["X (m)", "Y (m)", "Z (m)"]

    fig, axes = plt.subplots(1, 3, figsize=(21, 7), facecolor="#111122")
    fig.suptitle(
        f"Chess  seq01 RGBD (blue) ↔ seq02 mono (orange)   "
        f"Top-{k} raw network matches — brighter = higher confidence\n"
        f"Model: synthetic-v5   {len(p_metric)} metric lines   {len(p_mono)} mono lines",
        color="white", fontsize=12, y=1.01,
    )

    cmap = plt.get_cmap("plasma")

    for ax, (title, xi, yi) in zip(axes, AXES):
        ax.set_facecolor("#0a0a18")
        ax.set_title(title, color="#aaaacc", fontsize=10, pad=6)
        ax.tick_params(colors="#555577", labelsize=7)
        for sp in ax.spines.values():
            sp.set_edgecolor("#222244")

        # Background point clouds
        ax.scatter(all_metric[:, xi], all_metric[:, yi],
                   s=3, c="#3366cc", alpha=0.5, linewidths=0, zorder=1,
                   label="seq01 metric")
        ax.scatter(all_mono[:, xi], all_mono[:, yi],
                   s=3, c="#cc7722", alpha=0.5, linewidths=0, zorder=1,
                   label="seq02 mono")

        # Correspondence lines, sorted by probability so bright ones are on top
        order = np.argsort(match_probs)  # dim → bright
        segs   = [[[mid_metric[i, xi], mid_metric[i, yi]],
                   [mid_mono[i, xi],   mid_mono[i, yi]]]
                  for i in order]
        colors = [cmap(match_probs[i]) for i in order]
        alphas = [0.15 + 0.75 * match_probs[i] for i in order]

        for seg, c, a in zip(segs, colors, alphas):
            ax.plot([seg[0][0], seg[1][0]], [seg[0][1], seg[1][1]],
                    color=c, alpha=a, linewidth=0.6, zorder=2)

        # Highlight top-20 match endpoints
        top20 = np.argsort(match_probs)[-20:]
        ax.scatter(mid_metric[top20, xi], mid_metric[top20, yi],
                   s=20, c="#ffffff", alpha=0.9, zorder=3, linewidths=0)
        ax.scatter(mid_mono[top20, xi], mid_mono[top20, yi],
                   s=20, c="#ffee55", alpha=0.9, zorder=3, linewidths=0)

        ax.set_xlabel(AXIS_LABELS[xi], color="#555577", fontsize=8)
        ax.set_ylabel(AXIS_LABELS[yi], color="#555577", fontsize=8)
        ax.set_aspect("equal")

    axes[0].legend(loc="upper right", fontsize=7, facecolor="#1a1a33",
                   labelcolor="white", markerscale=3, framealpha=0.7)

    # Colorbar
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1))
    cbar = fig.colorbar(sm, ax=axes, fraction=0.012, pad=0.02, shrink=0.6)
    cbar.set_label("Match confidence (normalised)", color="white", fontsize=9)
    cbar.ax.yaxis.set_tick_params(color="white", labelcolor="white")

    plt.tight_layout()
    out = os.path.join(ROOT, args.out)
    plt.savefig(out, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    print(f"\nSaved → {out}")


if __name__ == "__main__":
    main()
