#!/usr/bin/env python3
"""
export_da3_depth.py
===================
Run DA3 on a TUM-format sequence and export per-frame metric depth as 16-bit PNG.
Output directory layout matches what third_party/Structure-PLP-SLAM's tum_rgbd_sequence expects:

  <seq_dir>/
    rgb/          (already present)
    rgb.txt       (already present)
    depth/        ← created here: {timestamp:.6f}.png (uint16, depth_m * 1000)
    depth.txt     ← created here: TUM timestamp list

Usage:
  python export_da3_depth.py --seq test_data/seq01
  python export_da3_depth.py --seq test_data/seq02

The depth scale is 1000 (millimetres), matching:
  depthmap_factor: 1000.0  in Replica_rgbd.yaml
"""

import os, sys, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np
import torch
from pathlib import Path
from PIL import Image as PILImage

from depth_anything_3.api import DepthAnything3

# ── Config ────────────────────────────────────────────────────────────────────
DA3_MODEL    = "depth-anything/DA3NESTED-GIANT-LARGE"
DEVICE       = "cuda" if torch.cuda.is_available() else "cpu"
DEPTH_FACTOR = 1000      # uint16 stores depth_m * DEPTH_FACTOR  (millimetres)
BATCH_SIZE   = 30        # frames per DA3 batch (lower = less VRAM)

# Camera intrinsics per dataset
INTRINSICS = {
    "replica":  np.array([[600.0,   0.0, 599.5],
                          [  0.0, 600.0, 339.5],
                          [  0.0,   0.0,   1.0]], dtype=np.float32),
    "7scenes":  np.array([[525.0,   0.0, 319.5],
                          [  0.0, 525.0, 239.5],
                          [  0.0,   0.0,   1.0]], dtype=np.float32),
    # KITTI odometry cam2, sequences 04-12 (rectified, P2 intrinsic block)
    "kitti":    np.array([[707.0912, 0.0, 601.8873],
                          [  0.0, 707.0912, 183.1104],
                          [  0.0,   0.0,   1.0]], dtype=np.float32),
}


def patch_finetune_checkpoint(model: DepthAnything3, ckpt_path: str) -> None:
    """Replace da3_metric DPT head weights with fine-tuned checkpoint."""
    ckpt = torch.load(ckpt_path, map_location="cpu")
    head_sd = ckpt["head_state_dict"]
    missing, unexpected = model.model.da3_metric.head.load_state_dict(head_sd, strict=True)
    epoch = ckpt.get("epoch", "?")
    val_abs_rel = ckpt.get("val_abs_rel", float("nan"))
    print(f"  Patched fine-tuned head (epoch={epoch}, val_abs_rel={val_abs_rel:.4f})")


def load_rgb_list(seq_dir: Path):
    """Return [(timestamp_str, image_path), ...] in order from rgb.txt."""
    entries = []
    with open(seq_dir / "rgb.txt") as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            parts = line.split()
            ts, fname = parts[0], parts[1]
            entries.append((ts, str(seq_dir / fname)))
    return entries


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True, help="path to TUM-format sequence dir")
    ap.add_argument("--dataset", default="replica", choices=list(INTRINSICS.keys()),
                    help="camera intrinsics preset (replica or 7scenes)")
    ap.add_argument("--force", action="store_true", help="recompute even if output dir exists")
    ap.add_argument("--out_subdir", default="depth",
                    help="output subdirectory name (default: depth, e.g. pred_depth)")
    ap.add_argument("--finetune_checkpoint", default=None,
                    help="path to fine-tuned DA3 DPT head checkpoint (.pth)")
    args = ap.parse_args()
    K = INTRINSICS[args.dataset]
    print(f"[init] Dataset: {args.dataset}  K = fx={K[0,0]}, fy={K[1,1]}, cx={K[0,2]}, cy={K[1,2]}")

    seq_dir   = Path(args.seq)
    depth_dir = seq_dir / args.out_subdir
    depth_txt = seq_dir / (args.out_subdir.replace("pred_depth", "pred_depth") + ".txt"
                           if args.out_subdir != "depth" else "depth.txt")

    if depth_dir.exists() and not args.force:
        existing = list(depth_dir.glob("*.png"))
        if existing:
            print(f"[skip] {depth_dir} already has {len(existing)} depth PNGs. "
                  f"Use --force to recompute.")
            return

    depth_dir.mkdir(exist_ok=True)

    entries = load_rgb_list(seq_dir)
    print(f"[init] {len(entries)} frames in {seq_dir}")

    print(f"[init] Loading DA3 model {DA3_MODEL} on {DEVICE} …")
    model = DepthAnything3.from_pretrained(DA3_MODEL).to(DEVICE).eval()
    if args.finetune_checkpoint:
        patch_finetune_checkpoint(model, args.finetune_checkpoint)
    print("  done")

    orig_H, orig_W = None, None

    # ── Process in batches ────────────────────────────────────────────────────
    batches = [entries[i:i + BATCH_SIZE] for i in range(0, len(entries), BATCH_SIZE)]
    saved_entries = []

    for b_idx, batch in enumerate(batches):
        img_paths = [p for _, p in batch]
        timestamps = [ts for ts, _ in batch]
        N = len(batch)

        # Detect original image size from first batch
        if orig_H is None:
            bgr = cv2.imread(img_paths[0])
            orig_H, orig_W = bgr.shape[:2]
            print(f"  image size: {orig_W}×{orig_H}")

        print(f"[batch {b_idx:3d}/{len(batches)-1}] frames {b_idx*BATCH_SIZE}–"
              f"{b_idx*BATCH_SIZE+N-1} …", end="", flush=True)

        K_batch = np.tile(K[None], (N, 1, 1))
        pred = model.inference(image=img_paths, use_ray_pose=True, intrinsics=K_batch)
        depths_raw = np.array(pred.depth)   # (N, H_da3, W_da3) float32 metres
        torch.cuda.empty_cache()

        _, H_da3, W_da3 = depths_raw.shape

        for i, (ts, img_path) in enumerate(batch):
            d = depths_raw[i]   # (H_da3, W_da3) float32

            # Resize to original RGB resolution if needed
            if H_da3 != orig_H or W_da3 != orig_W:
                d = cv2.resize(d, (orig_W, orig_H), interpolation=cv2.INTER_LINEAR)

            # Convert to uint16 millimetres, clip to [0, 65535]
            d_mm = np.clip(d * DEPTH_FACTOR, 0, 65535).astype(np.uint16)

            out_name = f"{ts}.png"
            out_path = depth_dir / out_name
            PILImage.fromarray(d_mm).save(str(out_path))
            saved_entries.append((ts, f"{args.out_subdir}/{out_name}"))

        print(f"  depth range [{depths_raw.min():.2f}, {depths_raw.max():.2f}] m")

    # ── Write depth.txt ───────────────────────────────────────────────────────
    with open(depth_txt, "w") as f:
        f.write("# depth images\n# timestamp filename\n#\n")
        for ts, fname in saved_entries:
            f.write(f"{ts} {fname}\n")

    print(f"\n[done] {len(saved_entries)} depth PNGs → {depth_dir}")
    print(f"       depth.txt → {depth_txt}")


if __name__ == "__main__":
    main()
