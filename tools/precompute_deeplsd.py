#!/usr/bin/env python3
"""
precompute_deeplsd.py
=====================
Run DeepLSD on every frame of a TUM-format sequence and save the detected
line segments to  <seq_dir>/deeplsd_lines/<NNNNNN>.txt  (one per frame,
matching the order in rgb.txt).  The C++ SLAM binary reads these files
instead of running LSD when DEEPLSD_DIR is set.

File format (one segment per line):
    x1 y1 x2 y2

Usage:
    python precompute_deeplsd.py <seq_dir> [<seq_dir2> ...]

    # all 6 stairs sequences at once:
    python precompute_deeplsd.py test_data/7scenes/stairs/seq0{1,2,3,4,5,6}
"""

import sys, os, time
import argparse
from pathlib import Path
import numpy as np
import cv2
import torch

CKPT = Path(__file__).resolve().parent.parent / "weights" / "deeplsd_md.tar"
CONF = {
    "detect_lines": True,
    "line_detection_params": {
        "merge": True,       # merge collinear fragments → longer lines
        "filtering": True,
        "grad_nfa": True,
    },
}


def load_model(ckpt_path: Path, device: torch.device):
    from deeplsd.models.deeplsd_inference import DeepLSD
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    net = DeepLSD(CONF)
    net.load_state_dict(ckpt["model"], strict=False)
    return net.eval().to(device)


def read_rgb_list(seq_dir: Path):
    txt = seq_dir / "rgb.txt"
    frames = []
    with open(txt) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            frames.append(seq_dir / parts[1])
    return frames


def process_sequence(seq_dir: Path, net, device: torch.device):
    out_dir = seq_dir / "deeplsd_lines"
    out_dir.mkdir(exist_ok=True)

    frames = read_rgb_list(seq_dir)
    print(f"\n{seq_dir.name}: {len(frames)} frames → {out_dir}")

    t_total = 0.0
    for idx, img_path in enumerate(frames):
        out_file = out_dir / f"{idx:06d}.txt"
        if out_file.exists():
            continue

        img = cv2.imread(str(img_path))
        if img is None:
            out_file.write_text("")
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        inp = {"image": torch.from_numpy(gray)[None, None].to(device)}

        t0 = time.perf_counter()
        with torch.no_grad():
            out = net(inp)
        t_total += time.perf_counter() - t0

        lines = out["lines"]   # (N, 2, 2): [[x1,y1],[x2,y2]]
        if isinstance(lines, torch.Tensor):
            lines = lines.cpu().numpy()
        elif isinstance(lines, list):
            lines = np.array(lines[0]) if lines else np.zeros((0, 2, 2))

        with open(out_file, "w") as f:
            for seg in lines:
                x1, y1 = float(seg[0][0]), float(seg[0][1])
                x2, y2 = float(seg[1][0]), float(seg[1][1])
                f.write(f"{x1:.3f} {y1:.3f} {x2:.3f} {y2:.3f}\n")

        if (idx + 1) % 50 == 0 or idx == len(frames) - 1:
            avg_ms = t_total / (idx + 1) * 1000
            print(f"  [{idx+1}/{len(frames)}]  avg {avg_ms:.1f} ms/frame")

    print(f"  Done — {t_total*1000/len(frames):.1f} ms/frame avg")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("seq_dirs", nargs="+")
    ap.add_argument("--ckpt", default=str(CKPT))
    args = ap.parse_args()

    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    print(f"Using device: {device}")
    print(f"Loading DeepLSD from {args.ckpt}")
    net = load_model(Path(args.ckpt), device)

    for seq in args.seq_dirs:
        process_sequence(Path(seq), net, device)


if __name__ == "__main__":
    main()
