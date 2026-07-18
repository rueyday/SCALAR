#!/usr/bin/env python3
"""
DeepLSD ZMQ server for online line detection inside third_party/Structure-PLP-SLAM.

Protocol (REQ-REP):
  Request:  [4B height LE int32][4B width LE int32][H*W bytes uint8 grayscale]
  Reply:    "x1 y1 x2 y2\n" per line, empty string if no lines

Usage:
  python deeplsd_server.py [--port 5599] [--ckpt weights/deeplsd_md.tar]

Then run SLAM with:
  DEEPLSD_SERVER=tcp://localhost:5599 ./run_tum_rgbd_slam_with_line ...
"""

import argparse
import struct
import sys
from pathlib import Path

import numpy as np
import torch
import zmq

CKPT_DEFAULT = Path(__file__).resolve().parent.parent / "weights" / "deeplsd_md.tar"
PORT_DEFAULT = 5599

CONF = {
    "detect_lines": True,
    "line_detection_params": {
        "merge": True,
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=PORT_DEFAULT)
    ap.add_argument("--ckpt", default=str(CKPT_DEFAULT))
    args = ap.parse_args()

    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    print(f"[DeepLSD server] Loading model from {args.ckpt} on {device} ...", flush=True)
    net = load_model(Path(args.ckpt), device)
    print(f"[DeepLSD server] Model ready.", flush=True)

    ctx = zmq.Context()
    sock = ctx.socket(zmq.REP)
    sock.bind(f"tcp://*:{args.port}")
    print(f"[DeepLSD server] Listening on port {args.port}", flush=True)
    sys.stdout.flush()

    while True:
        msg = sock.recv()
        h, w = struct.unpack_from("<ii", msg, 0)
        gray_bytes = msg[8:]
        gray = np.frombuffer(gray_bytes, dtype=np.uint8).reshape(h, w).astype(np.float32) / 255.0
        inp = {"image": torch.from_numpy(gray)[None, None].to(device)}

        with torch.no_grad():
            out = net(inp)

        lines = out["lines"]
        if isinstance(lines, torch.Tensor):
            lines = lines.cpu().numpy()
        elif isinstance(lines, list):
            lines = np.array(lines[0]) if lines else np.zeros((0, 2, 2))

        result = ""
        for seg in lines:
            result += f"{float(seg[0][0]):.3f} {float(seg[0][1]):.3f} {float(seg[1][0]):.3f} {float(seg[1][1]):.3f}\n"

        sock.send(result.encode())


if __name__ == "__main__":
    main()
