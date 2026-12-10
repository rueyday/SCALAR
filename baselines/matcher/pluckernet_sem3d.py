#!/usr/bin/env python3
"""PlueckerNet / ScalePluckerNet inference on PlueckerNet's Semantic3D test pairs -- what sim3_invariance_test.py needs.

    load_split()          their valid split (= their test set, main_test.py), 298 pairs; [m; d] lines, GT matches
    matcher(spec, dev)    -> f(p1, p2) = (n1, n2) score matrix
        "original"            PlueckerNet's own pretrained Semantic3D weights, lines fed as-is (their protocol)
        "case2"               PlueckerNet retrained by us with Sim(3) augmentation (scale 1-10x, rotation 0-90 deg), lines
                              through the hemisphere sign canon, as it was trained
        "pn:<ckpt>"           any other PlueckerNet checkpoint, as-is;  "pn+canon:<ckpt>" through the canon
        "spn:<ckpt>"          a ScalePluckerNet checkpoint (registration.match, raw lines -- it is sign- and Sim(3)-invariant)
    prec200(P, m)         their top-200 precision (inlier ratio): k = min(200, n1 n2), main_test.py

The network is THEIR code (third_party/PlueckerNet/model, imported read-only -- the fork is frozen); only the config
and the loading are repeated here.  Lines are [m; d] for both networks, never channel-swapped.

    python baselines/matcher/pluckernet_sem3d.py original case2 [--limit N]     # P@200 on the untransformed pairs
"""
import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

R = Path(__file__).resolve().parents[2]                              # repo root
PN = R / "third_party/PlueckerNet"
SPN = R / "third_party/ScalePluckerNet"
SPLIT = PN / "dataset/semantic3D_valid"
CKPT = {"original": PN / "output/semantic3D/preTrained/best_val_checkpoint.pth",
        "case2": PN / "output/semantic3D/pn_sem3d_s1to10r90/best_val_checkpoint.pth"}
MAX_LINES = 3000                                                     # their test skips larger cloud-1s


def load_split(max_lines=MAX_LINES):
    d = {k: pickle.load(open(SPLIT / f"{k}.pkl", "rb"), encoding="latin1")
         for k in ("matches", "plucker1", "plucker2", "R_gt", "t_gt")}
    pairs = [dict(i=i, m=d["matches"][i].astype(np.int64), p1=d["plucker1"][i].astype(np.float64),
                  p2=d["plucker2"][i].astype(np.float64), R=d["R_gt"][i].astype(np.float64),
                  t=d["t_gt"][i].reshape(3).astype(np.float64)) for i in range(len(d["t_gt"]))]
    return [p for p in pairs if len(p["p1"]) <= max_lines]


def canon(p):
    """Hemisphere sign canon: flip each [m; d] line so its direction's largest-|component| is positive."""
    p = np.asarray(p)
    a = np.abs(p[:, 3:]).argmax(1)
    s = np.sign(p[np.arange(len(p)), 3 + a])
    s[s == 0] = 1
    return p * s[:, None]


def load_pn(path, device="cpu"):
    """PluckerNetKnn with their default config (config.py) and a checkpoint, strict, eval mode."""
    from easydict import EasyDict
    if str(PN) not in sys.path:
        sys.path.insert(0, str(PN))
    for m in [m for m in sys.modules if m == "model" or m.startswith("model.")]:     # their package is called `model`
        if not str(getattr(sys.modules[m], "__file__", "")).startswith(str(PN)):
            del sys.modules[m]
    from model.model_plucker import PluckerNetKnn
    cfg = EasyDict(net_lambda=0.1, net_maxiter=30, net_nchannel=128, net_depth=12, GNN_layers=["self", "cross"] * 6,
                   net_gcnorm=True, net_batchnorm=True, net_knn=10, net_act_pos="post", net_topK=2000)
    net = PluckerNetKnn(cfg).to(device)
    net.load_state_dict(torch.load(path, map_location=device, weights_only=False)["state_dict"], strict=True)
    return net.eval()


def matcher(spec, device="cuda"):
    if spec.startswith("spn:"):
        sys.path.insert(0, str(SPN))
        from registration import load_matcher, match
        net = load_matcher(spec[4:], device)
        return lambda p1, p2: match(net, p1, p2, device).T          # registration.match is (query, reference)
    use_canon = spec == "case2" or spec.startswith("pn+canon:")
    net = load_pn(CKPT.get(spec, spec.split(":", 1)[-1]), device)
    prep = canon if use_canon else np.asarray

    def fw(p1, p2):
        a, b = (torch.from_numpy(np.asarray(prep(x), np.float32))[None].to(device) for x in (p1, p2))
        with torch.no_grad():
            o = net(a, b)
        return (o[0] if isinstance(o, (tuple, list)) else o)[0].float().cpu().numpy()
    return fw


def prec200(P, m):
    gt = np.zeros(P.shape, bool)
    gt[m[0], m[1]] = True
    k = min(200, P.size)
    return 100.0 * gt.ravel()[np.argpartition(P.ravel(), -k)[-k:]].mean()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("specs", nargs="+")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()
    pairs = load_split()[: a.limit or None]
    for spec in a.specs:
        f = matcher(spec, "cpu" if a.cpu else "cuda")
        print(f"{spec}: P@200 {np.mean([prec200(f(p['p1'], p['p2']), p['m']) for p in pairs]):.1f}% "
              f"over {len(pairs)} pairs", flush=True)
