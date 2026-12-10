#!/usr/bin/env python3
"""Why did the cell-matched fsp15 fine-tune (v140) LOSE to v124 on the real cells? (Ruey 2026-11-28: "the synthetic should almost
mimic the distribution (overfit even), look into it").

Per pair, on the settled real cells (evaluator gating) and on fsp15 / fsp11 valid pairs, with v124 and v140:
  - top-100 precision of the plan vs the labels (= the trainer's val metric, so real and synthetic are on one yardstick);
  - correct matches in the plan's top-300 under the GT pose (direction < 5 deg, offset < 2% of the reference extent; why.py rule);
  - the ENCODER INPUT features (192 per line, weight-free) -> per-map mean + 64 sampled lines per map, for a domain classifier;
  - label geometry: per labelled pair, angle between the lines and offset distance / reference extent under the GT pose.
Writes OUT.pkl.   python diag.py --out evaluation/fsp15_diag/diag.pkl [--n_syn 600]
"""
import argparse, glob, os, pickle, sys, zlib
import numpy as np
import torch

R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
SPN = f"{R}/third_party/ScalePluckerNet"
sys.path[:0] = [SPN, f"{R}/baselines", f"{R}/data_prep/common"]
from lib.model import load_matcher          # noqa: E402
from lib.dataloader import PairData          # noqa: E402
from line_prep import segments_to_plucker    # noqa: E402
CAP = 3200
CKPT = {"v124": f"{SPN}/output/synthetic_fsp11/v124_fsp11_ft_f8/best_val_checkpoint.pth",
        "v140": f"{SPN}/output/synthetic_fsp15/v140_fsp15_ft_f8/best_val_checkpoint.pth"}


def cap_idx(n, key):
    return np.arange(n) if n <= CAP else np.sort(np.random.default_rng(zlib.crc32(key.encode())).choice(n, CAP, replace=False))


def real_pairs():
    os.environ.setdefault("MAP_GATE", "0.3")
    import eval_matchers_real as E
    out = []
    for p in E.load_pairs():
        if not E._map_ok(p, 0.3):
            continue
        d = {"ScanNet++": E.SCANNET_PAIRS}.get(p["cell"])
        f = None
        for cand in ([f"{R}/{E.SCANNET_PAIRS}/{p['pid']}.npz"] if p["cell"] == "ScanNet++" else
                     [f"{R}/{E.SPIRES_PAIRS}/{p['cell']}/{p['pid']}.npz"] if p["cell"].startswith("spires") else
                     [f"{R}/test_data/space/pairs_best_cap4000_all/{p['cell'][6:]}/{p['pid']}.npz"]):
            if os.path.exists(cand):
                f = cand
        g = np.load(f)
        qi_c, ri_c = cap_idx(len(g["q1"]), p["pid"] + "|q"), cap_idx(len(g["r1"]), p["pid"] + "|r")
        mq = -np.ones(len(g["q1"]), int); mq[qi_c] = np.arange(len(qi_c))
        mr = -np.ones(len(g["r1"]), int); mr[ri_c] = np.arange(len(ri_c))
        gq, gr = mq[g["qi"]], mr[g["ri"]]; k = (gq >= 0) & (gr >= 0)
        s, Rg, t = float(g["s_gt"]), np.asarray(g["R_gt"]), np.asarray(g["t_gt"]).reshape(3)
        q1, q2 = g["q1"][qi_c].astype(float), g["q2"][qi_c].astype(float)
        out.append(dict(cell=p["cell"], pid=p["pid"], Pq=segments_to_plucker(q1, q2),
                        Pr=segments_to_plucker(g["r1"][ri_c].astype(float), g["r2"][ri_c].astype(float)),
                        Pq_gt=segments_to_plucker(s * q1 @ Rg.T + t, s * q2 @ Rg.T + t),
                        lab=np.stack([gr[k], gq[k]])))
    return out


def syn_pairs(name, n):
    ds = PairData(f"{SPN}/dataset/{name}_valid", max_lines=CAP)
    out = []
    for i in range(min(n, len(ds))):
        C, p1, p2 = ds[i]
        r, q = np.nonzero(C.numpy())
        out.append(dict(cell=name, pid=str(i), Pq=p2.numpy(), Pr=p1.numpy(), Pq_gt=p2.numpy(), lab=np.stack([r, q])))
    return out


def feet(P):
    return np.cross(P[:, 3:6], P[:, :3])


def geo_ok(Pq, Pr, ext):
    """(Nr, Nq) -> fn(ri, qi) correct under the GT-posed query: direction < 5 deg and foot-to-line offset < 2% extent."""
    dq, dr = Pq[:, 3:] / np.linalg.norm(Pq[:, 3:], axis=1, keepdims=True), Pr[:, 3:] / np.linalg.norm(Pr[:, 3:], axis=1, keepdims=True)
    fq, fr = feet(Pq), feet(Pr)
    def f(ri, qi):
        ang = np.degrees(np.arccos(np.clip(np.abs((dq[qi] * dr[ri]).sum(1)), 0, 1)))
        v = fq[qi] - fr[ri]; off = np.linalg.norm(v - (v * dr[ri]).sum(1, keepdims=True) * dr[ri], axis=1)
        return ang, off / ext
    return f


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--n_syn", type=int, default=600)
    a = ap.parse_args()
    torch.cuda.set_per_process_memory_fraction(0.2)
    dev = torch.device("cuda")
    pairs = real_pairs() + syn_pairs("synthetic_fsp15", a.n_syn) + syn_pairs("synthetic_fsp11", a.n_syn)
    print(len(pairs), "pairs", flush=True)
    models = {k: load_matcher(v, dev) for k, v in CKPT.items()}
    enc = models["v124"].FeatureExtractor.conv_in
    rng = np.random.default_rng(0)
    rows = []
    for n, p in enumerate(pairs):
        t = lambda P: torch.from_numpy(np.asarray(P, np.float32))[None].to(dev)
        ext = float(np.linalg.norm(np.percentile(feet(p["Pr"]), 95, 0) - np.percentile(feet(p["Pr"]), 5, 0)))
        geo = geo_ok(p["Pq_gt"], p["Pr"], ext)
        o = dict(cell=p["cell"], pid=p["pid"], nq=len(p["Pq"]), nr=len(p["Pr"]), nlab=p["lab"].shape[1])
        lab = set(map(tuple, p["lab"].T.tolist()))
        if p["lab"].shape[1]:
            ang, off = geo(p["lab"][0], p["lab"][1]); o["lab_ang"], o["lab_off"] = ang.astype(np.float32), off.astype(np.float32)
        for m, net in models.items():
            P = net(t(p["Pr"]), t(p["Pq"]))[0].float().flatten()
            top = P.topk(min(300, P.numel())).indices.cpu().numpy()
            ri, qi = top // len(p["Pq"]), top % len(p["Pq"])
            o[f"{m}_p100"] = float(np.mean([(r, q) in lab for r, q in zip(ri[:100], qi[:100])])) * 100
            ang, off = geo(ri, qi)
            o[f"{m}_c300"] = int(((ang < 5) & (off < 0.02)).sum())
        for role in ("Pq", "Pr"):
            F = enc._features(t(p[role]).transpose(1, 2).float())[0].T.cpu().numpy()        # (N, 192)
            o[f"f_{role}_mean"] = F.mean(0).astype(np.float32)
            o[f"f_{role}_lines"] = F[rng.choice(len(F), min(64, len(F)), replace=False)].astype(np.float16)
        rows.append(o)
        if n % 200 == 0:
            print(n, p["cell"], {k: o[k] for k in o if k.endswith(("p100", "c300"))}, flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    pickle.dump(rows, open(a.out, "wb"))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
