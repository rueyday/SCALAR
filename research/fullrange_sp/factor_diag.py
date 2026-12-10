#!/usr/bin/env python3
"""Per-pair matcher scores on synthetic val splits, joined with the generator factors -- which synthetic directions a
model learns and which stay unlearnable (2026-11-05, after v115/fsp9 was rejected).

    python research/fullrange_sp/factor_diag.py run --ckpt v114=... --ckpt v115=... --split synthetic_fsp9_valid --out X.pkl
    python research/fullrange_sp/factor_diag.py report X.pkl

Per pair: top-100 precision of the plan (the trainer's val metric, without its >3000-line skip) and the plan BCE
(lib/loss.plan_bce), cap 4000 as in training.
"""
import argparse
import os
import pickle
import sys

import numpy as np

R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SPN = f"{R}/third_party/ScalePluckerNet"
sys.path.insert(0, SPN)


def cmd_run(a):
    import torch
    from lib.dataloader import PairData
    from lib.loss import plan_bce
    from lib.model import load_matcher
    dev = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(a.gpu_mem_frac)
    folder = f"{SPN}/dataset/{a.split}"
    ds = PairData(folder, max_lines=4000)
    z = np.load(f"{folder}/factors.npz", allow_pickle=True)
    rows = {"factors": z["info"][:len(ds)], "cols": list(z["cols"])}
    for spec in a.ckpt:
        tag, path = spec.split("=", 1)
        model = load_matcher(path, dev)
        prec, bce = np.zeros(len(ds)), np.zeros(len(ds))
        with torch.no_grad():
            for i in range(len(ds)):
                C, p1, p2 = ds[i]
                P = model(p1[None].to(dev), p2[None].to(dev)).float()
                bce[i] = float(plan_bce(P, C[None].to(dev)))
                Pf = P.flatten(1); k = min(100, Pf.shape[1])
                top = Pf.topk(k, dim=-1).indices[0].cpu()
                prec[i] = float(C.flatten()[top].sum()) / k * 100
                if i % 500 == 0:
                    print(tag, i, flush=True)
        rows[tag] = dict(prec=prec, bce=bce)
        del model
        torch.cuda.empty_cache()
    pickle.dump(rows, open(a.out, "wb"))


def regimes(F, cols):
    f = {c: F[:, i] for i, c in enumerate(cols)}
    g = {"all": np.ones(len(F), bool)}
    if "sym" in f:
        g["symmetric"] = f["sym"] > 0
        g["asym"] = f["sym"] == 0
        g["flat scene"] = f["flat"] > 0
        g["single face"] = f["face"] > 0
        g["frag >= 3"] = f["frag"] >= 3
        g["struct outl > 0.3"] = f["q_struct"] > 0.3
        g["ctr_out > 0.7"] = f["ctr_out"] > 0.7
    g["labels < 30"] = f["labels"] < 30
    g["labels >= 30"] = f["labels"] >= 30
    g["query < 150"] = f["n_qry"] < 150
    g["region < 0.15"] = f["region"] < 0.15
    g["r_out > 0.9"] = f["r_out"] > 0.9
    return g


def cmd_report(a):
    for path in a.files:
        d = pickle.load(open(path, "rb"))
        tags = [k for k in d if k not in ("factors", "cols")]
        print(f"\n== {os.path.basename(path)}  (top-100 precision % / plan BCE, mean)")
        print(f"{'regime':20s} {'n':>5s}" + "".join(f"{t + ' prec':>11s}{t + ' bce':>10s}" for t in tags))
        for name, m in regimes(d["factors"], d["cols"]).items():
            if m.sum() == 0:
                continue
            print(f"{name:20s} {m.sum():5d}" + "".join(f"{d[t]['prec'][m].mean():11.1f}{d[t]['bce'][m].mean():10.3f}"
                                                       for t in tags))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "report"])
    ap.add_argument("files", nargs="*")
    ap.add_argument("--ckpt", action="append")
    ap.add_argument("--split")
    ap.add_argument("--out")
    ap.add_argument("--gpu_mem_frac", type=float, default=0.2)
    a = ap.parse_args()
    {"run": cmd_run, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
