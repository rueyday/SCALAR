#!/usr/bin/env python3
"""fsp16 calibration (2026-11-28): per cell group, coordinate search over noise-factor multipliers (synthetic_gen.py fsp16,
FSP16_KNOBS) minimising a REAL-vs-SYNTHETIC classifier AUC on the ENCODER INPUT features (the space the network sees).

Score of a config = mean of the query-map and reference-map AUCs (logistic regression on the per-map mean of the 192 encoder
features, 5-fold CV; 0.5 = indistinguishable), real maps = the settled cells (evaluation/fsp15_diag/diag.pkl).
Also reported: label geometry (angle / offset of labelled pairs, median) vs real.

    python knob_search.py --out evaluation/fsp16_calib/search.json [--n 300] [--groups ScanNet++,space,spires]
Resumable: configs already in --out are not re-run.  Writes the best knobs to evaluation/fsp16_calib/knobs.json at the end.
"""
import argparse, json, multiprocessing as mp, os, pickle, sys
import numpy as np

R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
SPN = f"{R}/third_party/ScalePluckerNet"
GROUPS = ("ScanNet++", "space", "spires")
REAL_KEY = {"ScanNet++": "ScanNet++", "space": "space", "spires": "spires_submap"}
FACTORS = os.environ.get("KNOB_FACTORS", "ref_sdir,sdir,ref_soff,soff,jit,alpha,r_out,dup_r,dup_q,frag,q_struct,junk").split(",")
LEVELS = [float(x) for x in os.environ.get("KNOB_LEVELS", "0.25,0.5,2,4").split(",")]


def _gen(args):
    g, knobs, seed = args
    os.environ["FSP16_W"] = ",".join("1" if x == g else "0" for x in GROUPS)
    os.environ["FSP16_KNOBS"] = json.dumps({g: knobs})
    sys.path.insert(0, SPN)
    import synthetic_gen as M
    M._KNOBS16[0] = None; M.FSP16_W[:] = [1.0 if x == g else 0.0 for x in GROUPS]
    np.random.seed(seed)
    ok = M.GENERATORS["fsp16"]["ok"]
    while True:
        try:
            pr, _ = M.fsp16_pair()
        except (ValueError, IndexError, np.linalg.LinAlgError):
            continue
        if ok(pr):
            return pr["plucker1"].astype(np.float32), pr["plucker2"].astype(np.float32), pr["matches"]


def feet(P):
    return np.cross(P[:, 3:6], P[:, :3])


def lab_geo(Pq, Pr, lab):
    dq = Pq[:, 3:] / np.linalg.norm(Pq[:, 3:], axis=1, keepdims=True); dr = Pr[:, 3:] / np.linalg.norm(Pr[:, 3:], axis=1, keepdims=True)
    ext = float(np.linalg.norm(np.percentile(feet(Pr), 95, 0) - np.percentile(feet(Pr), 5, 0)))
    ri, qi = lab
    ang = np.degrees(np.arccos(np.clip(np.abs((dq[qi] * dr[ri]).sum(1)), 0, 1)))
    v = feet(Pq)[qi] - feet(Pr)[ri]; off = np.linalg.norm(v - (v * dr[ri]).sum(1, keepdims=True) * dr[ri], axis=1) / ext
    return ang, off


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--groups", default=",".join(GROUPS)); ap.add_argument("--procs", type=int, default=12)
    ap.add_argument("--start", help="json file of starting knobs per group (e.g. knobs.json); with KNOB_FACTORS=none only scores it")
    a = ap.parse_args()
    import torch
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import cross_val_predict, StratifiedKFold
    from sklearn.metrics import roc_auc_score
    sys.path.insert(0, SPN)
    from lib.model import conv_in_ordinal
    torch.cuda.set_per_process_memory_fraction(0.15)
    enc = conv_in_ordinal(128).cuda()
    feats = lambda P: enc._features(torch.from_numpy(P)[None].cuda().transpose(1, 2).float())[0].mean(1).cpu().numpy()
    real = pickle.load(open(f"{R}/evaluation/fsp15_diag/diag.pkl", "rb"))
    res = json.load(open(a.out)) if os.path.exists(a.out) else {}
    pool = mp.get_context("spawn").Pool(a.procs)

    def score(g, knobs):
        key = g + "|" + json.dumps(knobs, sort_keys=True)
        if key in res:
            return res[key]["score"]
        prs = pool.map(_gen, [(g, knobs, 7000 + i) for i in range(a.n)], chunksize=2)
        S = {"Pq": np.array([feats(p[1]) for p in prs]), "Pr": np.array([feats(p[0]) for p in prs])}
        rr = [r for r in real if r["cell"].startswith(REAL_KEY[g]) and r["nq"] > 1]
        rng = np.random.default_rng(0); rr = [rr[i] for i in rng.permutation(len(rr))[:600]]
        aucs, effs = {}, {}
        for role in ("Pq", "Pr"):
            Rm = np.array([r[f"f_{role}_mean"] for r in rr])
            effs[role] = float(np.mean(np.abs(Rm.mean(0) - S[role].mean(0)) / (np.sqrt((Rm.var(0) + S[role].var(0)) / 2) + 1e-6)))
            X = np.r_[Rm, S[role]]; y = np.r_[np.ones(len(rr)), np.zeros(len(S[role]))]
            p = cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000)), X, y,
                                  cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1]
            aucs[role] = float(roc_auc_score(y, p))
        geo = [lab_geo(p[1], p[0], p[2]) for p in prs if p[2].shape[1]]
        ang, off = np.concatenate([x[0] for x in geo]), np.concatenate([x[1] for x in geo])
        out = dict(group=g, knobs=knobs, auc_q=aucs["Pq"], auc_r=aucs["Pr"], eff_q=effs["Pq"], eff_r=effs["Pr"], score=(effs["Pq"] + effs["Pr"]) / 2,
                   lab_ang=float(np.median(ang)), lab_off=float(np.median(off)))
        res[key] = out
        json.dump(res, open(a.out, "w"), indent=1)
        print(f"{g:9s} {json.dumps(knobs, sort_keys=True):70s} eff q {effs['Pq']:.3f} r {effs['Pr']:.3f} AUC q {aucs['Pq']:.3f} r {aucs['Pr']:.3f} | labels {out['lab_ang']:.2f} deg "
              f"{out['lab_off']:.4f}", flush=True)
        return out["score"]

    best_all = {}
    for g in a.groups.split(","):
        best = json.load(open(a.start)).get(g, {}) if a.start else {}; best_s = score(g, best)
        for sweep in range(int(os.environ.get("KNOB_SWEEPS", "1"))):                                    # two passes of coordinate descent
            for f in [x for x in FACTORS if x != "none"]:
                for lv in LEVELS:
                    k = dict(best); k[f] = lv
                    if lv == 1.0:
                        k.pop(f)
                    s = score(g, k)
                    if s < best_s - 0.01:
                        best, best_s = k, s
        best_all[g] = best
        print(f"== {g} best {best} score {best_s:.3f}", flush=True)
    if not os.environ.get("KNOB_TEST"):
        json.dump(best_all, open(f"{R}/evaluation/fsp16_calib/knobs.json", "w"), indent=1)
    print("== knobs ->", best_all)


if __name__ == "__main__":
    main()
