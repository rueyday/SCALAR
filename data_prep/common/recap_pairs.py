"""Rebuild the cap-4000 benchmark pairs with a different LINE-SELECTION rule (2026-10-23).

    python data_prep/common/recap_pairs.py --rule middle [--side both|query] [--domains scannetpp,space,spires]
        -> evaluation/pairs_cap4000_<tag>/scannetpp, test_data/{space,spires}/pairs_best_cap4000_<tag>/<cell>

Why (Ruey 2026-10-23, after looking at the Spires camera map): the benchmark keeps the 4000 LONGEST segments per map,
and in a camera map the longest segments are the worst triangulated (stretched along the viewing ray).  Blenheim 01:
5.2% of the 4000 longest camera lines lie within 0.5 m of a TLS edge vs 18.0% of the 20,699 they discard.

Rules (applied to a map only when it has more than `cap` lines):
  longest  the 4000 longest                         (current benchmark rule; --rule longest must reproduce it)
  middle   the 4000 around the MEDIAN length rank   (drops the longest and the shortest tails equally)
  window   --frac f: skip the longest floor(f * (n - cap)) lines, keep the next 4000.  f = 0 is `longest`,
           f = 0.5 is `middle` (identical), f = 1 keeps the shortest.  Tag win<100f>.
  sample   (Ruey 2026-10-23: "sample 4000 from the mean so we have a chance of getting the long lines") draw 4000
           WITHOUT replacement with weight exp(-(log len - mean log len)^2 / (2 sigma^2)): centred on the geometric
           mean length, long (and short) lines kept with a smaller but non-zero chance.  sigma -> 0 approaches
           `middle`, sigma = inf is uniform random.  Seeded by the pair id (reproducible).  Tag smp<10 sigma> / uni.
  all      no cap: every raw segment (Ruey 2026-10-23: "merge first").  The evaluator merges the full map and only
           caps the MERGED lines (uniform, MERGED_CAP) if a map is still above 4000.  Tag all.
--variants builds several rules in ONE pass over the raw maps, e.g. --variants window:0.25,sample:1,sample:inf
--side query applies the rule to the query only and keeps the reference at `longest`.
Same pairs, same GT pose, same GT rule and perp, same usable rule (map screen passed AND >= 12 GT corr AND >= 8 ref
lines) as the original builders; only the selection changes.  Tag = <rule> or <rule>_q.
"""
import argparse
import glob
import zlib
import json
import os
import sys

import numpy as np

R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for p in (f"{R}/data_prep/common", f"{R}/data_prep/space", f"{R}/data_prep/outdoor", f"{R}/third_party/ScalePluckerNet"):
    sys.path.insert(0, p)
from space_common import apply, gt_corr, read_db  # noqa: E402

CAP, MIN_CORR = 4000, 12


def gt_corr_blocked(Mt, L, perp, block=1000):
    """space_common.gt_corr in query blocks: identical result (the rule is a per-query argmax), bounded memory for
    uncapped maps (13k x 11k segments would need ~15 GB at once)."""
    qs, rs = [], []
    for i in range(0, len(Mt), block):
        q, r = gt_corr(Mt[i:i + block], L, perp=perp)
        qs.append(q + i); rs.append(r)
    return (np.concatenate(qs), np.concatenate(rs)) if qs else (np.zeros(0, int), np.zeros(0, int))


def select(X, rule, cap=CAP, frac=0.5, sigma=1.0, seed=0):
    if rule == "all" or len(X) <= cap:
        return X
    ln = np.linalg.norm(X[:, 3:6] - X[:, :3], axis=1)
    if rule == "sample":
        rng = np.random.default_rng(seed)
        if not np.isfinite(sigma):
            return X[np.sort(rng.choice(len(X), cap, replace=False))]
        z = np.log(np.maximum(ln, 1e-9)); w = np.exp(-0.5 * ((z - z.mean()) / sigma) ** 2)
        w = np.maximum(w, 1e-12 * w.max())
        return X[np.sort(rng.choice(len(X), cap, replace=False, p=w / w.sum()))]
    o = np.argsort(-ln, kind="stable")
    if rule == "longest":
        return X[o[:cap]]
    if rule in ("middle", "window"):
        k = (len(X) - cap) // 2 if rule == "middle" else int(frac * (len(X) - cap))
        return X[np.sort(o[k:k + cap])]
    raise ValueError(rule)


def sources(domain):
    """Yield (out_cell, pid, src_npz, raw_query, raw_ref, map_ok) for every built pair of a domain."""
    if domain == "scannetpp":
        for f in sorted(glob.glob(f"{R}/evaluation/pairs_cap4000/scannetpp/*.npz")):
            sc = os.path.basename(f)[:-4]
            yield ("scannetpp", sc, f, lambda sc=sc: read_db(f"{R}/evaluation/mono_maps/SPLP/scannetpp/{sc}.db")[0],
                   lambda sc=sc: np.load(f"{R}/evaluation/lidar_maps_scannetpp/{sc}__crease.npz")["lines"], True)
    elif domain == "space":
        sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), d) for d in ('data_prep/outdoor', 'data_prep/space')]   # repo layout 2026-11-06
        import build_pairs as B
        SP = f"{R}/test_data/space"
        idx = json.load(open(f"{SP}/pairs_best_cap4000/index.json"))
        for p in idx["pairs"]:
            fe = idx["maps"][p["query"]]["frontend"]
            yield (p["case"], p["pid"], f"{SP}/pairs_best_cap4000/{p['case']}/{p['pid']}.npz",
                   lambda q=p["query"], fe=fe: B.load_map(q, fe)[0],
                   lambda r=p["ref"]: np.load(f"{SP}/ref/{r}.npz")["lines"], p["query_status"] == "OK")
    elif domain == "spires":
        import pipeline as S
        SP = f"{R}/test_data/spires"
        idx = json.load(open(f"{SP}/pairs_best_cap4000/index.json"))
        assert idx["nfnd"] == 0, "slam maps were n_fnd-filtered; port that filter before re-capping"
        for p in idx["pairs"]:
            m = idx["maps"][p["pid"]]
            yield (p["cell"], p["pid"], f"{SP}/pairs_best_cap4000/{p['cell']}/{p['pid']}.npz",
                   lambda n=p["pid"], fe=m["frontend"]: S.load_map(n, fe)[0],
                   lambda w=p["walk"]: np.load(f"{SP}/ref/{w}__tls.npz")["lines"], m["status"] == "OK")


def out_dir(domain, cell, tag):
    if domain == "scannetpp":
        return f"{R}/evaluation/pairs_cap4000_{tag}/scannetpp"
    return f"{R}/test_data/{domain}/pairs_best_cap4000_{tag}/{cell}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rule", default="middle", choices=["longest", "middle", "window", "sample", "all"])
    ap.add_argument("--frac", type=float, default=0.5, help="--rule window: share of the excess skipped at the long end")
    ap.add_argument("--sigma", type=float, default=1.0, help="--rule sample: width in log-length (inf = uniform)")
    ap.add_argument("--no_gt", action="store_true", help="skip GT correspondences (qi = ri = empty, gt_skipped = True); "
                    "usable is copied from the source pair.  For uncapped outdoor maps, where GT takes ~2 min/pair and "
                    "the evaluator needs only the pose and the (source) pair list")
    ap.add_argument("--draw", type=int, default=0, help="sample: draw index; 0 = the original seeds, k > 0 adds tag _d<k>")
    ap.add_argument("--variants", default="", help="rule:param,... built in one pass (overrides --rule)")
    ap.add_argument("--side", default="both", choices=["both", "query"])
    ap.add_argument("--domains", default="scannetpp,space,spires")
    ap.add_argument("--parity", type=int, default=5, help="per domain: check --rule longest reproduces N source pairs")
    a = ap.parse_args()
    specs = []
    for v in (a.variants.split(",") if a.variants else [f"{a.rule}:{a.sigma if a.rule == 'sample' else a.frac}"]):
        rule, _, par = v.partition(":")
        par = float(par) if par else 0.5
        name = ("all" if rule == "all" else f"win{round(100 * par):02d}" if rule == "window" else
                ("uni" if not np.isfinite(par) else f"smp{round(10 * par):02d}") if rule == "sample" else rule)
        name += f"_d{a.draw}" if a.draw and rule == "sample" else ""
        specs.append(dict(rule=rule, par=par, tag=name + ("_q" if a.side == "query" else "")))

    def pick(X, sp, pid):
        key = pid if not a.draw else f"{pid}#draw{a.draw}"
        return select(X, sp["rule"], frac=sp["par"], sigma=sp["par"], seed=zlib.crc32(key.encode()))

    for dom in a.domains.split(","):
        rows, n_par = {sp["tag"]: [] for sp in specs}, 0
        for cell, pid, src, getq, getr, map_ok in sources(dom):
            g = np.load(src)
            P, L = np.asarray(getq(), float), np.asarray(getr(), float)
            if n_par < a.parity:                     # the old rule must give back the stored maps exactly
                Q0, L0 = select(P, "longest"), select(L, "longest")
                assert len(Q0) == len(g["q1"]) and np.allclose(np.sort(Q0, 0), np.sort(np.hstack([g["q1"], g["q2"]]), 0), atol=1e-4), f"query parity {pid}"
                assert np.allclose(np.sort(L0, 0), np.sort(np.hstack([g["r1"], g["r2"]]), 0), atol=1e-4), f"ref parity {pid}"
                n_par += 1
            s, Rm, t, perp = float(g["s_gt"]), np.asarray(g["R_gt"]), np.asarray(g["t_gt"]).reshape(3), float(g["perp"])
            for sp in specs:
                Q = pick(P, sp, pid)
                Lr = pick(L, sp, pid + "|ref") if a.side == "both" else select(L, "longest")
                if a.no_gt:
                    qi = ri = np.zeros(0, np.int64); usable = bool(g["usable"])
                else:
                    qi, ri = gt_corr_blocked(apply(Q, s, Rm, t), Lr, perp=perp)
                    min_corr = 0 if dom in ("space", "spires") else MIN_CORR   # GT pose only: space 2026-11-01, spires 2026-11-03
                    usable = bool(map_ok and len(qi) >= min_corr and len(Lr) >= 8)
                od = out_dir(dom, cell, sp["tag"]); os.makedirs(od, exist_ok=True)
                np.savez_compressed(f"{od}/{pid}.npz", q1=Q[:, :3], q2=Q[:, 3:6], r1=Lr[:, :3], r2=Lr[:, 3:6], s_gt=s,
                                    R_gt=Rm, t_gt=t, qi=qi, ri=ri, perp=perp, usable=usable, gt_skipped=a.no_gt)
                rows[sp["tag"]].append(dict(cell=cell, pid=pid, n_corr=int(len(qi)), n_corr_old=int(len(g["qi"])),
                                            usable=usable, usable_old=bool(g["usable"]), changed=bool(len(P) > CAP)))
        for sp in specs:
            rr_all = rows[sp["tag"]]
            for cell in sorted({r["cell"] for r in rr_all}):
                rr = [r for r in rr_all if r["cell"] == cell]
                print(f"{sp['tag']:10s} {dom:9s} {cell:14s} pairs {len(rr):4d}  usable {sum(r['usable'] for r in rr):4d} "
                      f"(longest {sum(r['usable_old'] for r in rr):4d})  median GT corr {np.median([r['n_corr'] for r in rr]):6.0f} "
                      f"(longest {np.median([r['n_corr_old'] for r in rr]):6.0f})  parity checked {n_par}", flush=True)
            od = out_dir(dom, "x", sp["tag"])
            json.dump(dict(rule=sp["rule"], param=sp["par"], side=a.side, cap=CAP, pairs=rr_all),
                      open(f"{os.path.dirname(od)}/recap_{dom}.json" if dom != "scannetpp" else f"{od}/../recap_{dom}.json", "w"),
                      indent=1)

if __name__ == "__main__":
    main()
