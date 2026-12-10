"""Acceptance test for a space generator: far-bin ordinal-context AUC of GT pairs (the space-primitives agent's metric,
research/fullrange_sp/agent_space_prims/prims_common.py; real space 0.725, fsp4 0.885 on merged clouds).

    [FSP_GEN=<module>] python research/fullrange_sp/context_auc.py [--n 120]
Per synthetic space pair: merge both clouds (data_prep/common/line_prep.merge_lines), carry the training matches through the merge labels,
ordinal bins of both clouds, far-bin (4-7) distance of each GT pair vs a random reference line; pooled AUC
P(true partner closer).  Also the reference part shares (info["ref_piece"]) when the generator provides them.
"""
import argparse
import collections
import importlib
import os
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for p in (f"{R}/third_party/ScalePluckerNet", f"{R}/data_prep/common", f"{R}/research/fullrange_sp/agent_space_prims"):
    sys.path.insert(0, p)
sys.path.append(f"{R}/attic/generators_2026-10-23")   # pre-fsp5 generators (moved out of the submodule 2026-10-23)
from prims_common import context_distances, ordinal_bins  # noqa: E402
sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), d) for d in ('data_prep/common',)]   # repo layout 2026-11-06
from line_prep import merge_lines  # noqa: E402

G = importlib.import_module(os.environ.get("FSP_GEN", "synthetic_gen"))   # its fsp5 generator


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=120)
    a = ap.parse_args()
    np.random.seed(3); rng = np.random.default_rng(3)
    t, r, shares = [], [], collections.Counter()
    for _ in range(a.n):
        out = G.generate_pair_fsp("space", return_info=True); inf = out["info"]
        if "ref_piece" in inf:
            shares.update(inf["ref_piece"].tolist())
        ref, qry = inf["ref_seg"], inf["qry_seg"]
        Pr, Pq = G._plucker(ref).astype(float), G._plucker(qry).astype(float)
        rq, rr = G.rule_pairs(qry, ref, inf["perp"])
        if len(rq) < 5:
            continue
        Prm, lr = merge_lines(Pr); Pqm, lq = merge_lines(Pq)
        pm = np.unique(np.stack([lq[rq], lr[rr]], 1), axis=0)
        cd = context_distances(ordinal_bins(Pqm), ordinal_bins(Prm), pm[:, 0], pm[:, 1], rng)
        t += list(cd["far_t"]); r += list(cd["far_r"])
    y = np.r_[np.ones(len(t)), np.zeros(len(r))]; s = -np.r_[t, r]
    print(f"{os.environ.get('FSP_GEN', 'synthetic_gen')}: far-bin context AUC {roc_auc_score(y, s):.3f} over {len(t)} GT pairs "
          f"(real space 0.725, fsp4 0.885)")
    if shares:
        tot = sum(shares.values()); g = lambda *k: sum(shares[x] for x in k) / tot
        print(f"   ref shares: sheets {g('sheet_rim', 'sheet_seam'):.2f} | boxes+body {g('box', 'body'):.2f} | cyl+dish {g('cylinder', 'dish'):.2f} | "
              f"truss+boom {g('truss', 'boom'):.2f} | detail {g('detail'):.2f} | spur {g('spur'):.2f}   (real .32/.27/.23/.05/.06/<=.08)")


if __name__ == "__main__":
    main()
