"""Rank-consistency of match candidates (2026-12-05, Ruey: "since we computed the rank might as well use it in scoring").
Offline diagnostic, no solver change: does a pose-free RANK-AGREEMENT score separate correct from wrong candidates better than the
Sinkhorn probability, and does re-ranking by it put more correct matches into the solver's top-300?

Candidates = v124's top-1000 (evaluation/solver_tune_v124_cells/cache.pkl, all 1997 pairs of the 2026-11-17 cells).
Correct = under the GT Sim(3): direction < 5 deg and foot offset < 2% of the reference extent (why.py rule).
Ranks = the encoder's ordering: line j ranked around line i by foot-point distance |q_j - q_i| (q from lib.model.line_offsets,
the map's least-squares centre), within each map.
Scores per candidate c = (i, j), against the support set S = the 200 most probable candidates (sharing neither i nor j):
  prob          Sinkhorn probability (what the solver uses now)
  spear         Spearman correlation over S between rank_q(i -> i') and rank_r(j -> j')   (correct matches agree)
  spear_near    the same over the half of S nearest to i in the query (partial-overlap robust)
  consensus     prob-weighted count of S members near i (rank < 128) whose partner is at a matching log-rank around j
                (|log(1+rank_r) - log(1+rank_q) - log(Nr/Nq)| < 0.5)
  prob_x_spear  prob * max(spear_near, 0)
Writes evaluation/rank_consistency/diag.pkl and prints per-cell: mean within-pair AUC, correct in top-300 by each score.
    python research/studies/rank_consistency/diag.py [--procs 8]"""
import argparse, os, pickle, sys
from multiprocessing import Pool
import numpy as np
R = '/home/rueyday/scale-aware-cross-modal-registration'
OUT = f'{R}/evaluation/rank_consistency'
ANG, POS, K, NS, TOP = np.cos(np.radians(5)), 0.02, 1000, 200, 300
SCORES = ('prob', 'spear', 'spear_near', 'prob_x_spear', 'consensus', 'prob_x_cons')


def split(P): return P[:, :3], P[:, 3:]
def transform(P, s, Rm, t):
    m, d = split(P); d2 = d @ Rm.T; return np.c_[s * m @ Rm.T + np.cross(t[None], d2), d2]
def feet(P):
    m, d = split(P); return np.cross(d, m)
def extent(Pr):
    f = feet(Pr); lo, hi = np.percentile(f, 5, 0), np.percentile(f, 95, 0); return float(np.linalg.norm(hi - lo))


def offsets(P):
    """numpy lib.model.line_offsets: perpendicular foot of each line from the map's least-squares centre."""
    m, d = split(P); d = d / np.linalg.norm(d, axis=1, keepdims=True)
    p0 = np.cross(d, m); A = (len(d) + 1e-6) * np.eye(3) - d.T @ d
    c = np.linalg.solve(A, p0.sum(0)); dp = p0 - c
    return dp - d * (dp * d).sum(1, keepdims=True)


def rank_rows(q, rows):
    """rank (0 = itself) of every line around each line in rows, by foot-point distance."""
    D = np.linalg.norm(q[rows][:, None] - q[None], axis=-1)
    o = np.argsort(D, axis=1, kind='stable'); rk = np.empty_like(o)
    np.put_along_axis(rk, o, np.arange(D.shape[1])[None].repeat(len(rows), 0), axis=1)
    return rk


def rankdata(x):
    return np.argsort(np.argsort(x, axis=-1, kind='stable'), axis=-1).astype(np.float64)


def corr(a, b, w=None):
    a = rankdata(a); b = rankdata(b)
    if w is None:
        a -= a.mean(1, keepdims=True); b -= b.mean(1, keepdims=True)
        return (a * b).sum(1) / np.sqrt((a * a).sum(1) * (b * b).sum(1) + 1e-12)
    out = np.zeros(len(a))
    for k in range(len(a)):
        x, y = a[k][w[k]], b[k][w[k]]
        x = x - x.mean(); y = y - y.mean(); out[k] = (x * y).sum() / np.sqrt((x * x).sum() * (y * y).sum() + 1e-12)
    return out


def auc(s, y):
    if y.all() or not y.any(): return np.nan
    r = rankdata(s[None])[0] + 1; n1 = y.sum(); n0 = len(y) - n1
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def one(args):
    p, (q, r, sc, shp) = args
    o = np.argsort(-sc)[:K]; q, r, sc = q[o], r[o], sc[o]
    Rg, s, t = np.asarray(p['Rg']), p['s'], np.asarray(p['t']).reshape(3)
    Pq2 = transform(p['Pq'], s, Rg, t); gate = POS * extent(p['Pr'])
    dq, dr = split(Pq2[q])[1], split(p['Pr'][r])[1]
    c = np.abs((dq * dr).sum(1)) > ANG
    df = feet(Pq2[q]) - feet(p['Pr'][r]); perp = df - (df * dr).sum(1, keepdims=True) * dr
    y = c & (np.linalg.norm(perp, axis=1) < gate)
    oq, orr = offsets(p['Pq']), offsets(p['Pr'])
    uq, iq = np.unique(q, return_inverse=True); ur, ir = np.unique(r, return_inverse=True)
    RQ, RR = rank_rows(oq, uq), rank_rows(orr, ur)
    S = np.arange(min(NS, len(q)))                                   # support = most probable candidates
    a = RQ[iq][:, q[S]].astype(np.float64); b = RR[ir][:, r[S]].astype(np.float64)
    valid = (q[None, S] != q[:, None]) & (r[None, S] != r[:, None])
    a[~valid] = np.nan; b[~valid] = np.nan
    # global Spearman over the valid support
    sp = np.zeros(len(q)); spn = np.zeros(len(q))
    for k in range(len(q)):
        v = valid[k]
        if v.sum() < 5: continue
        x, z = rankdata(a[k, v][None])[0], rankdata(b[k, v][None])[0]
        x -= x.mean(); z -= z.mean(); sp[k] = (x * z).sum() / np.sqrt((x * x).sum() * (z * z).sum() + 1e-12)
        near = a[k, v] <= np.median(a[k, v])
        if near.sum() >= 5:
            x, z = rankdata(a[k, v][near][None])[0], rankdata(b[k, v][near][None])[0]
            x -= x.mean(); z -= z.mean(); spn[k] = (x * z).sum() / np.sqrt((x * x).sum() * (z * z).sum() + 1e-12)
    # local consensus (outlier-robust): support members near i in the query (rank < 128) whose partner sits at a matching
    # log-rank around j, after the map-density offset beta = log(Nr / Nq); weighted by the support member's probability
    beta = np.log(len(p['Pr']) / len(p['Pq']))
    with np.errstate(invalid='ignore'):
        ok = (a < 128) & (np.abs(np.log1p(b) - np.log1p(a) - beta) < 0.5)
    cons = (ok & valid).astype(np.float64) @ sc[S]
    sco = dict(prob=sc, spear=sp, spear_near=spn, prob_x_spear=sc * np.maximum(spn, 0), consensus=cons,
               prob_x_cons=sc * cons)
    row = dict(cell=p['cell'], pid=p['pid'], n_correct=int(y.sum()))
    for k, v in sco.items():
        row[f'auc_{k}'] = auc(v, y)
        row[f'top_{k}'] = int(y[np.argsort(-v, kind='stable')[:TOP]].sum())
    return row


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--procs', type=int, default=8); ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    d = pickle.load(open(f'{R}/evaluation/solver_tune_v124_cells/cache.pkl', 'rb'))
    items = list(zip(d['pairs'], d['corr']['v124']))
    if a.limit: items = items[::max(1, len(items) // a.limit)][:a.limit]
    with Pool(a.procs) as pool:
        rows = pool.map(one, items, chunksize=4)
    os.makedirs(OUT, exist_ok=True); pickle.dump(rows, open(f'{OUT}/diag{"_lim" if a.limit else ""}.pkl', 'wb'))
    cells = sorted({x['cell'] for x in rows}) + ['ALL']
    print(f'{"cell":18s} {"n":>5s} ' + ' '.join(f'{"auc_" + k:>16s}' for k in SCORES) + '   correct in top-300 (sum; pairs >= 20)')
    for c in cells:
        rs = [x for x in rows if c == 'ALL' or x['cell'] == c]
        line = f'{c:18s} {len(rs):5d} ' + ' '.join(f'{np.nanmean([x["auc_" + k] for x in rs]):16.3f}' for k in SCORES)
        line += '   ' + '  '.join(f'{k} {sum(x["top_" + k] for x in rs)} ({sum(x["top_" + k] >= 20 for x in rs)})' for k in SCORES)
        print(line, flush=True)


if __name__ == '__main__':
    main()
