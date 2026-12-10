"""Matcher precision on Spires reference variants: per pair, correct correspondences (GT pose: dir < 5 deg, offset < 2%
of the reference foot extent; why.py rule) among v124's top-300 / top-1000, + how many reference lines the variant has."""
import pickle, sys, numpy as np
ANG, POS = np.cos(np.radians(5)), 0.02
def feet(P): return np.cross(P[:, 3:], P[:, :3])
def ext(Pr):
    f = feet(Pr); return float(np.linalg.norm(np.percentile(f, 95, 0) - np.percentile(f, 5, 0)))
def tf(P, s, R, t):
    m, d = P[:, :3], P[:, 3:]; d2 = d @ R.T; return np.c_[s * m @ R.T + np.cross(t[None], d2), d2]
D = 'research/studies/spires_ref'
res = {}
for v in sys.argv[1:]:
    d = pickle.load(open(f'{D}/fwd_{v}.pkl', 'rb')); rows = {}
    for p, (q, r, sc, shp) in zip(d['pairs'], d['corr']['v124']):
        Pq = tf(p['Pq'].astype(float), p['s'], np.asarray(p['Rg']), np.asarray(p['t']).reshape(3)); Pr = p['Pr'].astype(float)
        Pq[:, 3:] /= np.linalg.norm(Pq[:, 3:], axis=1, keepdims=True); Pr[:, 3:] /= np.linalg.norm(Pr[:, 3:], axis=1, keepdims=True)
        g = POS * ext(Pr); o = np.argsort(-sc); q, r = q[o], r[o]
        a, b = Pq[q], Pr[r]
        c = np.abs((a[:, 3:] * b[:, 3:]).sum(1)) > ANG
        df = feet(a) - feet(b); df -= (df * b[:, 3:]).sum(1, keepdims=True) * b[:, 3:]
        ok = c & (np.linalg.norm(df, axis=1) < g)
        rows[p['pid']] = (int(ok[:300].sum()), int(ok[:1000].sum()), len(Pr))
    res[v] = rows
    a = np.array(list(rows.values()))
    print(f"{v:16s} n {len(a)}  top300 correct: median {np.median(a[:,0]):.0f} mean {a[:,0].mean():.1f}  zero {int((a[:,0]==0).sum())}  >=10 {int((a[:,0]>=10).sum())} |"
          f" top1000 median {np.median(a[:,1]):.0f} mean {a[:,1].mean():.1f} | ref lines median {np.median(a[:,2]):.0f}")
b = res.get('shipped')
if b:
    for v, rows in res.items():
        if v == 'shipped': continue
        k = [x for x in rows if x in b]; w = sum(rows[x][0] > b[x][0] for x in k); l = sum(rows[x][0] < b[x][0] for x in k)
        print(f"  {v} vs shipped, top300 correct per pair: more {w} / fewer {l}")
pickle.dump(res, open(f'{D}/topk_correct.pkl', 'wb'))
