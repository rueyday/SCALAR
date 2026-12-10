#!/usr/bin/env python3
"""Is the MP3D rendered-SLAM data closer to the real ScanNet++ cell than the parametric generators, in the space the network sees?
Encoder INPUT features (192 per line, weight-free) per map mean; real = ScanNet++ maps in evaluation/fsp15_diag/diag.pkl.
Per source (MP3D pairs, fsp16 valid ScanNet++-group-like pairs, fsp11 valid): effect size (mean |standardised mean difference| over the
192 features) and a 5-fold logistic-regression AUC (0.5 = indistinguishable), for query and reference maps; + label geometry and sizes.
    python domain_check.py [--n 400]
"""
import argparse, glob, os, pickle, sys
import numpy as np
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SPN = f'{R}/third_party/ScalePluckerNet'
sys.path[:0] = [SPN, f'{R}/data_prep/common']


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--n', type=int, default=400); a = ap.parse_args()
    import torch
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import cross_val_predict, StratifiedKFold
    from sklearn.metrics import roc_auc_score
    from lib.model import conv_in_ordinal
    from lib.dataloader import PairData
    from line_prep import segments_to_plucker
    torch.cuda.set_per_process_memory_fraction(0.1)
    enc = conv_in_ordinal(128).cuda()
    rng = np.random.default_rng(0)
    def feats(P):
        if len(P) > 3200:
            P = P[np.sort(rng.choice(len(P), 3200, replace=False))]
        with torch.no_grad():
            return enc._features(torch.from_numpy(np.asarray(P, np.float32))[None].cuda().transpose(1, 2))[0].mean(1).cpu().numpy()
    real = [r for r in pickle.load(open(f'{R}/evaluation/fsp15_diag/diag.pkl', 'rb')) if r['cell'] == 'ScanNet++' and r['nq'] > 1]
    Rf = {'q': np.array([r['f_Pq_mean'] for r in real]), 'r': np.array([r['f_Pr_mean'] for r in real])}
    src = {}
    files = sorted(glob.glob(f'{R}/evaluation/mp3d/pairs/*.npz'))
    files = [files[i] for i in rng.permutation(len(files))[:a.n]]
    q, r, nq, nr = [], [], [], []
    for f in files:
        z = np.load(f)
        Pq = segments_to_plucker(z['q1'].astype(float), z['q2'].astype(float)); Pr = segments_to_plucker(z['r1'].astype(float), z['r2'].astype(float))
        q.append(feats(Pq)); r.append(feats(Pr)); nq.append(len(Pq)); nr.append(len(Pr))
    src['mp3d'] = (np.array(q), np.array(r), nq, nr)
    for name in ('synthetic_fsp16', 'synthetic_fsp11'):
        ds = PairData(f'{SPN}/dataset/{name}_valid', max_lines=3200); q, r, nq, nr = [], [], [], []
        for i in rng.permutation(len(ds))[:a.n]:
            _, p1, p2 = ds[int(i)]; q.append(feats(p2.numpy())); r.append(feats(p1.numpy())); nq.append(len(p2)); nr.append(len(p1))
        src[name] = (np.array(q), np.array(r), nq, nr)
    print(f'real ScanNet++ maps: {len(real)}  median nq {np.median([x["nq"] for x in real]):.0f} nr {np.median([x["nr"] for x in real]):.0f}')
    for name, (Q, Rr, nq, nr) in src.items():
        row = f'{name:16s} n {len(Q):4d} med nq {np.median(nq):5.0f} nr {np.median(nr):5.0f}'
        for role, S in (('q', Q), ('r', Rr)):
            Rm = Rf[role]
            eff = float(np.mean(np.abs(Rm.mean(0) - S.mean(0)) / (np.sqrt((Rm.var(0) + S.var(0)) / 2) + 1e-6)))
            X = np.r_[Rm, S]; y = np.r_[np.ones(len(Rm)), np.zeros(len(S))]
            p = cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000)), X, y,
                                  cv=StratifiedKFold(5, shuffle=True, random_state=0), method='predict_proba')[:, 1]
            row += f' | {role}: eff {eff:.3f} AUC {roc_auc_score(y, p):.3f}'
        print(row, flush=True)


if __name__ == '__main__':
    main()
