"""Domain classifier on the ENCODER INPUT features (diag.pkl): can a classifier tell real maps from fsp15 / fsp11 maps?
AUC 0.5 = indistinguishable. Per-line (16 sampled lines per map) and per-map mean features, GroupKFold by map."""
import pickle, numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.metrics import roc_auc_score
d = pd.DataFrame(pickle.load(open('evaluation/fsp15_diag/diag.pkl', 'rb')))
d = d[d.pid != '8a35ef3cfe']                                   # 1-line query map (NaN features)
d['g'] = d.cell.str.replace(r'^space_.*', 'space', regex=True)
def auc(A, B, role, lines):
    X, y, grp = [], [], []
    for lab, sub in ((1, A), (0, B)):
        for i, r in sub.iterrows():
            f = r[f'f_{role}_lines'][:16].astype(np.float32) if lines else r[f'f_{role}_mean'][None]
            X.append(f); y += [lab] * len(f); grp += [i] * len(f)
    X = np.concatenate(X); y = np.array(y); grp = np.array(grp)
    p = cross_val_predict(HistGradientBoostingClassifier(max_iter=100), X, y, groups=grp, cv=GroupKFold(5), method='predict_proba')[:, 1]
    return roc_auc_score(y, p)
s15, s11 = d[d.g == 'synthetic_fsp15'], d[d.g == 'synthetic_fsp11']
for g in ['ScanNet++', 'space', 'spires_submap']:
    R = d[d.g == g]; R = R.sample(min(600, len(R)), random_state=0)
    for role in ('Pq', 'Pr'):
        print(f"{g:14s} {'query' if role=='Pq' else 'ref  '}: real vs fsp15 AUC map {auc(R, s15, role, False):.3f} line {auc(R, s15, role, True):.3f}"
              f" | real vs fsp11 map {auc(R, s11, role, False):.3f} line {auc(R, s11, role, True):.3f}", flush=True)
print('fsp15 vs fsp11 query map', round(auc(s15, s11, 'Pq', False), 3), 'ref map', round(auc(s15, s11, 'Pr', False), 3), flush=True)
