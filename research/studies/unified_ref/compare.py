#!/usr/bin/env python3
"""Paired 15%-oracle comparison of two pair dirs (each with oracle15.json), MAP_GATE 0.3 applied (space by query map, Spires by pid).
    python compare.py CURRENT_DIR NEW_DIR"""
import json, sys, numpy as np
from scipy.stats import binomtest
R = '/home/rueyday/scale-aware-cross-modal-registration'
Q = json.load(open(f'{R}/test_data/query_map_quality.json'))
def gate(r):
    if r['cell'] == 'spires_submap':
        return Q['spires'][r['pid']] >= 0.3
    return Q['space']['__'.join(r['pid'].split('__')[:2])] >= 0.3
A = {(r['cell'], r['pid']): r for r in json.load(open(f'{sys.argv[1]}/oracle15.json')) if gate(r)}
B = {(r['cell'], r['pid']): r for r in json.load(open(f'{sys.argv[2]}/oracle15.json')) if gate(r)}
ok = lambda r, k, s: bool(r['arms'].get(k)) and r['arms'][k][0] < 5 and (not s or r['arms'][k][1] < 10)
for cell in sorted({c for c, _ in A}):
    ks = [k for k in A if k[0] == cell and k in B]
    line = f'{cell:14s} n {len(ks):4d} GT med {np.median([A[k]["gt"] for k in ks]):4.0f} -> {np.median([B[k]["gt"] for k in ks]):4.0f}' \
           f'  ref med {np.median([A[k]["nr"] for k in ks]):5.0f} -> {np.median([B[k]["nr"] for k in ks]):5.0f}'
    for arm in ('p1984', 'p19995'):
        for s, lab in ((1, 'strict'), (0, 'rot<5')):
            a = sum(ok(A[k], arm, s) for k in ks); b = sum(ok(B[k], arm, s) for k in ks)
            x = sum(ok(B[k], arm, s) and not ok(A[k], arm, s) for k in ks); y = sum(ok(A[k], arm, s) and not ok(B[k], arm, s) for k in ks)
            line += f' | {arm} {lab} {a}->{b} (+{x}/-{y} p {binomtest(x, x + y).pvalue if x + y else 1:.2f})'
    print(line)
