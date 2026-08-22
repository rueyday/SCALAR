#!/usr/bin/env python3
"""inspect_bench_failures.py — join benchmark per-pair results with data
quality (GT-correspondence count, trajectory APE) to answer: do failures
concentrate in weakly-constructed pairs, and what would tighter selection
gates do to the benchmark?

Usage: inspect_bench_failures.py <bench_log_with_rows> [variant]
       (variant selects the '#### <variant>' section; default: unified)
"""
import re
import sys

import numpy as np

log_path = sys.argv[1]
variant = sys.argv[2] if len(sys.argv) > 2 else 'unified'

# 1) benchmark rows for the chosen section
rows = {}
section = None
for ln in open(log_path):
    m = re.match(r'#### (\S+)', ln)
    if m:
        section = m.group(1)
        continue
    if section != variant:
        continue
    m = re.match(r'(\S+/seq\d+)\s+s_err=\s*([\d.]+)%\s+rot=\s*([\d.]+)\s+'
                 r't=\s*([\d.]+)m', ln)
    if m:
        rows[m.group(1)] = (float(m.group(2)), float(m.group(3)),
                            float(m.group(4)))
assert rows, f'no rows for variant {variant}'

# 2) GT-correspondence counts
ncorr = {}
for ln in open('test_data/7scenes/gt_corr/index.txt'):
    if ln.startswith('#'):
        continue
    p = ln.split()
    ncorr[p[0]] = int(p[1])

# 3) trajectory APE (mono maps)
ape = {}
for ln in open('results/traj_qc_7scenes_v2/index.csv'):
    p = ln.strip().split(',')
    if p[0] == 'label' or len(p) < 3 or p[1] != 'mono':
        continue
    ape[p[0]] = float(p[2])

DROP = {'stairs/seq05', 'stairs/seq06'}
data = []
for label, (se, re_, te) in rows.items():
    if label in DROP:
        continue
    ok = se < 10 and re_ < 5
    data.append((label, se, re_, te, ncorr.get(label, -1),
                 ape.get(label, -1.0), ok))

fails = [d for d in data if not d[6]]
succs = [d for d in data if d[6]]
print(f'variant={variant}: {len(succs)} success / {len(fails)} fail '
      f'of {len(data)}')
print('\nFAILING pairs (sorted by n_corr):')
print(f'{"pair":<22}{"s_err%":>8}{"rot":>8}{"t_m":>8}{"n_corr":>8}'
      f'{"APE_cm":>8}')
for label, se, re_, te, nc, ap, _ in sorted(fails, key=lambda d: d[4]):
    print(f'{label:<22}{se:>8.1f}{re_:>8.2f}{te:>8.3f}{nc:>8d}'
          f'{ap * 100:>8.1f}')

arr = lambda ds, i: np.array([d[i] for d in ds])
print(f'\nmedians   n_corr: fail {np.median(arr(fails, 4)):.0f} vs '
      f'success {np.median(arr(succs, 4)):.0f}   '
      f'APE: fail {np.median(arr(fails, 5)) * 100:.1f}cm vs '
      f'success {np.median(arr(succs, 5)) * 100:.1f}cm')

print('\nGate simulations (drop pairs below/above threshold, recompute):')
print(f'{"gate":<34}{"kept":>6}{"succ":>6}{"rate":>7}')
base_rate = len(succs) / len(data)
print(f'{"current (corr>=50, APE<=15cm)":<34}{len(data):>6}'
      f'{len(succs):>6}{base_rate:>7.0%}')
for name, keep_fn in [
    ('corr >= 100', lambda d: d[4] >= 100),
    ('corr >= 200', lambda d: d[4] >= 200),
    ('corr >= 300', lambda d: d[4] >= 300),
    ('corr >= 500', lambda d: d[4] >= 500),
    ('APE <= 10 cm', lambda d: d[5] <= 0.10),
    ('APE <= 8 cm', lambda d: d[5] <= 0.08),
    ('APE <= 6 cm', lambda d: d[5] <= 0.06),
    ('corr >= 300 AND APE <= 10 cm', lambda d: d[4] >= 300 and d[5] <= 0.10),
    ('corr >= 500 AND APE <= 8 cm', lambda d: d[4] >= 500 and d[5] <= 0.08),
]:
    kept = [d for d in data if keep_fn(d)]
    if not kept:
        continue
    s = sum(1 for d in kept if d[6])
    print(f'{name:<34}{len(kept):>6}{s:>6}{s / len(kept):>7.0%}')
