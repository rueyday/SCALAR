#!/usr/bin/env python3
"""splp_pick_best.py -- choose one Structure-PLP-SLAM setting, then assemble the
final map set from `evaluation/splp_sweep.csv`.

SELECTION RULE, and why it is what it is. The tempting rule -- take, per
sequence, whichever variant yields the most GT correspondences -- selects the
map using the very quantity the benchmark scores, which would flatter every
method downstream. So:

  1. ONE GLOBAL VARIANT is chosen: the one with the most USABLE sequences,
     ties broken by median correspondence count. That is a front-end setting,
     picked once, applied everywhere -- no per-sequence freedom.
  2. A sequence the global variant FAILS falls back to any variant that
     produces a usable map for it, chosen by ATE (reference-free) rather than
     by correspondence count. Fallbacks are listed explicitly below, because a
     mixed-config dataset is a caveat that belongs in the paper, not a detail.

Writes the chosen maps into evaluation/mono_maps/SPLP/ (symlinks) and
evaluation/splp_selection.csv.
"""
import argparse, csv, os, shutil
from collections import defaultdict

R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def load(path):
    rows = []
    with open(path) as fh:
        for r in csv.DictReader(fh):
            for k in ('ate', 'align', 'null', 'ratio', 'qovl'):
                r[k] = float(r[k]) if r[k] else float('nan')
            r['lines'] = int(r['lines'] or 0); r['corr'] = int(r['corr'] or 0)
            rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv', default=f'{R}/evaluation/splp_sweep.csv')
    ap.add_argument('--out', default=f'{R}/evaluation/mono_maps/SPLP')
    ap.add_argument('--dry', action='store_true')
    a = ap.parse_args()
    rows = load(a.csv)
    if not rows:
        print('no rows'); return
    variants = sorted({r['variant'] for r in rows}, key=lambda v: [r['variant'] for r in rows].index(v))

    print(f'{"variant":<10}{"usable":>8}{"total":>7}{"med corr":>10}{"med ate":>9}{"med lines":>11}')
    score = {}
    for v in variants:
        vr = [r for r in rows if r['variant'] == v]
        ok = [r for r in vr if r['status'] == 'OK']
        med = lambda xs: sorted(xs)[len(xs) // 2] if xs else float('nan')
        score[v] = (len(ok), med([r['corr'] for r in ok]))
        print(f'{v:<10}{len(ok):>8}{len(vr):>7}{med([r["corr"] for r in ok]):>10.0f}'
              f'{med([r["ate"] for r in ok]):>9.3f}{med([r["lines"] for r in ok]):>11.0f}')
    best = max(variants, key=lambda v: score[v])
    print(f'\nGLOBAL VARIANT: {best}  ({score[best][0]} usable, median {score[best][1]:.0f} corr)')

    by_seq = defaultdict(dict)
    for r in rows:
        by_seq[(r['cell'], r['seq'])][r['variant']] = r

    sel, fallbacks, dropped = {}, [], []
    for key, d in sorted(by_seq.items()):
        if best in d and d[best]['status'] == 'OK':
            sel[key] = d[best]; continue
        cands = [r for r in d.values() if r['status'] == 'OK']
        if not cands:
            dropped.append((key, sorted({r['status'] for r in d.values()}))); continue
        pick = min(cands, key=lambda r: r['ate'])
        sel[key] = pick; fallbacks.append((key, pick))

    if fallbacks:
        print(f'\nFALLBACKS ({len(fallbacks)} sequences the global variant failed):')
        for (cell, seq), r in fallbacks:
            print(f'  {cell:<11}{seq:<28}-> {r["variant"]:<9}'
                  f'ate {r["ate"]:.3f}  corr {r["corr"]}  ratio {r["ratio"]:.1f}')
    if dropped:
        print(f'\nDROPPED ({len(dropped)} sequences usable under NO variant):')
        for (cell, seq), st in dropped:
            print(f'  {cell:<11}{seq:<28}{", ".join(st)}')

    n_ok = defaultdict(int)
    for (cell, _), _ in sel.items():
        n_ok[cell] += 1
    print('\nFINAL SET: ' + ', '.join(f'{c} {n}' for c, n in sorted(n_ok.items())))

    out_csv = f'{R}/evaluation/splp_selection.csv'
    with open(out_csv, 'w') as fh:
        fh.write('cell,seq,variant,lines,ate,ratio,corr,qovl\n')
        for (cell, seq), r in sorted(sel.items()):
            fh.write(f'{cell},{seq},{r["variant"]},{r["lines"]},{r["ate"]:.4f},'
                     f'{r["ratio"]:.3f},{r["corr"]},{r["qovl"]:.2f}\n')
    print(f'selection -> {out_csv}')

    if a.dry:
        return
    for cell in n_ok:
        os.makedirs(f'{a.out}/{cell}', exist_ok=True)
    for f in [f'{a.out}/{c}/{n}' for c in n_ok for n in os.listdir(f'{a.out}/{c}')]:
        os.remove(f)
    for (cell, seq), r in sorted(sel.items()):
        src = f'{R}/evaluation/mono_maps/SPLP_{r["variant"]}/{cell}/{seq}.db'
        dst = f'{a.out}/{cell}/{seq}.db'
        os.symlink(src, dst)
    print(f'maps -> {a.out}/ (symlinks into the per-variant directories)')


if __name__ == '__main__':
    main()
