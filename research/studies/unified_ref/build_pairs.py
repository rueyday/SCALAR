#!/usr/bin/env python3
"""ScanNet++ pairs with a different reference, from ANY source pair set (default the q3200 cell), optionally a scene subset.
Same queries / GT poses / perp; only r1/r2 from <ref>/<scene>.npz and qi/ri recomputed (space_common.gt_corr), as
data_prep/indoor/build_scannetpp_pairs_ref.py.  --ref copy = keep the source reference (control on the same subset).
    python build_pairs.py --ref DIR|copy --out DIR [--src evaluation/pairs_gt/scannetpp_render_q3200] [--scenes list.txt]
"""
import argparse, glob, json, os, re, shutil, sys
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np
from multiprocessing import Pool
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, f'{R}/data_prep/common')
from space_common import apply, gt_corr


def scene_of(name):
    """pair file -> scene id: strip '.npz' and a q3200 split suffix (h<k> half, p<K><k> piece); ids are 10 hex chars except the
    numeric iPhone-NVS ones (e.g. 511061232, 7104910700000), so never slice by length."""
    return re.sub(r'(h\d|p\d\d+)$', '', name[:-4]) if len(name[:-4]) > 10 or not name[:-4].isdigit() else name[:-4]


def build(t):
    f, ref, out = t
    name = os.path.basename(f); sc = scene_of(name)
    if ref == 'copy':
        shutil.copy(f, f'{out}/{name}'); g = np.load(f); return dict(pair=name, n_ref=len(g['r1']), gt=len(g['qi']))
    rf = f'{ref}/{sc}.npz'
    if not os.path.exists(rf):
        return dict(pair=name, status='no reference')
    g = dict(np.load(f, allow_pickle=True)); L = np.load(rf)['lines'].astype(float)
    Mt = apply(np.c_[g['q1'], g['q2']].astype(float), float(g['s_gt']), np.asarray(g['R_gt']), np.asarray(g['t_gt']).reshape(3))
    qs, rs = [], []
    for k in range(0, len(Mt), 1000):
        q, r = gt_corr(Mt[k:k + 1000], L, perp=float(g['perp'])); qs.append(q + k); rs.append(r)
    g.update(r1=L[:, :3], r2=L[:, 3:6], qi=np.concatenate(qs).astype(int), ri=np.concatenate(rs).astype(int))
    np.savez_compressed(f'{out}/{name}', **g)
    return dict(pair=name, n_ref=len(L), gt=len(g['qi']))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ref', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--src', default=f'{R}/evaluation/pairs_gt/scannetpp_render_q3200')
    ap.add_argument('--scenes'); ap.add_argument('--procs', type=int, default=6)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    fs = sorted(glob.glob(f'{a.src}/*.npz'))
    if a.scenes:
        keep = set(open(a.scenes).read().split()); fs = [f for f in fs if scene_of(os.path.basename(f)) in keep]
    with Pool(a.procs) as p:
        res = p.map(build, [(f, a.ref, a.out) for f in fs])
    json.dump(res, open(f'{a.out}.json', 'w'))
    ok = [r for r in res if 'gt' in r]
    print(f'{a.out}: {len(ok)}/{len(res)} pairs, ref median {np.median([r["n_ref"] for r in ok]):.0f}, '
          f'GT median {np.median([r["gt"] for r in ok]):.0f}, pairs with >= 3 GT {sum(r["gt"] >= 3 for r in ok)}')


if __name__ == '__main__':
    main()
