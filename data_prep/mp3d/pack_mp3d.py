#!/usr/bin/env python3
"""MP3D rendered-SLAM pairs (evaluation/mp3d/pairs/*.npz) -> trainer dataset (packed_v1: plucker1 = REFERENCE, plucker2 = QUERY in its
own SLAM frame, matches = [ref; query] = the benchmark-rule GT of the pair).
Each pair gives K variants: both clouds uniformly subsampled to the largest FSP12_GRID size <= f * n, f ~ U(0.7, 1) (variant 0: f = 1),
so same-shape pairs batch (BucketBatchSampler) and the subsampling doubles as augmentation; labels of dropped lines removed.
Split by HOUSE: valid = VALID_HOUSES (v144's four MP3D houses, fixed 2026-11-30 so adding a source never changes the split; the seeded draw is
still made, so the variant draws are identical to v143/v144 for the same files). Other sources: --pairs takes dirs under evaluation/mp3d
('pairs', 'pairs_div') or under evaluation/ when the name has a '/' ('replica/pairs_div').
    python pack_mp3d.py --name synthetic_mp3d3 --k 8 --pairs pairs,pairs_div,replica/pairs_div
    python pack_mp3d.py --name synthetic_mp3d --k 8 --out ~/scalar_datasets_local
"""
import argparse, glob, os, sys
import numpy as np
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SPN = f'{R}/third_party/ScalePluckerNet'
sys.path.insert(0, f'{R}/data_prep/common')
from line_prep import segments_to_plucker   # noqa: E402
GRID = np.array([32, 48, 64, 80, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048, 2560, 3200])
MIN_GT = 5
VALID_HOUSES = ['5q7pvUzZiYa', 'e9zR4mvMWw7', 'kEZ7cmS4wCh', 'vyrNrziPKCB']   # = v144's draw (seed 171)


def snap(n, f):
    g = GRID[GRID <= f * n]
    return int(g[-1]) if len(g) else 0                               # < 32 lines: variant skipped


def variants(z, k, rng):
    Pq = segments_to_plucker(z['q1'].astype(float), z['q2'].astype(float)).astype(np.float32)
    Pr = segments_to_plucker(z['r1'].astype(float), z['r2'].astype(float)).astype(np.float32)
    qi, ri = z['qi'].astype(int), z['ri'].astype(int)
    out = []
    for v in range(k):
        f = 1.0 if v == 0 else rng.uniform(0.7, 1.0)
        nq, nr = snap(len(Pq), f), snap(len(Pr), f)
        if nq < GRID[0] or nr < GRID[0]:
            continue
        sq = np.sort(rng.choice(len(Pq), nq, replace=False)); sr = np.sort(rng.choice(len(Pr), nr, replace=False))
        mq = -np.ones(len(Pq), int); mq[sq] = np.arange(nq); mr = -np.ones(len(Pr), int); mr[sr] = np.arange(nr)
        a, b = mr[ri], mq[qi]; keep = (a >= 0) & (b >= 0)
        if keep.sum() < MIN_GT:
            continue
        out.append((Pr[sr], Pq[sq], np.stack([a[keep], b[keep]]).astype(np.int32)))
    return out


def write(items, dst):
    tmp = f'{dst}/packed_v1.tmp'; os.makedirs(tmp, exist_ok=True)
    for v, j, ax in (('plucker1', 0, 0), ('plucker2', 1, 0), ('matches', 2, 1)):
        arrs = [it[j] for it in items]
        np.save(f'{tmp}/{v}.npy', np.concatenate(arrs, ax))
        np.save(f'{tmp}/{v}_off.npy', np.r_[0, np.cumsum([x.shape[ax] for x in arrs])].astype(np.int64))
    os.replace(tmp, f'{dst}/packed_v1')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--name', default='synthetic_mp3d'); ap.add_argument('--k', type=int, default=8)
    ap.add_argument('--out', default=os.path.expanduser('~/scalar_datasets_local')); ap.add_argument('--valid_houses', type=int, default=4)
    ap.add_argument('--seed', type=int, default=171)
    ap.add_argument('--valid', default='fixed', help="'fixed' = VALID_HOUSES, 'draw' = the seeded draw, or a comma list of ids")
    ap.add_argument('--pairs', default='pairs', help='comma list of dirs under evaluation/mp3d (pairs = v1, pairs_div = diverse); '
                    'a name with a / is under evaluation/ (replica/pairs_div)')
    a = ap.parse_args()
    pdir = lambda d: f'{R}/evaluation/{d}' if '/' in d else f'{R}/evaluation/mp3d/{d}'
    files = sorted(f for d in a.pairs.split(',') for f in glob.glob(f'{pdir(d)}/*.npz'))
    hid = lambda f: os.path.basename(f)[:11]                          # MP3D house ids are 11 characters
    houses = sorted({hid(f) for f in files})
    rng = np.random.default_rng(a.seed)
    valid = set(rng.choice(houses, a.valid_houses, replace=False).tolist())   # always drawn: keeps the rng stream as in v143/v144
    if a.valid != 'draw':
        valid = set(VALID_HOUSES if a.valid == 'fixed' else a.valid.split(','))
    for split in ('train', 'valid'):
        items = []
        for f in files:
            if (hid(f) in valid) != (split == 'valid'):
                continue
            items += variants(np.load(f), a.k if split == 'train' else 1, rng)
        items = [items[i] for i in rng.permutation(len(items))]
        dst = f'{a.out}/{a.name}_{split}'
        if os.path.isdir(f'{dst}/packed_v1'):
            import shutil; shutil.rmtree(f'{dst}/packed_v1')
        write(items, dst)
        link = f'{SPN}/dataset/{a.name}_{split}'
        if not os.path.lexists(link):
            os.symlink(dst, link)
        print(f'{split}: {len(items)} pairs from {len({os.path.basename(f) for f in files if (hid(f) in valid) == (split == "valid")})} '
              f'maps; valid houses {sorted(valid)}', flush=True)


if __name__ == '__main__':
    main()
