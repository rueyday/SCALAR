"""Build a MIXED training split from existing packed splits -- no generation (2026-11-19, Ruey: "make a new good dataset";
evidence in evaluation/data_study/: the two-stage checkpoints v117 (fsp8 -> fsp11) and v124 (fsp13 -> fsp11) beat every
single-generator run, so this tests whether one run on the union does the same).

    python research/fullrange_sp/mix_splits.py --name synthetic_mix8_11_13 \
        --src synthetic_fsp8:100000 synthetic_fsp11:100000 synthetic_fsp13:100000 --split train --seed 141
    (same with --split valid and :1000 each)

Each source contributes a seeded uniform sample of its pairs (without replacement); the pairs are interleaved in a seeded
random order and written as packed_v1 (lib/dataloader.py format) to /mnt/crucial/scalar_datasets/<name>_<split>, with a
symlink in third_party/ScalePluckerNet/dataset/.  source.npz records (source id, index in the source) per pair.
Memory: arrays are copied pair-by-pair through memmaps (never loaded whole)."""
import argparse
import os

import numpy as np

SPN = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../third_party/ScalePluckerNet')
OUT = os.environ.get('MIX_OUT', '/mnt/crucial/scalar_datasets')   # MIX_OUT: another disk (fsp16 mix 2026-11-28: /mnt/crucial full)
VARS = {'matches': 1, 'plucker1': 0, 'plucker2': 0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True)
    ap.add_argument('--src', nargs='+', required=True, help='dataset:count')
    ap.add_argument('--split', choices=['train', 'valid'], required=True)
    ap.add_argument('--seed', type=int, default=141)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed + (0 if a.split == 'train' else 1))
    srcs, picks = [], []
    for sid, s in enumerate(a.src):
        name, n = s.split(':')
        pk = os.path.join(SPN, 'dataset', f'{name}_{a.split}', 'packed_v1')
        d = {v: (np.load(f'{pk}/{v}.npy', mmap_mode='r'), np.load(f'{pk}/{v}_off.npy')) for v in VARS}
        tot = len(d['matches'][1]) - 1
        idx = np.sort(rng.choice(tot, int(n), replace=False))
        srcs.append(d); picks += [(sid, int(i)) for i in idx]
        print(f'{name}_{a.split}: {n} of {tot}', flush=True)
    picks = [picks[i] for i in rng.permutation(len(picks))]
    dst = os.path.join(OUT, f'{a.name}_{a.split}')
    tmp = os.path.join(dst, 'packed_v1.tmp'); os.makedirs(tmp, exist_ok=True)
    for v, ax in VARS.items():
        lens = np.array([srcs[s][v][1][i + 1] - srcs[s][v][1][i] for s, i in picks], np.int64)
        off = np.r_[0, np.cumsum(lens)].astype(np.int64)
        ref = srcs[0][v][0]
        shape = (int(off[-1]), ref.shape[1]) if ax == 0 else (ref.shape[0], int(off[-1]))
        dts = {srcs[s][v][0].dtype for s in range(len(srcs))}
        assert len(dts) == 1, f'{v}: dtypes differ {dts}'
        out = np.lib.format.open_memmap(f'{tmp}/{v}.npy', mode='w+', dtype=ref.dtype, shape=shape)
        for k, (s, i) in enumerate(picks):
            cat, so = srcs[s][v]
            a0, b0 = int(so[i]), int(so[i + 1])
            if ax == 0:
                out[off[k]:off[k + 1]] = cat[a0:b0]
            else:
                out[:, off[k]:off[k + 1]] = cat[:, a0:b0]
            if k % 50000 == 0:
                print(f'  {v}: {k}/{len(picks)}', flush=True)
        out.flush(); del out
        np.save(f'{tmp}/{v}_off.npy', off)
    os.replace(tmp, os.path.join(dst, 'packed_v1'))
    np.savez(os.path.join(dst, 'source.npz'), src=np.array(a.src), pick=np.array(picks, np.int64))
    link = os.path.join(SPN, 'dataset', f'{a.name}_{a.split}')
    if not os.path.lexists(link):
        os.symlink(dst, link)
    print(f'wrote {len(picks)} pairs -> {dst}', flush=True)


if __name__ == '__main__':
    main()
