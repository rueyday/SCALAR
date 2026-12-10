#!/usr/bin/env python3
"""UrbanVerse + CraftBench rendered-SLAM pairs (evaluation/urbanverse/pairs_div/*.npz) -> trainer dataset (packed_v1), reusing
data_prep/mp3d/pack_mp3d.py's variant draw and writer (plucker1 = REFERENCE, plucker2 = QUERY, matches = benchmark-rule GT).

Differences from pack_mp3d (prepared 2026-12-04 overnight, NOT run for training):
  * split by ROUTE, not by 11-char id: UrbanVerse 'Cousin' scenes of one route (uv443f86c01, ...c07, ...) are near-copies of the same street
    with different retrieved assets, so a per-id split would leak a route across train / valid.  route = scene name minus '_Cousin_NN';
    every CraftBench scene is its own route.
  * valid = whole held-out routes: a seeded draw of non-dominant routes, one per region first, until >= --valid_frac of the usable pairs,
    plus --valid_craft CraftBench scenes.
  * --cap: at most this many pairs (walks / pieces) per route in TRAIN (seeded subsample): Beijing walk 01 / Tangier drive 01 / Istanbul
    walk 04 alone hold a third of the usable pairs.
  * usable = funnel status ok and gt_corr >= MIN_GT (5), as pack_mp3d.
    python pack_urbanverse.py --dry_run                         # print the split, write nothing
    python pack_urbanverse.py --name synthetic_urbanverse --k 8  # write ~/scalar_datasets_local/<name>_{train,valid} + dataset/ symlinks
"""
import argparse, collections, json, os, sys
import numpy as np
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, f'{R}/data_prep/mp3d')
import pack_mp3d as PM   # noqa: E402

PAIRS = f'{R}/evaluation/urbanverse/pairs_div'


def route_of(scene):
    return scene if scene.startswith('CraftBench') else scene.rsplit('_Cousin', 1)[0]


def region_of(scene):
    return 'CraftBench' if scene.startswith('CraftBench') else '_'.join(scene.split('_')[:3])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', default='synthetic_urbanverse'); ap.add_argument('--k', type=int, default=8)
    ap.add_argument('--out', default=os.path.expanduser('~/scalar_datasets_local'))
    ap.add_argument('--cap', type=int, default=40); ap.add_argument('--valid_frac', type=float, default=0.10)
    ap.add_argument('--valid_craft', type=int, default=2); ap.add_argument('--seed', type=int, default=181)
    ap.add_argument('--dry_run', action='store_true')
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(f'{PAIRS}/funnel.jsonl') if l.strip()]
    use = [r for r in rows if r['status'] == 'ok' and r.get('gt_corr', 0) >= PM.MIN_GT and os.path.exists(f"{PAIRS}/{r['name']}.npz")]
    by_route = collections.defaultdict(list)
    for r in use:
        by_route[route_of(r['scene'])].append(r)
    rng = np.random.default_rng(a.seed)
    n_all = len(use)
    craft = sorted(k for k in by_route if k.startswith('CraftBench'))
    urban = sorted(k for k in by_route if not k.startswith('CraftBench'))
    big = sorted(urban, key=lambda k: -len(by_route[k]))[:3]                      # the dominant routes stay in train (capped)
    cand = [k for k in urban if k not in big]
    order = [cand[i] for i in rng.permutation(len(cand))]
    valid, seen_regions, n_valid = [], set(), 0
    for pass_ in (0, 1):                                                          # first one route per region, then any
        for k in order:
            if n_valid >= a.valid_frac * n_all or k in valid:
                continue
            if pass_ == 0 and region_of(k) in seen_regions:
                continue
            valid.append(k); seen_regions.add(region_of(k)); n_valid += len(by_route[k])
    valid += [craft[i] for i in rng.permutation(len(craft))[:a.valid_craft]]
    train_rows, capped = [], {}
    for k, rs in sorted(by_route.items()):
        if k in valid:
            continue
        if len(rs) > a.cap:
            capped[k] = len(rs); rs = [rs[i] for i in sorted(rng.choice(len(rs), a.cap, replace=False))]
        train_rows += rs
    valid_rows = [r for k in valid for r in by_route[k]]
    print(f'usable pairs {n_all} on {len(by_route)} routes ({len(urban)} UrbanVerse, {len(craft)} CraftBench)')
    print(f'VALID: {len(valid_rows)} pairs on {len(valid)} routes: ' + ', '.join(f'{k} ({len(by_route[k])})' for k in valid))
    print(f'TRAIN: {len(train_rows)} pairs on {len(by_route) - len(valid)} routes; capped at {a.cap}: ' +
          ', '.join(f'{k} {n}->{a.cap}' for k, n in capped.items()))
    reg = collections.Counter(region_of(r['scene']) for r in train_rows)
    print('train pairs by region: ' + ', '.join(f'{k.split("_")[-1]} {c}' for k, c in reg.most_common()))
    if a.dry_run:
        return
    for split, rs in (('train', train_rows), ('valid', valid_rows)):
        items = []
        for r in rs:
            items += PM.variants(np.load(f"{PAIRS}/{r['name']}.npz"), a.k if split == 'train' else 1, rng)
        items = [items[i] for i in rng.permutation(len(items))]
        dst = f'{a.out}/{a.name}_{split}'
        if os.path.isdir(f'{dst}/packed_v1'):
            import shutil; shutil.rmtree(f'{dst}/packed_v1')
        PM.write(items, dst)
        link = f'{PM.SPN}/dataset/{a.name}_{split}'
        if not os.path.lexists(link):
            os.symlink(dst, link)
        print(f'{split}: {len(items)} training pairs (variants) -> {dst}', flush=True)


if __name__ == '__main__':
    main()
