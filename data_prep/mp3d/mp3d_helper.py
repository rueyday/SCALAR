#!/usr/bin/env python3
"""Second builder alongside a running mp3d_build.py (which walks houses in sorted order, walks ascending, and skips a walk once
pairs/done/<house>_w<k> exists). This one takes houses in REVERSE order and walks DESCENDING, and CLAIMS a walk by writing its done
marker BEFORE building it, so the main builder skips it. It leaves a house as soon as it meets the main builder (a done walk or a live
~/mp3d_seq/<house>_w<k> it did not create). Same per-walk recipe as mp3d_build.house_job (render -> SLAM -> pair -> cleanup).
    MP3D_CPUS=0-7,16,17 python mp3d_helper.py --procs 2
"""
import argparse, glob, json, os, shutil, sys, time
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mp3d_build as B


def helper_job(args):
    house, walks, seed = args
    import render_walks as RW
    L_all = np.load(f'{B.R}/evaluation/mp3d/ref/{house}__crease.npz')['lines'].astype(float)
    for k in reversed(range(walks)):
        seq, done = f'{B.SEQ}/{house}_w{k}', f'{B.OUT}/done/{house}_w{k}'
        if os.path.exists(done) or os.path.exists(seq):
            break                                                     # met the main builder (it goes ascending)
        open(done, 'w').close()                                       # claim
        time.sleep(3)
        if os.path.exists(seq):                                       # main started it in the race window: leave it to main
            break
        recs = []
        sys.argv = ['render_walks.py', '--houses', house, '--walks', str(k + 1), '--out', B.SEQ, '--seed', str(seed), '--dur', '40,150',
                    '--only_walk', str(k)]
        try:
            RW.main()
        except Exception as e:                                        # noqa: BLE001
            recs.append(dict(name=f'{house}_w{k}', status=f'render failed: {e!r}'[:200]))
        if os.path.exists(f'{seq}/gt_tum.txt'):
            floor = json.load(open(f'{seq}/walk.json'))['floor']
            B.do_walk(seq, L_all, floor, recs)
        shutil.rmtree(seq, ignore_errors=True)
        for d in glob.glob(f'{seq}_p*'):
            shutil.rmtree(d, ignore_errors=True)
        with open(f'{B.OUT}/funnel.jsonl', 'a') as f:
            for r in recs:
                f.write(json.dumps(dict(r, house=house, builder='helper')) + '\n')
        print(house, k, flush=True)
    return house


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--walks', type=int, default=24); ap.add_argument('--procs', type=int, default=2)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    hs = sorted(os.path.basename(p).split('__')[0] for p in glob.glob(f'{B.R}/evaluation/mp3d/ref/*__crease.npz'))[::-1]
    with Pool(a.procs, maxtasksperchild=1) as p:
        for h in p.imap_unordered(helper_job, [(h, a.walks, a.seed) for h in hs]):
            print('helper house done', h, flush=True)
    print('helper done', flush=True)
