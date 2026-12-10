#!/usr/bin/env python3
"""rgbd_linemap_bench.py -- RGB-D line-map methods vs the Structure-PLP-SLAM mono
map on N ScanNet++ scenes, scored against the Faro mesh / crease reference.

Runs the per-scene steps of research/studies/isdf_scannetpp.py and aggregates
`<scene>/score.json` into one table (medians over scenes) + a JSON.

    python research/studies/rgbd_linemap_bench.py --n 12 --steps prep,tsdf,crease,planes,depthlsd,score
    python research/studies/rgbd_linemap_bench.py --n 12 --steps isdf,score      # GPU pass, afterwards
    python research/studies/rgbd_linemap_bench.py --n 12 --steps table
"""
import argparse, glob, json, os, subprocess, sys, time
import numpy as np

R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TOOL = f'{R}/research/studies/isdf_scannetpp.py'
OUT = '/mnt/crucial/scannetpp_isdf'


def scenes(n):
    ok = []
    for p in sorted(glob.glob(f'{R}/evaluation/mono_maps/SPLP/scannetpp/*.db')):
        s = os.path.basename(p)[:-3]
        if all(os.path.exists(f) for f in (f'/mnt/crucial/scannetpp/data/{s}/iphone/depth.bin',
                                           f'/mnt/crucial/scannetpp/data/{s}/scans/mesh_aligned_0.05.ply',
                                           f'{R}/evaluation/lidar_maps_scannetpp/{s}__crease.npz',
                                           f'/mnt/crucial/scannetpp_seq/{s}/rgb.txt')):
            ok.append(s)
        if len(ok) >= n:
            break
    return ok


def run(args):
    t0 = time.time()
    r = subprocess.run([sys.executable, TOOL] + args, capture_output=True, text=True)
    tail = '\n'.join(l for l in (r.stdout + r.stderr).splitlines() if 'arning' not in l)[-600:]
    print(f'  [{time.time() - t0:5.0f}s] {" ".join(args)}\n{tail}', flush=True)
    return r.returncode == 0


def table(scs):
    rows = {}
    for s in scs:
        for var in ('', '_da3'):
            f = f'{OUT}/{s}{var}/score.json'
            if not os.path.exists(f):
                continue
            for nm, r in json.load(open(f))['rows'].items():
                if nm.startswith('Structure-PLP') and var:
                    continue                      # same SLAM map, already counted
                if r.get('n', 0) > 0:
                    rows.setdefault(('DA3 depth: ' if var else 'iPhone depth: ') * (not nm.startswith('Structure')) + nm, []).append(r)
    keys = ['n', 'medlen', 'on5', 'on10', 'prec', 'compl']
    print(f'\n{"map (median over scenes)":32s} {"#sc":>4s} ' + ' '.join(f'{k:>7s}' for k in keys))
    agg = {}
    for nm, rs in sorted(rows.items(), key=lambda kv: -np.median([r['on5'] for r in kv[1]])):
        agg[nm] = {k: float(np.median([r[k] for r in rs])) for k in keys}; agg[nm]['scenes'] = len(rs)
        print(f'{nm:32s} {len(rs):4d} ' + ' '.join(f'{agg[nm][k]:7.2f}' for k in keys))
    json.dump(agg, open(f'{R}/evaluation/rgbd_linemap_bench.json', 'w'), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=12)
    ap.add_argument('--steps', default='prep,tsdf,crease,planes,depthlsd,score')
    a = ap.parse_args()
    scs = scenes(a.n)
    steps = a.steps.split(',')
    print(f'{len(scs)} scenes: {scs}', flush=True)
    for s in scs:
        print(f'\n=== {s}', flush=True)
        d = f'{OUT}/{s}'
        if 'prep' in steps:
            run(['prep', '--scene', s])
        if 'tsdf' in steps and not os.path.exists(f'{d}/tsdf_mesh.ply'):
            run(['tsdf', '--scene', s])
        if 'crease' in steps and not os.path.exists(f'{d}/tsdf_lines.npz'):
            run(['lines', '--scene', s, '--tag', 'tsdf'])
        if 'planes' in steps and not os.path.exists(f'{d}/tsdf_planes_lines.npz'):
            run(['planes', '--scene', s, '--tag', 'tsdf'])
        if 'depthlsd' in steps and not os.path.exists(f'{d}/normal_lsd_lines.npz'):
            run(['depthlsd', '--scene', s])
        if 'isdf' in steps and not os.path.exists(f'{d}/isdf_lines.npz'):
            if not os.path.exists(f'{d}/isdf_mesh.ply'):
                run(['run', '--scene', s])
            run(['lines', '--scene', s, '--tag', 'isdf'])
        if 'score' in steps:
            run(['score', '--scene', s])
    table(scs)


if __name__ == '__main__':
    main()
