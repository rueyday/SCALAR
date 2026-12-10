#!/usr/bin/env python3
"""Qualitative look at Spires pairs: reference lines (grey), query lines placed by the GT Sim(3) (red), query lines
with a GT correspondence (green) and their reference partners (blue).

    python research/viz/spires_pairs_view.py png  --pairs test_data/spires/pairs_grid60 --out evaluation/spires_viz
    python research/viz/spires_pairs_view.py view --pairs test_data/spires/pairs_grid60   # Open3D, N/P next/prev,
                                                                                           # 1/2/3 toggle ref/query/GT
"""
import argparse, glob, json, os, sys
import numpy as np

R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def load(f):
    g = np.load(f)
    s, Rg, t = float(g['s_gt']), np.asarray(g['R_gt']), np.asarray(g['t_gt']).reshape(3)
    Q = np.c_[s * g['q1'] @ Rg.T + t, s * g['q2'] @ Rg.T + t]
    L = np.c_[g['r1'], g['r2']]
    return dict(Q=Q, L=L, qi=g['qi'], ri=g['ri'], name=os.path.basename(f)[:-4],
                cover=float(g['cover']) if 'cover' in g else None)


def pick(pairs_dir, ev=None, n=8):
    fs = sorted(glob.glob(f'{pairs_dir}/spires_submap/*.npz'))
    info = []
    for f in fs:
        g = np.load(f)
        info.append((f, len(g['qi']), float(g['cover']) if 'cover' in g else 1.0))
    ok = set()
    if ev and os.path.exists(ev):
        for k, e in json.load(open(ev))['models']['v116']['per_pair'].items():
            if e[0] < 5 and e[1] < 10:
                ok.add(k.split('|')[1])
    big = sorted([x for x in info if x[2] >= 0.5], key=lambda x: -x[1])
    sel = [big[0], big[1], big[len(big) // 2], big[-1]]                    # most GT, median, least (cover >= 50%)
    sel += [x for x in info if os.path.basename(x[0])[:-4] in ok][:2]      # v116 strict successes
    sel += [x for x in info if x[2] < 0.3][:2]                             # sliver pairs
    seen, out = set(), []
    for x in sel:
        if x[0] not in seen:
            seen.add(x[0]); out.append(x[0])
    return out[:n], ok


def segs(ax, S, i, j, **kw):
    from matplotlib.collections import LineCollection
    ax.add_collection(LineCollection(np.stack([S[:, [i, j]], S[:, [i + 3, j + 3]]], 1), **kw))


def cmd_png(a):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    os.makedirs(a.out, exist_ok=True)
    fs, ok = pick(a.pairs, a.eval)
    for f in fs:
        p = load(f)
        gq = np.unique(p['qi']); gr = np.unique(p['ri'])
        fig, axs = plt.subplots(1, 3, figsize=(24, 8.5))
        views = [(0, 1, 'top-down (x, y)'), (0, 2, 'side (x, z)'), (1, 2, 'side (y, z)')]
        for ax, (i, j, title) in zip(axs, views):
            segs(ax, p['L'], i, j, colors='0.6', linewidths=0.5)
            segs(ax, p['Q'], i, j, colors='tab:red', linewidths=0.6, alpha=0.7)
            if len(gq):
                segs(ax, p['L'][gr], i, j, colors='tab:blue', linewidths=1.6)
                segs(ax, p['Q'][gq], i, j, colors='tab:green', linewidths=1.6)
            A = np.r_[p['L'][:, [i, j]], p['L'][:, [i + 3, j + 3]]]
            lo, hi = np.percentile(A, 0.5, 0), np.percentile(A, 99.5, 0); pad = 0.05 * (hi - lo).max()
            ax.set_xlim(lo[0] - pad, hi[0] + pad); ax.set_ylim(lo[1] - pad, hi[1] + pad)
            ax.set_aspect('equal'); ax.set_title(title); ax.grid(alpha=0.2)
        tag = 'v116 strict OK' if p['name'] in ok else 'v116 fail'
        fig.suptitle(f"{p['name']}   ref {len(p['L'])} lines (grey) | query {len(p['Q'])} lines by GT (red) | "
                     f"GT corr {len(p['qi'])}: query {len(gq)} (green) -> ref {len(gr)} (blue) | cover "
                     f"{p['cover']:.2f} | {tag}", fontsize=12)
        fig.tight_layout(); fig.savefig(f"{a.out}/{p['name']}.png", dpi=110); plt.close(fig)
        print(f"{a.out}/{p['name']}.png")


def cmd_view(a):
    import open3d as o3d
    fs, ok = pick(a.pairs, a.eval)
    st = dict(i=0, show=[True, True, True])

    def ls(S, rgb):
        n = len(S); x = o3d.geometry.LineSet()
        x.points = o3d.utility.Vector3dVector(np.vstack([S[:, :3], S[:, 3:]]).astype(float))
        x.lines = o3d.utility.Vector2iVector(np.stack([np.arange(n), np.arange(n) + n], 1))
        x.colors = o3d.utility.Vector3dVector(np.tile(rgb, (n, 1)))
        return x

    vis = o3d.visualization.VisualizerWithKeyCallback()
    vis.create_window('Spires pair', 1600, 1000)

    def draw(reset=True):
        vis.clear_geometries()
        p = load(fs[st['i']]); gq = np.unique(p['qi']); gr = np.unique(p['ri'])
        print(f"[{st['i'] + 1}/{len(fs)}] {p['name']} ref {len(p['L'])} query {len(p['Q'])} GT {len(p['qi'])} "
              f"cover {p['cover']} {'v116 OK' if p['name'] in ok else 'v116 fail'}", flush=True)
        if st['show'][0]: vis.add_geometry(ls(p['L'], [0.55, 0.55, 0.55]), reset_bounding_box=reset)
        if st['show'][1]: vis.add_geometry(ls(p['Q'], [0.85, 0.15, 0.15]), reset_bounding_box=reset)
        if st['show'][2] and len(gq):
            vis.add_geometry(ls(p['Q'][gq], [0.1, 0.75, 0.1]), reset_bounding_box=reset)
            vis.add_geometry(ls(p['L'][gr], [0.1, 0.3, 0.95]), reset_bounding_box=reset)
        return False

    def step(d):
        def f(_):
            st['i'] = (st['i'] + d) % len(fs); return draw()
        return f

    def tog(k):
        def f(_):
            st['show'][k] = not st['show'][k]; return draw(False)
        return f

    for k, fn in ((ord('N'), step(1)), (262, step(1)), (ord('P'), step(-1)), (263, step(-1)),
                  (ord('1'), tog(0)), (ord('2'), tog(1)), (ord('3'), tog(2))):
        vis.register_key_callback(k, fn)
    vis.get_render_option().background_color = np.array([1, 1, 1])
    vis.get_render_option().line_width = 2.0
    draw(); vis.run(); vis.destroy_window()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['png', 'view'])
    ap.add_argument('--pairs', default=f'{R}/test_data/spires/pairs_grid60')
    ap.add_argument('--eval', default=f'{R}/evaluation/eval_spires_grid60.json')
    ap.add_argument('--out', default=f'{R}/evaluation/spires_viz')
    a = ap.parse_args()
    {'png': cmd_png, 'view': cmd_view}[a.cmd](a)


if __name__ == '__main__':
    main()
