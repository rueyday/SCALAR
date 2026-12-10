#!/usr/bin/env python3
"""Page through space registrations in one Open3D window: reference, query by OUR pose, query by GT (2026-11-06).

    python baselines/view_space_registration.py run  [--ckpt PATH] [--tag v114]     # matcher + shipped solver, seed 0
    DISPLAY=:1 python baselines/view_space_registration.py view [--tag v114] [--cell cad] [--kind flip] [--start PID]

`run` scores every usable space pair (cad, flash_same, flash_cross) the way baselines/eval_matchers_real.py does (raw lines,
cap 4000, solve_sim3 defaults) with ONE seed and caches poses + lines in evaluation/space_viz/<tag>.pkl.
Colours: reference grey-blue, query placed by our pose orange, query placed by GT green (x_ref = s R x_q + t).
Keys (the terminal prints the current pair):
    Right / N     next pair            Left / P    previous pair
    1 / 2 / 3     ours / GT / both     C           cycle cell: all, cad, flash_same, flash_cross
    K             cycle kind: all, success (rot<5 & scale<10%), flip (rot>170), collapse (scale err >= 90%),
                  other failure
    S             sort: as stored / worst rotation first
    R             reset the view
"""
import argparse
import os
import pickle
import sys

import numpy as np

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = f"{R}/evaluation/space_viz"
REF_RGB, OURS_RGB, GT_RGB = [0.55, 0.60, 0.68], [0.87, 0.52, 0.32], [0.16, 0.62, 0.44]
CELLS = ("all", "cad", "flash_same", "flash_cross")
KINDS = ("all", "success", "flip", "collapse", "other failure")


def cmd_run(a):
    sys.path.insert(0, f"{R}/third_party/ScalePluckerNet")
    os.environ.setdefault("GPU_MEM_FRAC", "0.15")
    import eval_matchers_real as E
    pairs = E._attach([p for p in E._load_pairs_cap4000() if p["cell"].startswith("space_")], "raw")
    fw = E.forward_all(a.ckpt, pairs)
    rows = []
    for p in pairs:
        q, r, sc, shp = fw[(p["cell"], p["pid"])]
        P = np.zeros(shp); P[r, q] = sc
        Rm, t, s = E.solve_sim3(*E.lines_of(p), P, seed=0)
        Rm, t, s = np.asarray(Rm, float), np.asarray(t, float).reshape(3), float(s)
        rows.append(dict(cell=p["cell"][6:], pid=p["pid"], M=p["M"].astype(np.float32), L=p["L"].astype(np.float32),
                         Rg=p["Rg"], s_gt=p["s"], t_gt=p["t"], R=Rm, t=t, s=s,
                         eR=E.rot_err(Rm, p["Rg"]), es=abs(s / p["s"] - 1) * 100))
    os.makedirs(OUT, exist_ok=True)
    pickle.dump(dict(ckpt=a.ckpt, rows=rows), open(f"{OUT}/{a.tag}.pkl", "wb"))
    for c in CELLS[1:]:
        A = [x for x in rows if x["cell"] == c]
        print(f"{c:12s} {len(A):4d} pairs  rot<5 {sum(x['eR'] < 5 for x in A):4d}  "
              f"strict {sum(kind(x) == 'success' for x in A):4d}  flip {sum(kind(x) == 'flip' for x in A):4d}")
    print("->", f"{OUT}/{a.tag}.pkl")


def kind(x):
    if x["eR"] < 5 and x["es"] < 10:
        return "success"
    if x["es"] >= 90:
        return "collapse"
    if x["eR"] > 170:
        return "flip"
    return "other failure"


def cmd_view(a):
    import open3d as o3d
    rows = pickle.load(open(f"{OUT}/{a.tag}.pkl", "rb"))["rows"]
    st = dict(cell=CELLS.index(a.cell), kind=KINDS.index(a.kind), show=3, sort=False, i=0, sel=[])

    def select():
        sel = [x for x in rows if (st["cell"] == 0 or x["cell"] == CELLS[st["cell"]])
               and (st["kind"] == 0 or kind(x) == KINDS[st["kind"]])]
        if st["sort"]:
            sel = sorted(sel, key=lambda x: -x["eR"])
        st["sel"] = sel
        st["i"] = min(st["i"], max(len(sel) - 1, 0))

    def lineset(S, rgb):
        ls = o3d.geometry.LineSet()
        ls.points = o3d.utility.Vector3dVector(np.vstack([S[:, :3], S[:, 3:]]).astype(float))
        n = len(S)
        ls.lines = o3d.utility.Vector2iVector(np.stack([np.arange(n), np.arange(n) + n], 1))
        ls.colors = o3d.utility.Vector3dVector(np.tile(rgb, (n, 1)))
        return ls

    def xf(M, Rm, t, s):
        return np.hstack([s * M[:, :3] @ Rm.T + t, s * M[:, 3:] @ Rm.T + t])

    vis = o3d.visualization.VisualizerWithKeyCallback()
    vis.create_window("space registration: grey = reference, orange = ours, green = GT", 1400, 1000)
    vis.get_render_option().background_color = np.ones(3)

    def draw(reset=True):
        vis.clear_geometries()
        sel = st["sel"]
        head = f"[cell {CELLS[st['cell']]} | kind {KINDS[st['kind']]} | {'worst first' if st['sort'] else 'stored order'}]"
        if not sel:
            print(head, "no pairs"); return
        x = sel[st["i"]]
        vis.add_geometry(lineset(x["L"], REF_RGB), reset_bounding_box=reset)
        if st["show"] in (1, 3):
            vis.add_geometry(lineset(xf(x["M"], x["R"], x["t"], x["s"]), OURS_RGB), reset_bounding_box=False)
        if st["show"] in (2, 3):
            vis.add_geometry(lineset(xf(x["M"], x["Rg"], x["t_gt"], x["s_gt"]), GT_RGB), reset_bounding_box=False)
        show = {1: "ours", 2: "GT", 3: "ours + GT"}[st["show"]]
        print(f"{head} {st['i'] + 1}/{len(sel)}  {x['cell']}  {x['pid']}  -> {kind(x)}: rot err {x['eR']:.1f} deg, "
              f"scale err {x['es']:.0f}%  (query {len(x['M'])}, ref {len(x['L'])} lines; showing {show})", flush=True)

    def step(d):
        def f(_):
            if st["sel"]:
                st["i"] = (st["i"] + d) % len(st["sel"])
            draw(); return False
        return f

    def setv(key, val=None, cycle=None):
        def f(_):
            st[key] = (st[key] + 1) % cycle if cycle else (not st[key] if val is None else val)
            if key in ("cell", "kind", "sort"):
                st["i"] = 0; select()
            draw(reset=key != "show"); return False
        return f

    for k, fn in ((262, step(1)), (ord("N"), step(1)), (263, step(-1)), (ord("P"), step(-1)),
                  (ord("1"), setv("show", 1)), (ord("2"), setv("show", 2)), (ord("3"), setv("show", 3)),
                  (ord("C"), setv("cell", cycle=len(CELLS))), (ord("K"), setv("kind", cycle=len(KINDS))),
                  (ord("S"), setv("sort")), (ord("R"), lambda _: (vis.reset_view_point(True), False)[1])):
        vis.register_key_callback(k, fn)
    select()
    if a.start:
        st["i"] = next((i for i, x in enumerate(st["sel"]) if x["pid"] == a.start), 0)
    print(__doc__.split("Keys")[1].split("\n", 1)[1])
    draw()
    vis.run()
    vis.destroy_window()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "view"])
    ap.add_argument("--ckpt", default=f"{R}/third_party/ScalePluckerNet/output/synthetic_fsp11/v124_fsp11_ft_f8/best_val_checkpoint.pth@" + os.path.expanduser("~/spn-f8/lib/model.py"))  # v124 (ordinal_f8) needs ~/spn-f8 since main switched to ordinal_r5q 2026-12-04; shipped since 2026-11-17 (v117 before; needs ~/spn-f4t)
    ap.add_argument("--tag", default="v114")
    ap.add_argument("--cell", default="all", choices=CELLS)
    ap.add_argument("--kind", default="all", choices=KINDS)
    ap.add_argument("--start", default="", help="pair id to open first")
    a = ap.parse_args()
    {"run": cmd_run, "view": cmd_view}[a.cmd](a)


if __name__ == "__main__":
    main()
