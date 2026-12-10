#!/usr/bin/env python3
"""Show one benchmark pair's line maps per MODALITY, each in its own Open3D window (2026-10-23).

    DISPLAY=:1 python research/viz/view_pair_modalities.py <pair.npz> --show query|reference|overlay [--raw lines.npz]

The pair npz is the KITTI-npz layout (q1,q2 query segments in the query's own frame; r1,r2 reference segments;
s_gt,R_gt,t_gt with x_ref = s R x_q + t).  The query is mapped into the reference frame with the GT Sim(3), so all
windows share one coordinate frame.  Colours: query (camera line map) orange, reference blue.
--raw replaces the capped query with the full camera map (e.g. test_data/spires/sfm_v2/<walk>/lines_lsd.npz, same
frame as q1/q2).  Lines whose midpoint is outside the reference bounding box (padded by --pad of its size) are not
drawn: a handful of km-scale outliers otherwise make Open3D zoom out until the map is a blob.
Run one process per window (each blocks until its window is closed).
"""
import argparse

import numpy as np
import open3d as o3d

Q_RGB, R_RGB = [0.87, 0.52, 0.32], [0.30, 0.45, 0.69]


def lineset(A, B, rgb):
    ls = o3d.geometry.LineSet()
    ls.points = o3d.utility.Vector3dVector(np.vstack([A, B]))
    n = len(A)
    ls.lines = o3d.utility.Vector2iVector(np.c_[np.arange(n), np.arange(n) + n])
    ls.colors = o3d.utility.Vector3dVector(np.tile(rgb, (n, 1)))
    return ls


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pair")
    ap.add_argument("--show", default="overlay", choices=["query", "reference", "overlay"])
    ap.add_argument("--title", default="")
    ap.add_argument("--raw", default="")
    ap.add_argument("--pad", type=float, default=0.2)
    a = ap.parse_args()
    g = np.load(a.pair)
    s, R, t = float(g["s_gt"]), np.asarray(g["R_gt"]), np.asarray(g["t_gt"]).reshape(3)
    q1, q2 = (g["q1"], g["q2"]) if not a.raw else np.split(np.load(a.raw)["lines"].reshape(-1, 6), 2, axis=1)
    qa, qb = s * q1 @ R.T + t, s * q2 @ R.T + t
    lo, hi = np.minimum(g["r1"], g["r2"]).min(0), np.maximum(g["r1"], g["r2"]).max(0)
    lo, hi = lo - a.pad * (hi - lo), hi + a.pad * (hi - lo)
    mid = (qa + qb) / 2
    keep = np.all((mid >= lo) & (mid <= hi), axis=1)
    print(f"query: {keep.sum()} of {len(qa)} lines inside the reference box", flush=True)
    qa, qb = qa[keep], qb[keep]
    geoms = []
    if a.show in ("query", "overlay"):
        geoms.append(lineset(qa, qb, Q_RGB))
    if a.show in ("reference", "overlay"):
        geoms.append(lineset(g["r1"], g["r2"], R_RGB))
    n = {"query": len(qa), "reference": len(g["r1"]), "overlay": len(qa) + len(g["r1"])}[a.show]
    title = a.title or f"{a.show}: {n} lines"
    o3d.visualization.draw_geometries(geoms, window_name=title, width=1100, height=800)


if __name__ == "__main__":
    main()
