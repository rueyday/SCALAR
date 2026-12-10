#!/usr/bin/env python3
"""Render hand-held camera walks through Matterport3D houses for real mono SLAM (Ruey 2026-11-28: "check the render idea for
indoor ... prepare the dataset for this idea and launch the training"; the parametric generators never matched SLAM maps at the
encoder input, so the QUERY maps here are genuine Structure-PLP-SLAM maps of rendered video).

Per house (textured GLB from unbasis_glb.py; levels from the .house file):
  free-space grid per level (0.2 m cells; open3d raycasting: floor below at the level height, >= 0.6 m headroom, horizontal
  clearance >= 0.35 m at 0.5 / 1.4 m), largest connected component;
  a walk = chain of shortest grid paths between random free cells (each leg >= 2 m), smoothed, walked at U(0.35, 0.6) m/s;
  the camera looks along the path with a slow pan (+-U(20, 50) deg) and pitch U(-25, -5) deg +- 8, height U(1.2, 1.6) m with
  bobbing; duration U(DUR) s at 15 fps; ScanNet++ iPhone intrinsics (960x720, f 712.8).
  Frames: flat-shaded texture (MP3D textures carry the real lighting), Gaussian blur sigma U(0.3, 1.0), noise sigma 2, JPEG q 90.
Writes <out>/<house>_w<k>/{rgb/*.jpg, rgb.txt, depth.txt, gt_tum.txt (camera-to-world, OpenCV camera axes), K.txt, walk.json}.
    python render_walks.py --houses 17DRP5sb8fy --walks 4 --out ~/mp3d_seq
"""
import argparse, json, os, sys, zlib
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
import numpy as np

TEX = os.path.expanduser("~/mp3d_tex")
SRC = "/mnt/crucial/mp3d_download/scene_root/mp3d"
W, H, F, CX, CY, FPS = 960, 720, 712.8474, 478.289275, 362.4166, 15.0
CELL = 0.2
TEX_MAX = int(os.environ.get("MP3D_TEX_MAX", "1024"))


def levels(house):
    out = []
    for ln in open(f"{SRC}/{house}/{house}.house"):
        t = ln.split()
        if t and t[0] == "L":
            out.append(dict(z=float(t[6]), lo=np.array(t[7:10], float), hi=np.array(t[10:13], float)))
    return out


def free_grid(scene, lv, clear=0.35):
    """-> (origin xy, bool grid (nx, ny), floor z grid).  clear = horizontal clearance (m) at 0.5 / 1.4 m height."""
    import open3d as o3d
    lo, hi = lv["lo"][:2] - 0.5, lv["hi"][:2] + 0.5
    xs = np.arange(lo[0], hi[0], CELL); ys = np.arange(lo[1], hi[1], CELL)
    X, Y = np.meshgrid(xs, ys, indexing="ij"); n = X.size
    z0 = lv["z"] + 1.0
    P = np.c_[X.ravel(), Y.ravel(), np.full(n, z0)].astype(np.float32)
    def cast(o, d):
        r = np.c_[o, np.broadcast_to(d, o.shape)].astype(np.float32)
        return scene.cast_rays(o3d.core.Tensor(r))["t_hit"].numpy()
    down, up = cast(P, [0, 0, -1]), cast(P, [0, 0, 1])
    ok = (down > 0.8) & (down < 1.25) & (up > 0.6) & np.isfinite(down)
    for h in (0.5, 1.4):
        Q = P.copy(); Q[:, 2] = lv["z"] + h
        for a in np.linspace(0, 2 * np.pi, 16, endpoint=False):
            ok &= cast(Q, [np.cos(a), np.sin(a), 0]) > clear
    return lo, ok.reshape(X.shape), (z0 - down).reshape(X.shape)


def largest_cc(g):
    from scipy import ndimage
    lab, n = ndimage.label(g)
    if n == 0:
        return g & False
    k = np.argmax(np.bincount(lab.ravel())[1:]) + 1
    return lab == k


def grid_path(g, a, b):
    """8-connected Dijkstra on the free grid; -> list of cells or None."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra
    idx = -np.ones(g.shape, int); cells = np.argwhere(g); idx[g] = np.arange(len(cells))
    rows, cols, w = [], [], []
    for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1)):
        A = cells; B = cells + [dx, dy]
        k = (B[:, 0] >= 0) & (B[:, 0] < g.shape[0]) & (B[:, 1] >= 0) & (B[:, 1] < g.shape[1])
        A, B = A[k], B[k]; k = g[B[:, 0], B[:, 1]]; A, B = A[k], B[k]
        rows += [idx[A[:, 0], A[:, 1]]]; cols += [idx[B[:, 0], B[:, 1]]]; w += [np.full(len(A), np.hypot(dx, dy))]
    r, c, w = np.concatenate(rows), np.concatenate(cols), np.concatenate(w)
    G = csr_matrix((np.r_[w, w], (np.r_[r, c], np.r_[c, r])), shape=(len(cells),) * 2)
    _, pred = dijkstra(G, indices=idx[tuple(a)], return_predecessors=True)
    j = idx[tuple(b)]
    if pred[j] < 0:
        return None
    out = [j]
    while out[-1] != idx[tuple(a)]:
        out.append(pred[out[-1]])
    return cells[out[::-1]]


def smooth(P, k=7):
    from scipy.ndimage import uniform_filter1d
    return uniform_filter1d(P, k, axis=0, mode="nearest") if len(P) > k else P


def make_walk(g, lo, rng, dur):
    cells = np.argwhere(g)
    cur = cells[rng.integers(len(cells))]; pts = [cur]
    speed = rng.uniform(0.35, 0.6); need = dur * speed
    length, tries = 0.0, 0
    while length < need and tries < 200:
        tries += 1
        nxt = cells[rng.integers(len(cells))]
        if np.hypot(*(nxt - cur)) * CELL < 2.0:
            continue
        p = grid_path(g, cur, nxt)
        if p is None:
            continue
        pts += list(p[1:]); length += np.sum(np.hypot(*np.diff(p, axis=0).T)) * CELL; cur = nxt
    P = smooth(lo + np.array(pts, float) * CELL, 9)
    seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    n = int(dur * FPS); s = np.minimum(np.arange(n) * speed / FPS, seg[-1])
    xy = np.c_[np.interp(s, seg, P[:, 0]), np.interp(s, seg, P[:, 1])]
    return xy, speed


def poses(xy, zf, rng):
    n = len(xy); t = np.arange(n) / FPS
    d = np.gradient(smooth(xy, 31), axis=0); yaw = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
    from scipy.ndimage import gaussian_filter1d
    yaw = gaussian_filter1d(yaw, 12)
    amp, per = np.deg2rad(rng.uniform(20, 50)), rng.uniform(6, 12)
    yaw = yaw + amp * np.sin(2 * np.pi * t / per + rng.uniform(0, 6.28))
    pitch = np.deg2rad(rng.uniform(-25, -5) + 8 * np.sin(2 * np.pi * t / rng.uniform(5, 9)))
    h = rng.uniform(1.2, 1.6) + 0.02 * np.sin(2 * np.pi * t * 1.8)
    out = []
    for i in range(n):
        f = np.array([np.cos(yaw[i]) * np.cos(pitch[i]), np.sin(yaw[i]) * np.cos(pitch[i]), np.sin(pitch[i])])
        r = np.cross(f, [0, 0, 1]); r /= np.linalg.norm(r); u = np.cross(r, f)
        Rcv = np.c_[r, -u, f]                                    # OpenCV camera: x right, y down, z forward
        out.append((Rcv, np.array([xy[i, 0], xy[i, 1], zf + h[i]])))
    return out


def shared_scene(ts, pyrender):
    """pyrender scene with ONE texture/material per source image. Scene.from_trimesh_scene converts the material per geometry, and MP3D
    houses have up to ~500 geometries sharing ~25 2048^2 textures -> 13-16 GB per process (OOM with 4 houses in parallel)."""
    sc = pyrender.Scene(ambient_light=[1, 1, 1])
    cache = {}
    for node in ts.graph.nodes_geometry:
        T, gname = ts.graph[node]
        g = ts.geometry[gname]
        mat = getattr(g.visual, "material", None)
        img = getattr(mat, "baseColorTexture", None) if mat is not None else None
        key = id(img) if img is not None else None
        if key not in cache:
            if img is not None:
                im = img.convert("RGB")
                if max(im.size) > TEX_MAX:                                # 334 x 2048^2 textures in the largest house = ~10 GB
                    im = im.resize((min(im.size[0], TEX_MAX), min(im.size[1], TEX_MAX)), 1)   # 1 = LANCZOS
                tex = pyrender.Texture(source=np.asarray(im), source_channels="RGB")
                cache[key] = pyrender.MetallicRoughnessMaterial(baseColorTexture=tex, metallicFactor=0.0, roughnessFactor=1.0)
            else:
                cache[key] = pyrender.MetallicRoughnessMaterial(baseColorFactor=[0.7, 0.7, 0.7, 1.0])
        uv = getattr(g.visual, "uv", None)
        prim = pyrender.Primitive(positions=g.vertices.astype(np.float32), indices=g.faces.astype(np.uint32),
                                  texcoord_0=None if uv is None else uv.astype(np.float32), material=cache[key])
        sc.add(pyrender.Mesh([prim]), pose=T)
    return sc


def quat(Rm):
    from scipy.spatial.transform import Rotation
    return Rotation.from_matrix(Rm).as_quat()                  # x y z w


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--houses", required=True); ap.add_argument("--walks", type=int, default=4)
    ap.add_argument("--out", default=os.path.expanduser("~/mp3d_seq")); ap.add_argument("--dur", default="60,150")
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--only_walk", type=int, default=-1)
    a = ap.parse_args()
    import trimesh, pyrender, open3d as o3d, cv2
    d0, d1 = map(float, a.dur.split(","))
    for house in a.houses.split(","):
        ts = trimesh.load(f"{TEX}/{house}/{house}.glb")
        m = trimesh.load(f"{TEX}/{house}/{house}.glb", skip_materials=True).to_geometry()   # geometry only (a textured to_geometry builds a GB atlas)
        rs = o3d.t.geometry.RaycastingScene()
        rs.add_triangles(o3d.core.Tensor(np.asarray(m.vertices, np.float32)), o3d.core.Tensor(np.asarray(m.faces, np.uint32)))
        grids = []
        for lv in levels(house):
            lo, g, zf = free_grid(rs, lv); g = largest_cc(g)
            if g.sum() * CELL * CELL > 6:
                grids.append((lo, g, float(np.median(zf[g]))))
        print(house, "levels with free space:", [round(float(x[1].sum() * CELL * CELL), 1) for x in grids], flush=True)
        if not grids:
            continue
        sc = shared_scene(ts, pyrender)
        cam = pyrender.IntrinsicsCamera(F, F, CX, CY, znear=0.05, zfar=60); cn = sc.add(cam)
        rend = pyrender.OffscreenRenderer(W, H)
        for k in range(a.walks):
            if a.only_walk >= 0 and k != a.only_walk:
                continue
            rng = np.random.default_rng(zlib.crc32(f"{house}|{a.seed}|{k}".encode()))
            seq = f"{a.out}/{house}_w{k}"
            if os.path.exists(f"{seq}/gt_tum.txt"):
                continue
            areas = np.array([x[1].sum() for x in grids], float)
            lo, g, zf = grids[rng.choice(len(grids), p=areas / areas.sum())]
            dur = rng.uniform(d0, d1)
            xy, speed = make_walk(g, lo, rng, dur)
            os.makedirs(f"{seq}/rgb", exist_ok=True)
            blur, lines_rgb, lines_gt = rng.uniform(0.3, 1.0), [], []
            t0 = 1000.0
            for i, (Rcv, c) in enumerate(poses(xy, zf, rng)):
                T = np.eye(4); T[:3, :3] = Rcv @ np.diag([1, -1, -1]); T[:3, 3] = c
                sc.set_pose(cn, T)
                col, _ = rend.render(sc, flags=pyrender.RenderFlags.FLAT)
                im = cv2.GaussianBlur(col.astype(np.float32), (0, 0), blur) + rng.normal(0, 2, col.shape)
                fn = f"rgb/frame_{i:06d}.jpg"
                cv2.imwrite(f"{seq}/{fn}", cv2.cvtColor(np.clip(im, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
                tt = t0 + i / FPS
                lines_rgb.append(f"{tt:.6f} {fn}"); q = quat(Rcv)
                lines_gt.append(f"{tt:.6f} {c[0]:.6f} {c[1]:.6f} {c[2]:.6f} {q[0]:.9f} {q[1]:.9f} {q[2]:.9f} {q[3]:.9f}")
            hdr = "# color images\n# timestamp filename\n#\n"
            open(f"{seq}/rgb.txt", "w").write(hdr + "\n".join(lines_rgb) + "\n")
            open(f"{seq}/depth.txt", "w").write(hdr + "\n".join(lines_rgb) + "\n")
            open(f"{seq}/gt_tum.txt", "w").write("# timestamp tx ty tz qx qy qz qw\n" + "\n".join(lines_gt) + "\n")
            np.savetxt(f"{seq}/K.txt", np.array([[F, 0, CX], [0, F, CY], [0, 0, 1]]))
            json.dump(dict(house=house, walk=k, dur=dur, speed=speed, blur=blur, n=len(lines_rgb), floor=zf), open(f"{seq}/walk.json", "w"))
            print(f"  {house}_w{k}: {len(lines_rgb)} frames, {dur:.0f} s, {speed:.2f} m/s", flush=True)
        rend.delete()


if __name__ == "__main__":
    main()
