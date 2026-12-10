#!/usr/bin/env python3
"""DIVERSE rendered walks through Matterport3D houses (Ruey 2026-11-29: "since we're rendering from mesh maybe a more diverse set that
include our distribution range can help"; v143 on the narrow v1 set peaked after ONE epoch and then overfit its ~1.8k pairs).

Same houses / textures / free-space grid / path planner as render_walks.py (v1); every factor drawn per walk over a FULL range
(not calibrated to the cells):
  camera   resolution 960x720 (.5) / 640x480 (.3) / 1280x720 (.2); horizontal FOV U(50, 95) deg; principal point +-1%; fps 10/15/30
           (.25/.5/.25)
  motion   INDOOR hand-held only (Ruey 2026-11-29 "focus on indoor now"): walk (.4, v1: 0.35-0.6 m/s, pan 20-50 deg) / scan (.3:
           0.15-0.35 m/s, pan 60-120 deg) / fast (.2: 0.6-1.2 m/s, pan 20-60 deg at 3-6 s, 2-4 deg hand shake) / forward (.1: 0.5-0.9
           m/s, pan <= 10 deg, level pitch); (an object-centric orbit mode is in the code but not drawn); base pitch U(-35, 10) deg (forward:
           U(-10, 5)), height U(0.9, 1.9) m
  duration log-uniform 8-150 s (small maps too), <= 3000 frames
  image    texture cap 512 / 1024 px; Gaussian blur sigma U(0, 2); linear motion blur (p .3, 3-12 px); gain U(0.7, 1.3), offset
           U(-20, 20), gamma U(0.7, 1.4); noise sigma U(0.5, 6); JPEG q U(60, 95)
  SLAM     config stock (.5) / easyinit (.25) / lowtex (.25) of the ScanNet++ pipeline, with this walk's camera -> <seq>/slam.yaml
Writes <out>/<house>_d<k>/{rgb/, rgb.txt, depth.txt, gt_tum.txt, K.txt, slam.yaml, walk.json}.
    python render_diverse.py --houses 17DRP5sb8fy --walks 4 --out ~/mp3d_seq [--only_walk k]
"""
import argparse, json, os, sys, zlib
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import render_walks as RW

R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BASE_CFG = f"{R}/evaluation/mp3d/splp_mp3d.yaml"
VARIANT = {"stock": {}, "easyinit": {"Feature.max_num_keypoints": "3000", "Feature.ini_fast_threshold": "10",
                                     "Feature.min_fast_threshold": "4", "Initializer.num_min_triangulated_pts": "30",
                                     "Initializer.parallax_deg_threshold": "0.5", "Initializer.num_ransac_iterations": "200"},
           "lowtex": {"Feature.max_num_keypoints": "3000", "Feature.ini_fast_threshold": "10", "Feature.min_fast_threshold": "4"}}


def draw_regime(rng):
    res = [(960, 720), (640, 480), (1280, 720)][rng.choice(3, p=[.5, .3, .2])]
    hfov = np.deg2rad(rng.uniform(50, 95)); f = res[0] / 2 / np.tan(hfov / 2)
    cam = dict(W=res[0], H=res[1], F=float(f), CX=float(res[0] / 2 * (1 + rng.uniform(-.01, .01))),
               CY=float(res[1] / 2 * (1 + rng.uniform(-.01, .01))), FPS=float([10, 15, 30][rng.choice(3, p=[.25, .5, .25])]))
    mode = ["walk", "scan", "fast", "forward"][rng.choice(4, p=[.4, .3, .2, .1])]   # indoor only (Ruey 2026-11-29); orbit kept in code, unused
    dur = float(np.exp(rng.uniform(np.log(8), np.log(150))))
    img = dict(tex=int(rng.choice([512, 1024])), blur=float(rng.uniform(0, 2)), mblur=float(rng.uniform(3, 12)) if rng.random() < .3 else 0.0,
               mdir=float(rng.uniform(0, np.pi)), gain=float(rng.uniform(.7, 1.3)), off=float(rng.uniform(-20, 20)),
               gamma=float(rng.uniform(.7, 1.4)), noise=float(rng.uniform(.5, 6)), jpeg=int(rng.integers(60, 96)))
    slam = ["stock", "easyinit", "lowtex"][rng.choice(3, p=[.5, .25, .25])]
    return cam, mode, dur, img, slam


def motion_params(mode, rng):
    if mode == "scan":
        return dict(speed=rng.uniform(.15, .35), amp=rng.uniform(60, 120), per=rng.uniform(8, 16), shake=0.0)
    if mode == "fast":
        return dict(speed=rng.uniform(.6, 1.2), amp=rng.uniform(20, 60), per=rng.uniform(3, 6), shake=rng.uniform(2, 4))
    if mode == "forward":
        return dict(speed=rng.uniform(.5, .9), amp=rng.uniform(0, 10), per=rng.uniform(6, 12), shake=0.0)
    return dict(speed=rng.uniform(.35, .6), amp=rng.uniform(20, 50), per=rng.uniform(6, 12), shake=0.0)


def path_xy(g, lo, rng, dur, speed, fps):
    """v1 make_walk at a given speed / fps."""
    cells = np.argwhere(g); cur = cells[rng.integers(len(cells))]; pts = [cur]; need = dur * speed; length, tries = 0.0, 0
    while length < need and tries < 200:
        tries += 1; nxt = cells[rng.integers(len(cells))]
        if np.hypot(*(nxt - cur)) * RW.CELL < 2.0:
            continue
        p = RW.grid_path(g, cur, nxt)
        if p is None:
            continue
        pts += list(p[1:]); length += np.sum(np.hypot(*np.diff(p, axis=0).T)) * RW.CELL; cur = nxt
    P = RW.smooth(lo + np.array(pts, float) * RW.CELL, 9)
    seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    n = int(dur * fps); s = np.minimum(np.arange(n) * speed / fps, seg[-1])
    return np.c_[np.interp(s, seg, P[:, 0]), np.interp(s, seg, P[:, 1])]


def frame(f):
    r = np.cross(f, [0, 0, 1]); r /= np.linalg.norm(r); u = np.cross(r, f)
    return np.c_[r, -u, f]                                            # OpenCV camera axes


def walk_poses(g, lo, zf, rng, mode, dur, fps, pitch_range=(-35, 10)):
    """pitch_range = base pitch range (deg) for non-forward modes; the default is the indoor set's (UrbanVerse passes a level range)."""
    from scipy.ndimage import gaussian_filter1d
    n = int(dur * fps); t = np.arange(n) / fps
    h = rng.uniform(0.9, 1.9) + 0.02 * np.sin(2 * np.pi * t * 1.8)
    if mode == "orbit":
        cells = np.argwhere(g)
        for _ in range(40):
            c = lo + cells[rng.integers(len(cells))] * RW.CELL; rad = rng.uniform(0.8, 2.5)
            arc = np.deg2rad(rng.uniform(90, 360)); a0 = rng.uniform(0, 2 * np.pi)
            ang = a0 + np.sign(rng.uniform(-1, 1)) * arc * t / max(t[-1], 1e-6)
            xy = c + rad * np.c_[np.cos(ang), np.sin(ang)]
            ij = np.round((xy - lo) / RW.CELL).astype(int)
            ok = (ij[:, 0] >= 0) & (ij[:, 0] < g.shape[0]) & (ij[:, 1] >= 0) & (ij[:, 1] < g.shape[1])
            if ok.all() and g[ij[:, 0], ij[:, 1]].mean() > 0.95:
                tgt = np.r_[c, zf + rng.uniform(0.3, 1.5)]
                out = []
                for i in range(n):
                    p = np.r_[xy[i], zf + h[i]]; f = tgt - p; f /= np.linalg.norm(f)
                    out.append((frame(f), p))
                return out, dict(mode="orbit", radius=rad, arc_deg=float(np.rad2deg(arc)))
        mode = "walk"                                                 # no free circle: fall back
    mp = motion_params(mode, rng)
    xy = path_xy(g, lo, rng, dur, mp["speed"], fps)
    d = np.gradient(RW.smooth(xy, 31), axis=0); yaw = gaussian_filter1d(np.unwrap(np.arctan2(d[:, 1], d[:, 0])), 12)
    yaw = yaw + np.deg2rad(mp["amp"]) * np.sin(2 * np.pi * t / mp["per"] + rng.uniform(0, 6.28))
    pb = rng.uniform(-10, 5) if mode == "forward" else rng.uniform(*pitch_range)
    pitch = np.deg2rad(pb + (2 if mode == "forward" else 8) * np.sin(2 * np.pi * t / rng.uniform(5, 9)))
    if mp["shake"] > 0:
        yaw = yaw + np.deg2rad(mp["shake"]) * gaussian_filter1d(rng.normal(0, 1, n), 2) * 2
        pitch = pitch + np.deg2rad(mp["shake"]) * gaussian_filter1d(rng.normal(0, 1, n), 2) * 2
    out = []
    for i in range(n):
        f = np.array([np.cos(yaw[i]) * np.cos(pitch[i]), np.sin(yaw[i]) * np.cos(pitch[i]), np.sin(pitch[i])])
        out.append((frame(f), np.array([xy[i, 0], xy[i, 1], zf + h[i]])))
    return out, dict(mode=mode, **{k: float(v) for k, v in mp.items()})


def degrade(col, img, rng, cv2):
    im = col.astype(np.float32)
    if img["blur"] > 0.05:
        im = cv2.GaussianBlur(im, (0, 0), img["blur"])
    if img["mblur"] > 0:
        k = int(round(img["mblur"])) | 1; K = np.zeros((k, k), np.float32); c = k // 2
        dx, dy = np.cos(img["mdir"]), np.sin(img["mdir"])
        for s in np.linspace(-c, c, 2 * k):
            K[int(round(c + s * dy)), int(round(c + s * dx))] = 1
        im = cv2.filter2D(im, -1, K / K.sum())
    im = np.clip(im * img["gain"] + img["off"], 0, 255)
    im = 255 * (im / 255) ** img["gamma"]
    return np.clip(im + rng.normal(0, img["noise"], im.shape), 0, 255).astype(np.uint8)


def write_cfg(path, cam, slam):
    out = []
    for ln in open(BASE_CFG):
        k = ln.split(":")[0].strip()
        rep = {"Camera.fx": cam["F"], "Camera.fy": cam["F"], "Camera.cx": cam["CX"], "Camera.cy": cam["CY"], "Camera.fps": cam["FPS"],
               "Camera.cols": cam["W"], "Camera.rows": cam["H"]}
        if k in rep:
            v = rep[k]; ln = f"{k}: {v:.6f}\n" if isinstance(v, float) and k not in ("Camera.cols", "Camera.rows") else f"{k}: {int(v)}\n"
        elif k in VARIANT[slam]:
            ln = f"{k}: {VARIANT[slam][k]}\n"
        out.append(ln)
    have = {l.split(":")[0].strip() for l in out}
    out += [f"{k}: {v}\n" for k, v in VARIANT[slam].items() if k not in have]
    open(path, "w").write("".join(out))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--houses", required=True); ap.add_argument("--walks", type=int, default=4)
    ap.add_argument("--out", default=os.path.expanduser("~/mp3d_seq")); ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--only_walk", type=int, default=-1)
    a = ap.parse_args()
    import trimesh, pyrender, open3d as o3d, cv2
    for house in a.houses.split(","):
        ks = [k for k in range(a.walks) if a.only_walk < 0 or k == a.only_walk]
        regimes = {k: draw_regime(np.random.default_rng(zlib.crc32(f"div|{house}|{a.seed}|{k}".encode()))) for k in ks}
        m = trimesh.load(f"{RW.TEX}/{house}/{house}.glb", skip_materials=True).to_geometry()
        rs = o3d.t.geometry.RaycastingScene()
        rs.add_triangles(o3d.core.Tensor(np.asarray(m.vertices, np.float32)), o3d.core.Tensor(np.asarray(m.faces, np.uint32)))
        grids = []
        for lv in RW.levels(house):
            lo, g, zf = RW.free_grid(rs, lv); g = RW.largest_cc(g)
            if g.sum() * RW.CELL * RW.CELL > 6:
                grids.append((lo, g, float(np.median(zf[g]))))
        if not grids:
            print(house, "no free space", flush=True); continue
        ts = trimesh.load(f"{RW.TEX}/{house}/{house}.glb")
        scenes = {}
        for k in ks:
            cam, mode, dur, img, slam = regimes[k]
            rng = np.random.default_rng(zlib.crc32(f"divwalk|{house}|{a.seed}|{k}".encode()))
            seq = f"{a.out}/{house}_d{k}"
            if os.path.exists(f"{seq}/gt_tum.txt"):
                continue
            if img["tex"] not in scenes:
                RW.TEX_MAX = img["tex"]; scenes = {img["tex"]: RW.shared_scene(ts, pyrender)}   # one texture level in memory at a time
            sc = scenes[img["tex"]]
            areas = np.array([x[1].sum() for x in grids], float)
            lo, g, zf = grids[rng.choice(len(grids), p=areas / areas.sum())]
            dur = min(dur, 3000 / cam["FPS"])
            P, minfo = walk_poses(g, lo, zf, rng, mode, dur, cam["FPS"])
            camn = sc.add(pyrender.IntrinsicsCamera(cam["F"], cam["F"], cam["CX"], cam["CY"], znear=0.05, zfar=60))
            rend = pyrender.OffscreenRenderer(cam["W"], cam["H"])
            os.makedirs(f"{seq}/rgb", exist_ok=True); lr, lg = [], []
            for i, (Rcv, c) in enumerate(P):
                T = np.eye(4); T[:3, :3] = Rcv @ np.diag([1, -1, -1]); T[:3, 3] = c
                sc.set_pose(camn, T)
                col, _ = rend.render(sc, flags=pyrender.RenderFlags.FLAT)
                fn = f"rgb/frame_{i:06d}.jpg"
                cv2.imwrite(f"{seq}/{fn}", cv2.cvtColor(degrade(col, img, rng, cv2), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, img["jpeg"]])
                tt = 1000.0 + i / cam["FPS"]; q = RW.quat(Rcv)
                lr.append(f"{tt:.6f} {fn}")
                lg.append(f"{tt:.6f} {c[0]:.6f} {c[1]:.6f} {c[2]:.6f} {q[0]:.9f} {q[1]:.9f} {q[2]:.9f} {q[3]:.9f}")
            rend.delete(); sc.remove_node(camn)
            hdr = "# color images\n# timestamp filename\n#\n"
            open(f"{seq}/rgb.txt", "w").write(hdr + "\n".join(lr) + "\n"); open(f"{seq}/depth.txt", "w").write(hdr + "\n".join(lr) + "\n")
            open(f"{seq}/gt_tum.txt", "w").write("# timestamp tx ty tz qx qy qz qw\n" + "\n".join(lg) + "\n")
            np.savetxt(f"{seq}/K.txt", np.array([[cam["F"], 0, cam["CX"]], [0, cam["F"], cam["CY"]], [0, 0, 1]]))
            write_cfg(f"{seq}/slam.yaml", cam, slam)
            json.dump(dict(house=house, walk=k, dur=dur, n=len(lr), floor=zf, cam=cam, img=img, slam=slam, **minfo),
                      open(f"{seq}/walk.json", "w"))
            print(f"  {house}_d{k}: {minfo['mode']} {len(lr)} frames {dur:.0f} s {cam['W']}x{cam['H']} fov "
                  f"{np.rad2deg(2 * np.arctan(cam['W'] / 2 / cam['F'])):.0f} {cam['FPS']:.0f} fps {slam}", flush=True)


if __name__ == "__main__":
    main()
