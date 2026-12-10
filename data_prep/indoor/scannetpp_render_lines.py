"""LiDAR-only image-driven 3D reference line extraction for ScanNet++.

Render the laser mesh from (subsampled) DSLR poses with open3d RaycastingScene (CPU),
detect 2D segments with DeepLSD on a shaded+outline render, lift each segment with the
rendered depth (RANSAC 3D line fit, LIMAP-style "fit"), then fuse across views
(LIMAP-style "merge": direction / perpendicular-distance / overlap clustering).
No real images are read. Writes <out>/<scene>.npz with lines (N,6) float32, sec.

    python data_prep/indoor/scannetpp_render_lines.py --views virtual --n_views N --scenes <list.txt> --out <dir>

--views virtual = capture-independent cameras from the mesh alone (the candidate ScanNet++ reference, 2026-11-05);
--views dslr renders at the DSLR capture poses (study arm only: it inherits the capture's viewpoint bias, +1 pt query
coverage over virtual on the 158-scene study). Written by a subagent 2026-11-04 (originally ~/linetools/render_lines);
study numbers in memory project_reference_extraction_v2 / evaluation/scannetpp_ref_study/.
"""
import os, sys, time, json, argparse
import numpy as np
import open3d as o3d
import torch
from scipy.spatial import cKDTree

DATA = '/mnt/crucial/scannetpp/data'
P = dict(
    n_views=120, W=640, H=427, hfov_deg=90.0,
    ransac_thr=0.02, ransac_iters=64, min_inlier_frac=0.7, min_samples=8,
    side_off_px=2.0, edge_off_px=3.0, max_hole_frac=0.5, crease_deg=25.0, min_edge_frac=0.5, min_len_view=0.15,
    merge_ang_deg=5.0, merge_perp=0.05, merge_gap=0.05, min_views=2,
    min_len_out=0.25, max_depth=12.0,
)


def read_poses(scene):
    out = []
    with open(f'{DATA}/{scene}/dslr/colmap/images.txt') as f:
        lines = [l for l in f if not l.startswith('#')]
    for l in lines[0::2]:
        s = l.split()
        if len(s) < 10:
            continue
        qw, qx, qy, qz, tx, ty, tz = map(float, s[1:8])
        R = o3d.geometry.get_rotation_matrix_from_quaternion([qw, qx, qy, qz])
        out.append((s[9], R, np.array([tx, ty, tz])))
    out.sort(key=lambda x: x[0])
    return out


def _centres(rs, lo, hi, rng, grid, clear, relaxed=False):
    xs, ys = np.arange(lo[0] + grid / 2, hi[0], grid), np.arange(lo[1] + grid / 2, hi[1], grid)
    X, Y = [a.ravel() for a in np.meshgrid(xs, ys)]
    def cast(o, d):
        r = np.concatenate([o, np.broadcast_to(d, o.shape)], 1).astype(np.float32)
        return rs.cast_rays(o3d.core.Tensor(r))['t_hit'].numpy()
    o = np.stack([X, Y, np.full_like(X, lo[2] - 0.1)], 1)
    fl = cast(o, np.array([0, 0, 1.0]))
    ok = np.isfinite(fl)
    C = o[ok] + np.c_[np.zeros((ok.sum(), 2)), fl[ok] + rng.uniform(0.8, 2.2, ok.sum())]
    if relaxed:                     # open scan without a ceiling: stay under the top of the scan instead
        top = hi[2] - 0.2
        C[:, 2] = np.where(C[:, 2] < top, C[:, 2], lo[2] - 0.1 + fl[ok] + rng.uniform(0.3, 1.0, ok.sum()))
    C = C[C[:, 2] < hi[2] - 0.2]
    if not len(C):
        return C
    dist = rs.compute_distance(o3d.core.Tensor(C.astype(np.float32))).numpy()
    up = cast(C, np.array([0, 0, 1.0]))
    hits = sum(cast(C, np.array([np.cos(a), np.sin(a), 0.0])) < 15 for a in np.arange(8) * np.pi / 4)
    if relaxed:
        return C[dist > clear]
    return C[(dist > clear) & np.isfinite(up) & (hits >= 6)]


def virtual_poses(rs, lo, hi, n_views, rng, yaws=6):
    """Capture-independent cameras from the mesh alone (z up): grid columns -> floor = first upward hit from below;
    centre at a random height 0.8-2.2 m above it; keep it if > 0.3 m from any surface, a ceiling/roof hit above and
    >= 6 of 8 horizontal rays hit within 15 m (enclosed). Grid 0.75 m, refined to 0.4 / 0.2 m (clearance 0.2 m) for
    small rooms. If no centre survives (3 open scans without a ceiling, 1.8-2.5 m tall), the grids are retried keeping
    only the clearance test, with heights capped under the top of the scan. Farthest-point pick n_views/yaws centres, `yaws` evenly spaced yaws (random offset) each, pitch
    U(-25, 10) deg. Returns [(name, R, t)] world->camera (COLMAP)."""
    k = max(1, int(np.ceil(n_views / yaws)))
    for relaxed in (False, True):
        for grid, clear in ((0.75, 0.3), (0.4, 0.3), (0.2, 0.2)):
            C = _centres(rs, lo, hi, rng, grid, clear, relaxed)
            if len(C) >= k:
                break
        if len(C):
            break
    if not len(C):
        return []
    k = min(len(C), k)
    pick = [int(rng.integers(len(C)))]; dmin = np.linalg.norm(C - C[pick[0]], axis=1)
    while len(pick) < k:
        pick.append(int(dmin.argmax())); dmin = np.minimum(dmin, np.linalg.norm(C - C[pick[-1]], axis=1))
    reps = int(np.ceil(n_views / (k * yaws)))      # few centres (tiny room): more yaw rings per centre
    out, upw = [], np.array([0, 0, 1.0])
    for ci in pick:
        for _ in range(reps):
            y0 = rng.uniform(0, 2 * np.pi)
            for j in range(yaws):
                yw, pt = y0 + 2 * np.pi * j / yaws, np.deg2rad(rng.uniform(-25, 10))
                f = np.array([np.cos(pt) * np.cos(yw), np.cos(pt) * np.sin(yw), np.sin(pt)])
                xc = np.cross(f, upw); xc /= np.linalg.norm(xc); yc = np.cross(f, xc)
                R = np.stack([xc, yc, f]); out.append((f"v{ci}_{j}", R, -R @ C[ci]))
    return out[:n_views]


def load_deeplsd(device):
    from deeplsd.models.deeplsd_inference import DeepLSD
    ck = '/home/rueyday/scale-aware-cross-modal-registration/weights/deeplsd_md.tar'
    sd = torch.load(ck, map_location='cpu', weights_only=False)
    net = DeepLSD(dict(detect_lines=True, line_detection_params=dict(
        merge=False, filtering=True, grad_thresh=3, grad_nfa=True)))
    net.load_state_dict(sd['model'], strict=False)
    net = net.eval().to(device)

    def f(g):
        with torch.no_grad():
            t = torch.tensor(g[None, None] / 255.0, dtype=torch.float32, device=device)
            return np.asarray(net({'image': t})['lines'][0], np.float32).reshape(-1, 4)
    return f


def render(rs, R, t, W, H, fx):
    cx, cy = (W - 1) / 2, (H - 1) / 2
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    dc = np.stack([(u - cx) / fx, (v - cy) / fx, np.ones_like(u, float)], -1)  # z=1 rays
    C = -R.T @ t
    dw = dc @ R  # (R^T d)
    rays = np.concatenate([np.broadcast_to(C, dw.shape), dw], -1).astype(np.float32)
    ans = rs.cast_rays(o3d.core.Tensor(rays))
    z = ans['t_hit'].numpy()  # z-depth since ray dir has camera z = 1
    n = ans['primitive_normals'].numpy()
    valid = np.isfinite(z)
    z = np.where(valid, z, 0)
    X = C + dw * z[..., None]
    vdir = dw / np.linalg.norm(dw, axis=-1, keepdims=True)
    head = np.abs((n * vdir).sum(-1))
    L1 = np.array([0.3, 0.5, 0.81]); L1 /= np.linalg.norm(L1)
    L2 = np.array([-0.6, 0.2, 0.77]); L2 /= np.linalg.norm(L2)
    sh = 0.45 * head + 0.3 * np.abs(n @ L1) + 0.25 * np.abs(n @ L2)
    g = np.clip(20 + 235 * (sh - 0.25) / 0.75, 0, 255)
    # outline: depth discontinuities (relative jump) drawn dark
    zz = np.where(valid, z, 1e3)
    jump = np.zeros_like(z, bool)
    for a, b in ((zz[:, 1:], zz[:, :-1]), (zz[1:], zz[:-1])):
        j = np.abs(a - b) > 0.04 * np.minimum(a, b) + 0.03
        if a.shape[1] != W:
            jump[:, 1:] |= j; jump[:, :-1] |= j
        else:
            jump[1:] |= j; jump[:-1] |= j
    g[jump] = 10
    g[~valid] = 0
    return g.astype(np.uint8), X, valid, z, C, n


def fit_line(pts, thr, iters, rng):
    n = len(pts)
    best = None
    for _ in range(iters):
        i, j = rng.choice(n, 2, replace=False)
        d = pts[j] - pts[i]
        L = np.linalg.norm(d)
        if L < 1e-4:
            continue
        d /= L
        r = pts - pts[i]
        res = np.linalg.norm(r - np.outer(r @ d, d), axis=1)
        inl = res < thr
        if best is None or inl.sum() > best.sum():
            best = inl
    if best is None or best.sum() < 2:
        return None
    q = pts[best]
    c = q.mean(0)
    _, _, vt = np.linalg.svd(q - c, full_matrices=False)
    d = vt[0]
    r = pts - c
    res = np.linalg.norm(r - np.outer(r @ d, d), axis=1)
    inl = res < thr
    return c, d, inl


def lift(seg, X, valid, z, nm, rng):
    W, H = valid.shape[1], valid.shape[0]
    p0, p1 = seg[:2], seg[2:]
    L2d = np.linalg.norm(p1 - p0)
    if L2d < 5:
        return None
    ns = max(int(L2d), 8)
    s = np.linspace(0, 1, ns)
    pts2 = p0 + s[:, None] * (p1 - p0)
    nrm = np.array([-(p1 - p0)[1], (p1 - p0)[0]]) / L2d
    # geometric-edge test: the two sides (+-edge_off px) must differ by a depth jump or a crease
    sides = []
    for off in (P['edge_off_px'], -P['edge_off_px']):
        q = pts2 + off * nrm
        ui = np.clip(np.round(q[:, 0]).astype(int), 0, W - 1); vi = np.clip(np.round(q[:, 1]).astype(int), 0, H - 1)
        sides.append((valid[vi, ui], z[vi, ui], nm[vi, ui]))
    (va, za, na), (vb, zb, nb) = sides
    both = va & vb
    if 1 - both.mean() > P['max_hole_frac']:
        return None  # mesh hole / background boundary
    jump = np.abs(za - zb) > 0.04 * np.minimum(za, zb) + 0.03
    crease = np.abs((na * nb).sum(-1)) < np.cos(np.deg2rad(P['crease_deg']))
    if ((jump | crease) & both).sum() < P['min_edge_frac'] * ns:
        return None
    best = None
    for off in (0.0, P['side_off_px'], -P['side_off_px']):
        q = pts2 + off * nrm
        ui = np.round(q[:, 0]).astype(int); vi = np.round(q[:, 1]).astype(int)
        ok = (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
        ui, vi = ui[ok], vi[ok]
        ok2 = valid[vi, ui] & (z[vi, ui] < P['max_depth'])
        P3 = X[vi[ok2], ui[ok2]]
        if len(P3) < P['min_samples']:
            continue
        r = fit_line(P3, P['ransac_thr'], P['ransac_iters'], rng)
        if r is None:
            continue
        c, d, inl = r
        frac = inl.sum() / ns
        if frac < P['min_inlier_frac']:
            continue
        meanz = z[vi[ok2], ui[ok2]][inl].mean()
        key = -meanz  # occluding edges: the foreground side is the true 3D edge
        if best is None or key > best[0]:
            tt = (P3[inl] - c) @ d
            best = (key, c + tt.min() * d, c + tt.max() * d)
    if best is None:
        return None
    a, b = best[1], best[2]
    if np.linalg.norm(b - a) < P['min_len_view']:
        return None
    return np.concatenate([a, b])


def merge(segs, views):
    """Cluster 3D segments: angle < 5 deg, perp dist < 5 cm (both endpoints of each to the
    other's line), overlapping extent (gap < 5 cm). Union-find; representative = union
    extent along the length-weighted mean line. Keep clusters seen in >= min_views views."""
    A, B = segs[:, :3], segs[:, 3:]
    D = B - A
    Ls = np.linalg.norm(D, axis=1)
    U = D / Ls[:, None]
    # sample points every 5 cm for candidate search
    step = 0.05
    owner, pts = [], []
    for i in range(len(segs)):
        k = max(int(Ls[i] / step), 1) + 1
        s = np.linspace(0, 1, k)
        pts.append(A[i] + s[:, None] * D[i]); owner.append(np.full(k, i))
    pts = np.concatenate(pts); owner = np.concatenate(owner)
    tree = cKDTree(pts)
    rad = P['merge_perp'] + 0.5 * step
    # per-segment ball queries (memory-bounded; query_pairs explodes on edges seen by ~100 views)
    prs = []
    starts = np.searchsorted(owner, np.arange(len(segs) + 1))
    for b0 in range(0, len(segs), 256):
        b1 = min(b0 + 256, len(segs))
        nb = tree.query_ball_point(pts[starts[b0]:starts[b1]], rad)
        for i in range(b0, b1):
            js = nb[starts[i] - starts[b0]:starts[i + 1] - starts[b0]]
            js = np.unique(owner[np.concatenate([np.asarray(x, int) for x in js])])
            js = js[js > i]
            if len(js):
                prs.append(np.stack([np.full(len(js), i), js], 1))
        del nb
    pr = np.concatenate(prs) if prs else np.zeros((0, 2), int)
    cosmin = np.cos(np.deg2rad(P['merge_ang_deg']))
    parent = np.arange(len(segs))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    if len(pr):
        i, j = pr[:, 0], pr[:, 1]
        ok = np.abs((U[i] * U[j]).sum(1)) > cosmin

        def pdist(p, a, u):
            r = p - a
            return np.linalg.norm(r - (r * u).sum(1, keepdims=True) * u, axis=1)
        dmax = np.maximum.reduce([pdist(A[j], A[i], U[i]), pdist(B[j], A[i], U[i]),
                                  pdist(A[i], A[j], U[j]), pdist(B[i], A[j], U[j])])
        # perpendicular test only over the overlapping part: clip endpoints of j onto i's extent
        ok &= dmax < P['merge_perp'] * 2  # loose on full segments (endpoints far apart amplify angle)
        # strict: distance of j's points that project inside i's extent
        ti_a = ((A[j] - A[i]) * U[i]).sum(1); ti_b = ((B[j] - A[i]) * U[i]).sum(1)
        lo = np.maximum(np.minimum(ti_a, ti_b), 0); hi = np.minimum(np.maximum(ti_a, ti_b), Ls[i])
        ok &= (hi - lo) > -P['merge_gap']
        mid = A[i] + ((lo + hi) / 2)[:, None] * U[i]
        ok &= pdist(mid, A[j], U[j]) < P['merge_perp']
        for a, b in pr[ok]:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb
    roots = np.array([find(x) for x in range(len(segs))])
    out = []
    for r in np.unique(roots):
        idx = np.where(roots == r)[0]
        if len(np.unique(views[idx])) < P['min_views']:
            continue
        u0 = U[idx[np.argmax(Ls[idx])]]
        Us = U[idx] * np.sign(U[idx] @ u0)[:, None]
        w = Ls[idx]
        M = (Us * w[:, None]).T @ Us
        u = np.linalg.eigh(M)[1][:, -1]
        c = (((A[idx] + B[idx]) / 2) * w[:, None]).sum(0) / w.sum()
        tt = np.concatenate([(A[idx] - c) @ u, (B[idx] - c) @ u])
        a, b = c + tt.min() * u, c + tt.max() * u
        if np.linalg.norm(b - a) >= P['min_len_out']:
            out.append(np.concatenate([a, b]))
    return np.array(out, np.float32).reshape(-1, 6)


def do_scene(scene, det, out_dir, dbg=False, views="dslr"):
    t0 = time.time()
    tm = o3d.t.io.read_triangle_mesh(f'{DATA}/{scene}/scans/mesh_aligned_0.05.ply')
    V = tm.vertex.positions.to(o3d.core.float32)
    F = tm.triangle.indices.to(o3d.core.uint32)
    del tm
    lo, hi = V.numpy().min(0), V.numpy().max(0)
    rs = o3d.t.geometry.RaycastingScene()
    rs.add_triangles(V, F)
    n_tri = int(F.shape[0])
    del V, F
    if views == "virtual":
        poses = virtual_poses(rs, lo, hi, P['n_views'], np.random.default_rng(0))
        sel = np.arange(len(poses))
    else:
        poses = read_poses(scene)
        sel = np.linspace(0, len(poses) - 1, min(P['n_views'], len(poses))).round().astype(int)
    W, H = P['W'], P['H']
    fx = (W / 2) / np.tan(np.deg2rad(P['hfov_deg'] / 2))
    rng = np.random.default_rng(0)
    segs, views, n2d, inside, vfrac = [], [], 0, 0, []
    for vi, k in enumerate(sel):
        name, R, t = poses[k]
        g, X, valid, z, C, nm = render(rs, R, t, W, H, fx)
        inside += int(np.all(C > lo - 0.1) and np.all(C < hi + 0.1))
        vfrac.append(valid.mean())
        if dbg and vi < 3:
            import cv2
            cv2.imwrite(f'{dbg}/{scene}_{vi}.png', g)
        l2 = det(g)
        n2d += len(l2)
        for s in l2:
            r = lift(s.astype(np.float64), X, valid, z, nm, rng)
            if r is not None:
                segs.append(r); views.append(vi)
    segs = np.array(segs).reshape(-1, 6); views = np.array(views)
    lines = merge(segs, views) if len(segs) else np.zeros((0, 6), np.float32)
    sec = time.time() - t0
    np.savez(f'{out_dir}/{scene}.npz', lines=lines, sec=np.float64(sec))
    info = dict(scene=scene, n_tri=n_tri, n_poses=len(poses), n_views=len(sel), cams_inside_bbox=inside,
                valid_frac=float(np.mean(vfrac)), n2d=int(n2d), n3d_view=int(len(segs)),
                n_out=int(len(lines)), sec=round(sec, 1),
                med_len=float(np.median(np.linalg.norm(lines[:, 3:] - lines[:, :3], axis=1))) if len(lines) else 0)
    return info


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--scenes', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--dbg', default='')
    ap.add_argument('--views', default='dslr', choices=['dslr', 'virtual'])
    ap.add_argument('--n_views', type=int, default=P['n_views'])
    a = ap.parse_args()
    P['n_views'] = a.n_views
    torch.cuda.set_per_process_memory_fraction(0.15)
    os.makedirs(a.out, exist_ok=True)
    scenes = [s.strip() for s in open(a.scenes) if s.strip()]
    det = load_deeplsd('cuda')
    log = open(f'{a.out}/log.jsonl', 'a')
    for s in scenes:
        if os.path.exists(f'{a.out}/{s}.npz'):
            continue
        try:
            info = do_scene(s, det, a.out, a.dbg, a.views)
        except Exception as e:
            info = dict(scene=s, error=repr(e))
        print(json.dumps(info), flush=True)
        log.write(json.dumps(info) + '\n'); log.flush()
