#!/usr/bin/env python3
"""ONE RENDER-BASED REFERENCE EXTRACTOR for every cell (2026-11-24, Ruey: "a consistent way of segmenting lines for query and
reference for the three cells with different parameters", "for now use 15%, see if there's a way to render line").

Recipe = the shipped ScanNet++ reference (data_prep/indoor/scannetpp_render_lines.py), generalised:
  surface --render--> depth + normals -> shaded image with depth-jump outlines -> DeepLSD (same detector, same weights)
  -> keep a 2D segment only on a depth jump or a crease -> RANSAC 3D line fit on the rendered depth -> cross-view
  union-find fusion (angle / perpendicular / gap) -> segments seen in >= min_views views and >= min_len.
Surfaces: MESH (open3d raycast: ScanNet++ laser mesh, space CAD) or POINTS (GPU z-buffer splatting of a point cloud,
normals from the rendered depth: space flash LiDAR clouds, Spires TLS).  Only the camera rig and thresholds differ per cell.

    python render_lines.py space_cad   --out DIR [--items m1,m2]     (one npz per CAD model)
    python render_lines.py space_flash --out DIR [--items m__A,...]   (one npz per flash map = model__pass)
"""
import argparse, json, os, sys, time
import numpy as np

R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path[:0] = [f'{R}/data_prep/indoor', f'{R}/data_prep/outdoor']

# per-cell parameters (defaults = scannetpp_render_lines.P; space = research/studies/space/cad_render_lines.py (deleted 2026-11-24))
CELL = {
    'space_cad':   dict(rig='sphere', surf='mesh', W=1024, H=1024, hfov=39.6, n_views=240, range=(15.0, 22.0),
                        jump_rel=0.01, jump_abs=0.03, bg_jump=True, merge_perp=0.05, merge_gap=0.05, min_len=0.25),
    'space_flash': dict(rig='sphere', surf='points', W=1024, H=1024, hfov=39.6, n_views=240, range=(15.0, 22.0),
                        jump_rel=0.01, jump_abs=0.05, bg_jump=True, merge_perp=0.05, merge_gap=0.05, min_len=0.25,
                        spacing=0.025, splat=2.5),
    # Spires TLS (2 cm cache -> 3 cm voxels, the pr6k32 detector's voxel): street-level virtual cameras on a GRID over the
    # site's 15 m reference corridors (the shipped corridor prior; no query pose is used), 1.6 m above the local ground,
    # 6 yaws x 10 deg up, 90 deg HFOV; sky (no return) counts as a jump so roof lines against the sky survive.
    'spires':      dict(rig='street', surf='points', W=1024, H=768, hfov=90.0, grid=6.0, corridor=15.0, eye=1.6,
                        yaws=6, pitch=10.0, max_depth=40.0, jump_rel=0.02, jump_abs=0.05, bg_jump=True,
                        merge_perp=0.05, merge_gap=0.10, min_len=0.4, spacing=0.03, splat=2.0),
}
CHUNK = 60          # views per child process (DeepLSD leaks host memory per call)


# ── surfaces ─────────────────────────────────────────────────────────────────
def rays(Rm, t, W, H, fx):
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    dc = np.stack([(u - (W - 1) / 2) / fx, (v - (H - 1) / 2) / fx, np.ones((H, W))], -1)   # camera z = 1
    return -Rm.T @ t, dc @ Rm                                                                # centre, world dirs


def render_mesh(rs, Rm, t, W, H, fx):
    import open3d as o3d
    C, dw = rays(Rm, t, W, H, fx)
    ans = rs.cast_rays(o3d.core.Tensor(np.concatenate([np.broadcast_to(C, dw.shape), dw], -1).astype(np.float32)))
    z, n = ans['t_hit'].numpy().astype(np.float64), ans['primitive_normals'].numpy().astype(np.float64)
    valid = np.isfinite(z)
    return np.where(valid, z, 0), n, valid, C, dw


def point_normals(P, spacing):
    """Per-point normals of a point cloud (open3d, radius 4 x spacing), unoriented."""
    import open3d as o3d
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P.astype(np.float64)))
    pc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=4 * spacing, max_nn=30))
    return np.asarray(pc.normals, np.float32)


def _fill_holes(zb, thr_rel, thr_abs, iters=2):
    """A pixel is OCCLUDED (a gap between splats showing a farther surface, or empty) when nearer surface lies in >= 3 of
    the 4 quadrants of its 7x7 window; it takes the farthest of those nearer quadrant minima. Edges have nearer
    surface on one side only, so they are kept."""
    import torch
    F = torch.nn.functional
    H, W = zb.shape
    for _ in range(iters):
        zi = torch.where(torch.isfinite(zb), zb, torch.full_like(zb, 1e9))
        qs = []
        for (t, b, l, r) in ((3, 0, 3, 0), (3, 0, 0, 3), (0, 3, 3, 0), (0, 3, 0, 3)):   # pad so a 4x4 window = one quadrant
            qs.append(-F.max_pool2d(-F.pad(zi[None, None], (l, r, t, b), value=1e9), 4, 1)[0, 0])
        Q = torch.stack(qs)                                                             # (4,H,W) quadrant minima
        near = Q < zi - (thr_rel * Q + thr_abs)
        occl = (near.sum(0) >= 3)
        fillv = torch.where(near, Q, torch.full_like(Q, -1.0)).max(0).values
        zb = torch.where(occl & (fillv > 0) & (fillv < 1e8), fillv, zb)
    return zb


def render_points(Pt, Nt, Rm, t, W, H, fx, spacing, splat, p, rmax=8):
    """GPU z-buffer splatting of points Pt (N,3) with normals Nt (N,3) (torch cuda). Disc radius = splat * spacing
    projected, 1..rmax px; occluded gaps filled (_fill_holes); normal of the nearest splat per pixel."""
    import torch
    dev = Pt.device
    Rt = torch.tensor(Rm, dtype=torch.float32, device=dev); tt = torch.tensor(t, dtype=torch.float32, device=dev)
    Xc = Pt @ Rt.T + tt
    z = Xc[:, 2]
    cx, cy = (W - 1) / 2, (H - 1) / 2
    u = fx * Xc[:, 0] / z.clamp_min(1e-6) + cx; v = fx * Xc[:, 1] / z.clamp_min(1e-6) + cy
    keep = (z > 0.3) & (z < p.get('max_depth', 1e9)) & (u > -rmax) & (u < W + rmax) & (v > -rmax) & (v < H + rmax)
    idx0 = torch.nonzero(keep)[:, 0]
    z, u, v = z[keep], u[keep].round().long(), v[keep].round().long()
    r = (splat * spacing * fx / z).ceil().clamp(1, rmax).long()
    # pack (depth, point index) into one int64 key so the amin also returns the winning point
    zq = (z * 1e4).long()                                                   # 0.1 mm depth quantum
    key = zq * (1 << 26) + torch.arange(len(z), device=dev)
    buf = torch.full((H * W,), torch.iinfo(torch.int64).max, device=dev, dtype=torch.long)
    for rr in range(1, rmax + 1):
        m = r == rr
        if not m.any():
            continue
        km, um, vm = key[m], u[m], v[m]
        for dy in range(-rr, rr + 1):
            for dx in range(-rr, rr + 1):
                if dx * dx + dy * dy > rr * rr + 0.5:
                    continue
                uu, vv = um + dx, vm + dy
                ok = (uu >= 0) & (uu < W) & (vv >= 0) & (vv < H)
                buf.scatter_reduce_(0, vv[ok] * W + uu[ok], km[ok], reduce='amin')
    hit = buf != torch.iinfo(torch.int64).max
    win = torch.where(hit, buf % (1 << 26), torch.zeros_like(buf))
    zb = torch.where(hit, (buf // (1 << 26)).float() / 1e4, torch.full_like(buf, float('inf'), dtype=torch.float32))
    nb = Nt[idx0[win]]
    zb = zb.view(H, W)
    zf = _fill_holes(zb, p['jump_rel'], p['jump_abs'])
    filled = (zf != zb) | (torch.isfinite(zf) & ~torch.isfinite(zb))
    zb = zf
    nb = nb.view(H, W, 3)
    # filled pixels: normal of the nearest valid unfilled neighbour (3x3 search, else keep)
    zb = zb.cpu().numpy().astype(np.float64); nb = nb.cpu().numpy().astype(np.float64); filled = filled.cpu().numpy()
    valid = np.isfinite(zb)
    if filled.any():
        import cv2
        src = (~filled & valid).astype(np.uint8)
        _, lab = cv2.distanceTransformWithLabels(1 - src, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        ys, xs = np.nonzero(src)
        lut = np.zeros((lab.max() + 1, 2), int); lut[lab[ys, xs]] = np.c_[ys, xs]
        fy, fx_ = np.nonzero(filled & valid)
        nb[fy, fx_] = nb[tuple(lut[lab[fy, fx_]].T)]
    z = np.where(valid, zb, 0)
    C, dw = rays(Rm, t, W, H, fx)
    return z, nb, valid, C, dw


def shade(z, n, valid, dw, p):
    """-> grey image (uint8) with depth-jump outlines dark, background black (as the shipped renderers)."""
    vdir = dw / np.linalg.norm(dw, axis=-1, keepdims=True)
    L1 = np.array([0.3, 0.5, 0.81]); L1 /= np.linalg.norm(L1)
    L2 = np.array([-0.6, 0.2, 0.77]); L2 /= np.linalg.norm(L2)
    sh = 0.45 * np.abs((n * vdir).sum(-1)) + 0.3 * np.abs(n @ L1) + 0.25 * np.abs(n @ L2)
    g = np.clip(20 + 235 * (sh - 0.25) / 0.75, 0, 255)
    jump = np.zeros_like(valid)
    for a, b, va, vb, ax in ((z[:, 1:], z[:, :-1], valid[:, 1:], valid[:, :-1], 1), (z[1:], z[:-1], valid[1:], valid[:-1], 0)):
        j = jump_of(a, b, va, vb, p) & (va | vb)
        if ax:
            jump[:, 1:] |= j; jump[:, :-1] |= j
        else:
            jump[1:] |= j; jump[:-1] |= j
    g[jump & valid] = 10
    g[~valid] = 0
    return g.astype(np.uint8)


def jump_of(za, zb, va, vb, p):
    j = va & vb & (np.abs(za - zb) > p['jump_rel'] * np.minimum(za, zb) + p['jump_abs'])
    return j | (va ^ vb) if p['bg_jump'] else j


def lift(seg, X, valid, z, nm, rng, p, P, fit_line):
    """scannetpp_render_lines.lift with the per-cell jump test (space version of the deleted research/studies/space/cad_render_lines.py)."""
    W, H = p['W'], p['H']
    p0, p1 = seg[:2], seg[2:]
    L2d = np.linalg.norm(p1 - p0)
    if L2d < 5:
        return None
    ns = max(int(L2d), 8)
    pts2 = p0 + np.linspace(0, 1, ns)[:, None] * (p1 - p0)
    nrm = np.array([-(p1 - p0)[1], (p1 - p0)[0]]) / L2d
    sides = []
    for off in (P['edge_off_px'], -P['edge_off_px']):
        q = pts2 + off * nrm
        ui = np.clip(np.round(q[:, 0]).astype(int), 0, W - 1); vi = np.clip(np.round(q[:, 1]).astype(int), 0, H - 1)
        sides.append((valid[vi, ui], z[vi, ui], nm[vi, ui]))
    (va, za, na), (vb, zb, nb) = sides
    seen = va | vb
    if 1 - seen.mean() > P['max_hole_frac']:
        return None
    edge = (jump_of(za, zb, va, vb, p) | (va & vb & (np.abs((na * nb).sum(-1)) < np.cos(np.deg2rad(P['crease_deg']))))) & seen
    if edge.sum() < P['min_edge_frac'] * ns:
        return None
    best = None
    for off in (0.0, P['side_off_px'], -P['side_off_px']):
        q = pts2 + off * nrm
        ui = np.round(q[:, 0]).astype(int); vi = np.round(q[:, 1]).astype(int)
        ok = (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
        ui, vi = ui[ok], vi[ok]
        ok2 = valid[vi, ui]
        P3 = X[vi[ok2], ui[ok2]]
        if len(P3) < P['min_samples']:
            continue
        r = fit_line(P3, P['ransac_thr'], P['ransac_iters'], rng)
        if r is None:
            continue
        c, d, inl = r
        if inl.sum() / ns < P['min_inlier_frac']:
            continue
        key = -z[vi[ok2], ui[ok2]][inl].mean()
        if best is None or key > best[0]:
            tt = (P3[inl] - c) @ d
            best = (key, c + tt.min() * d, c + tt.max() * d)
    if best is None or np.linalg.norm(best[2] - best[1]) < P['min_len_view']:
        return None
    return np.concatenate([best[1], best[2]])


# ── camera rigs ──────────────────────────────────────────────────────────────
def sphere_poses(lo, hi, n, rng, rng_range):
    ctr = (lo + hi) / 2
    i = np.arange(n) + 0.5
    phi, th = np.arccos(1 - 2 * i / n), np.pi * (1 + 5 ** 0.5) * i
    out = []
    for k in range(n):
        dirn = np.array([np.cos(th[k]) * np.sin(phi[k]), np.sin(th[k]) * np.sin(phi[k]), np.cos(phi[k])])
        C = ctr + rng.uniform(*rng_range) * dirn
        f = ctr + rng.normal(0, 0.5, 3) - C; f /= np.linalg.norm(f)
        a = rng.normal(size=3); xc = np.cross(f, a); xc /= np.linalg.norm(xc); yc = np.cross(f, xc)
        Rm = np.stack([xc, yc, f]); out.append((Rm, -Rm @ C))
    return out


SPIRES = f'{R}/test_data/spires'
site_of = lambda w: __import__('re').sub(r'-\d+$', '', __import__('re').sub(r'^\d{4}-\d{2}-\d{2}-', '', w))


def spires_walks(site):
    import glob
    return sorted({os.path.basename(f)[:-4].split('__')[0] for f in glob.glob(f'{SPIRES}/pairs_q3200_pr6k32/spires_submap/*.npz')
                   if site_of(os.path.basename(f).split('__')[0]) == site})


def spires_points(site, p):
    """Site TLS (2 cm cache) cropped to the union of its walks' corridors + max_depth, 3 cm voxels, + normals; cached."""
    out = f'{R}/evaluation/unified_ref/spires_pts/{site}.npz'
    if os.path.exists(out):
        g = np.load(out); return g['P'], g['N'], g['T']
    from scipy.spatial import cKDTree
    sys.path.insert(0, f'{R}/data_prep/outdoor')
    from cloud_edges import voxelize
    T = np.concatenate([np.loadtxt(f'{SPIRES}/seq/{w}/gt_tum.txt')[:, 1:4] for w in spires_walks(site)])
    X = np.load(f'{SPIRES}/tls/{site}_2cm.npy')
    lo, hi = T[:, :2].min(0) - p['corridor'] - p['max_depth'], T[:, :2].max(0) + p['corridor'] + p['max_depth']
    X = X[np.all((X[:, :2] > lo) & (X[:, :2] < hi), axis=1)]
    d = cKDTree(T[::5, :2]).query(X[:, :2], distance_upper_bound=p['corridor'] + p['max_depth'])[0]
    X = X[np.isfinite(d)].astype(np.float64)
    P, _ = voxelize(X, [], p['spacing']); del X
    N = np.zeros_like(P, dtype=np.float32)
    tile = 30.0; key = np.floor(P[:, :2] / tile).astype(np.int64)        # normals in tiles with a 0.5 m halo (memory)
    for k in np.unique(key, axis=0):
        inner = np.all(key == k, axis=1)
        sel = np.all((P[:, :2] >= k * tile - 0.5) & (P[:, :2] < (k + 1) * tile + 0.5), axis=1)
        n = point_normals(P[sel], p['spacing'])
        N[inner] = n[inner[sel]]
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez(out, P=P.astype(np.float32), N=N, T=T.astype(np.float32))
    return P.astype(np.float32), N, T.astype(np.float32)


def street_poses(P, T, p, rng):
    """Grid cameras over the corridor union (cells within `corridor` m (XY) of a walk), eye height above the local ground
    (2nd percentile of z in a 1.5 m column), dropped if any point lies within 0.4 m (inside a wall / hedge)."""
    from scipy.spatial import cKDTree
    g = p['grid']
    lo, hi = T[:, :2].min(0) - p['corridor'], T[:, :2].max(0) + p['corridor']
    gx, gy = np.meshgrid(np.arange(lo[0], hi[0], g), np.arange(lo[1], hi[1], g))
    C2 = np.c_[gx.ravel(), gy.ravel()] + rng.uniform(-g / 4, g / 4, (gx.size, 2))
    C2 = C2[cKDTree(T[:, :2]).query(C2)[0] < p['corridor']]
    t2 = cKDTree(P[:, :2]); t3 = cKDTree(P)
    out = []
    for c in C2:
        idx = t2.query_ball_point(c, 1.5)
        if len(idx) < 20:
            continue
        C = np.r_[c, np.percentile(P[idx, 2], 2) + p['eye']]
        if t3.query(C)[0] < 0.4:
            continue
        y0 = rng.uniform(0, 2 * np.pi)
        for k in range(p['yaws']):
            yaw = y0 + 2 * np.pi * k / p['yaws']; pt = np.deg2rad(p['pitch'])
            f = np.array([np.cos(yaw) * np.cos(pt), np.sin(yaw) * np.cos(pt), np.sin(pt)])
            xc = np.cross(f, [0, 0, 1.0]); xc /= np.linalg.norm(xc); yc = np.cross(f, xc)
            Rm = np.stack([xc, yc, f]); out.append((Rm, -Rm @ C))
    return out


# ── items (what one output npz is rendered from) ─────────────────────────────
def load_item(cell, item):
    if cell == 'space_cad':
        m = np.load(f'{R}/test_data/space/models/{item}.npz')
        return dict(V=m['vertices'].astype(np.float32), F=m['faces'].astype(np.uint32))
    if cell == 'space_flash':
        return dict(Pts=np.load(f'{R}/test_data/space/ref/{item}__flash.npz')['points'].astype(np.float32))
    if cell == 'spires':
        P, N, T = spires_points(item, CELL[cell])
        return dict(Pts=P, Nrm=N, T=T)


def n_views_of(cell, item):
    p = CELL[cell]
    if p['rig'] == 'sphere':
        return p['n_views']
    it = load_item(cell, item)
    return len(street_poses(it['Pts'], it['T'], p, np.random.default_rng(1)))


def items_of(cell):
    import glob
    if cell == 'space_cad':
        return sorted(os.path.basename(f)[:-9] for f in glob.glob(f'{R}/test_data/space/ref/*__cad.npz'))
    if cell == 'space_flash':
        return sorted(os.path.basename(f)[:-11] for f in glob.glob(f'{R}/test_data/space/ref/*__flash.npz'))
    if cell == 'spires':
        return sorted({site_of(w) for w in spires_walks_all()})


def spires_walks_all():
    import glob
    return {os.path.basename(f).split('__')[0] for f in glob.glob(f'{SPIRES}/pairs_q3200_pr6k32/spires_submap/*.npz')}


_DET = None


def render_chunk(cell, item, k0, k1):
    global _DET
    import torch
    import scannetpp_render_lines as rl
    p = CELL[cell]
    if _DET is None:
        torch.cuda.set_per_process_memory_fraction(float(os.environ.get('GPU_FRAC', 0.12)))
        _DET = rl.load_deeplsd('cuda')
    it = load_item(cell, item)
    fx = (p['W'] / 2) / np.tan(np.deg2rad(p['hfov'] / 2))
    if p['surf'] == 'mesh':
        import open3d as o3d
        rs = o3d.t.geometry.RaycastingScene(); rs.add_triangles(o3d.core.Tensor(it['V']), o3d.core.Tensor(it['F']))
        lo, hi = it['V'].min(0), it['V'].max(0)
        rend = lambda Rm, t: render_mesh(rs, Rm, t, p['W'], p['H'], fx)
    else:
        Pt = torch.tensor(it['Pts'], device='cuda')
        Nt = torch.tensor(it['Nrm'] if 'Nrm' in it else point_normals(it['Pts'], p['spacing']), device='cuda')
        lo, hi = it['Pts'].min(0), it['Pts'].max(0)
        rend = lambda Rm, t: render_points(Pt, Nt, Rm, t, p['W'], p['H'], fx, p['spacing'], p['splat'], p)
    if p['rig'] == 'sphere':
        poses = sphere_poses(lo, hi, p['n_views'], np.random.default_rng(1), p['range'])
    else:
        poses = street_poses(it['Pts'], it['T'], p, np.random.default_rng(1))
    rng = np.random.default_rng(k0)
    segs, views, n2d, vfrac = [], [], 0, []
    for vi in range(k0, k1):
        z, n, valid, C, dw = rend(*poses[vi])
        X = C + dw * z[..., None]
        g = shade(z, n, valid, dw, p)
        vfrac.append(valid.mean())
        l2 = _DET(g); n2d += len(l2)
        for s in l2:
            r = lift(s.astype(np.float64), X, valid, z, n, rng, p, rl.P, rl.fit_line)
            if r is not None:
                segs.append(r); views.append(vi)
    return np.array(segs).reshape(-1, 6), np.array(views, int), n2d, vfrac


def do_item(cell, item, out):
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    import scannetpp_render_lines as rl
    p = CELL[cell]; t0 = time.time(); parts = []
    nv = n_views_of(cell, item)
    for k0 in range(0, nv, CHUNK):
        with ProcessPoolExecutor(1, mp_context=mp.get_context('spawn')) as ex:
            parts.append(ex.submit(render_chunk, cell, item, k0, min(k0 + CHUNK, nv)).result())
    segs = np.concatenate([q[0] for q in parts]); views = np.concatenate([q[1] for q in parts])
    rl.P.update(merge_perp=p['merge_perp'], merge_gap=p['merge_gap'], min_len_out=p['min_len'])
    L = rl.merge(segs, views) if len(segs) else np.zeros((0, 6), np.float32)
    info = dict(item=item, n2d=int(sum(q[2] for q in parts)), n3d_view=int(len(segs)), n_lines=int(len(L)),
                valid_frac=float(np.mean(sum((q[3] for q in parts), []))), sec=round(time.time() - t0, 1))
    np.savez_compressed(f'{out}/{item}.npz', lines=np.asarray(L, np.float32), info=json.dumps(info))
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cell', choices=list(CELL))
    ap.add_argument('--out', required=True)
    ap.add_argument('--items', default='')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for it in (a.items.split(',') if a.items else items_of(a.cell)):
        if os.path.exists(f'{a.out}/{it}.npz'):
            continue
        try:
            info = do_item(a.cell, it, a.out)
        except Exception as e:
            info = dict(item=it, error=repr(e))
        print(json.dumps(info), flush=True)


if __name__ == '__main__':
    main()
