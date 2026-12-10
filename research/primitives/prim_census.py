"""Primitive statistics of real line maps (Q = mono query, L = reference).

Per map: direction families, Manhattan fraction, RANSAC planes, motifs
(parallel arrays, right-angle corners/rectangles, long lines, planar grids,
polyline arcs, clutter), shared-vs-exclusive prevalence on GT correspondences,
and scale-free layout statistics.  Writes a per-map record list to out.pkl
and prints an aggregated table.
"""
import pickle, sys, numpy as np, collections
from multiprocessing import Pool
from scipy.spatial import cKDTree

PKL = '/home/rueyday/scale-aware-cross-modal-registration/evaluation/primitive_stats/cells.pkl'
OUT = sys.argv[1] if len(sys.argv) > 1 else '/home/rueyday/scale-aware-cross-modal-registration/evaluation/primitive_stats/census.pkl'
GROUP = {'scannetpp': 'indoor', 'spires_submap': 'outdoor', 'spires_submap_depth': 'outdoor',
         'spires_full': 'outdoor', 'spires_full_depth': 'outdoor',
         'space_cad': 'space', 'space_flash': 'space'}
FAM_DEG = 10.0      # direction-family half-width
PAR_DEG = 5.0       # "parallel" for arrays
PLANE_TOL = 0.01    # plane inlier tol, fraction of robust extent
JOIN_TOL = 0.02     # endpoint-junction tol, fraction of robust extent
rng = np.random.default_rng(0)


def robust_extent(S):
    P = S.reshape(-1, 3)
    lo, hi = np.percentile(P, 2, axis=0), np.percentile(P, 98, axis=0)
    return float(np.max(hi - lo)), lo, hi


def prep(S):
    a, b = S[:, :3], S[:, 3:]
    d = b - a
    ln = np.linalg.norm(d, axis=1)
    ok = ln > 1e-9
    a, b, d, ln = a[ok], b[ok], d[ok], ln[ok]
    d = d / ln[:, None]
    mid = 0.5 * (a + b)
    return a, b, mid, d, ln, ok


def dir_families(d, fam_cos):
    """Greedy mode seeking on the projective sphere. Returns axis list and label per line (-1 none)."""
    n = len(d)
    G = np.abs(d @ d.T) > fam_cos
    lab = -np.ones(n, int)
    axes = []
    free = np.ones(n, bool)
    while True:
        cnt = (G & free[None, :]).sum(1) * free
        i = int(np.argmax(cnt))
        if cnt[i] < max(5, 0.02 * n):
            break
        mem = G[i] & free
        # refine axis: principal eigvec of sum of outer products, two passes
        ax = d[i]
        for _ in range(2):
            dm = d[mem]
            M = dm.T @ dm
            w, v = np.linalg.eigh(M)
            ax = v[:, -1]
            mem = (np.abs(d @ ax) > fam_cos) & free
        lab[mem] = len(axes)
        axes.append(ax)
        free &= ~mem
    return np.array(axes).reshape(-1, 3), lab


def manhattan_frame(d, axes, lab):
    """Fit a 3-axis orthogonal frame: largest family = a1; best near-orthogonal family = a2."""
    if len(axes) == 0:
        return None
    a1 = axes[0]
    best, bestcnt = None, -1
    for k in range(1, len(axes)):
        if abs(axes[k] @ a1) < np.cos(np.radians(70)):  # within 20 deg of orthogonal
            c = (lab == k).sum()
            if c > bestcnt:
                best, bestcnt = axes[k], c
    if best is None:
        # pick direction orthogonal to a1 maximizing support
        cand = d - (d @ a1)[:, None] * a1
        nrm = np.linalg.norm(cand, axis=1)
        cand = cand[nrm > 0.3] / nrm[nrm > 0.3, None]
        if len(cand) == 0:
            return None
        sc = (np.abs(cand @ cand.T) > np.cos(np.radians(FAM_DEG))).sum(1)
        best = cand[np.argmax(sc)]
    a2 = best - (best @ a1) * a1
    a2 /= np.linalg.norm(a2)
    a3 = np.cross(a1, a2)
    F = np.stack([a1, a2, a3])
    # one refinement: assign lines, re-fit each axis, re-orthogonalize via SVD
    for _ in range(2):
        C = np.abs(d @ F.T)
        k = np.argmax(C, 1)
        inl = C[np.arange(len(d)), k] > np.cos(np.radians(FAM_DEG))
        new = []
        for j in range(3):
            dm = d[inl & (k == j)]
            if len(dm) < 3:
                new.append(F[j]); continue
            w, v = np.linalg.eigh(dm.T @ dm)
            ax = v[:, -1]
            new.append(ax if ax @ F[j] > 0 else -ax)
        U, _, Vt = np.linalg.svd(np.stack(new))
        F = U @ Vt
    return F


def ransac_planes(a, b, mid, d, tol, min_lines, iters=400):
    """Sequential RANSAC planes; a line is an inlier if both endpoints within tol."""
    n = len(a)
    free = np.ones(n, bool)
    planes = []
    lab = -np.ones(n, int)
    for _ in range(12):
        idx = np.where(free)[0]
        if len(idx) < min_lines:
            break
        best, bestm = None, 0
        for _ in range(iters):
            i, j = rng.choice(idx, 2, replace=False)
            # plane through line i and midpoint of line j (if not parallel) else through two parallel lines
            nrm = np.cross(d[i], mid[j] - mid[i])
            if np.linalg.norm(nrm) < 1e-6:
                continue
            nrm /= np.linalg.norm(nrm)
            if abs(nrm @ d[j]) > 0.2:  # line j must also lie in the plane
                nrm = np.cross(d[i], d[j]); nn = np.linalg.norm(nrm)
                if nn < 1e-6:
                    continue
                nrm /= nn
            off = nrm @ mid[i]
            da = np.abs(a[idx] @ nrm - off); db = np.abs(b[idx] @ nrm - off)
            m = (da < tol) & (db < tol)
            if m.sum() > bestm:
                bestm, best = m.sum(), (nrm, off)
        if bestm < min_lines:
            break
        nrm, off = best
        # refine with PCA on endpoints of inliers
        da = np.abs(a @ nrm - off); db = np.abs(b @ nrm - off)
        m = (da < tol) & (db < tol) & free
        P = np.vstack([a[m], b[m]])
        c = P.mean(0)
        w, v = np.linalg.eigh((P - c).T @ (P - c))
        nrm = v[:, 0]; off = nrm @ c
        da = np.abs(a @ nrm - off); db = np.abs(b @ nrm - off)
        m = (da < tol) & (db < tol) & free
        if m.sum() < min_lines:
            break
        lab[m] = len(planes)
        planes.append((nrm, off, int(m.sum())))
        free &= ~m
    return planes, lab


def plane_inplane_stats(d, lab, planes):
    """For each plane: fraction of its lines within 10 deg of the two dominant orthogonal in-plane directions."""
    out = []
    for k, (nrm, off, cnt) in enumerate(planes):
        dm = d[lab == k]
        # project to plane
        p = dm - (dm @ nrm)[:, None] * nrm
        p /= np.maximum(np.linalg.norm(p, axis=1, keepdims=True), 1e-9)
        G = np.abs(p @ p.T) > np.cos(np.radians(FAM_DEG))
        i = np.argmax(G.sum(1))
        u = p[i]
        v = np.cross(nrm, u)
        f1 = (np.abs(p @ u) > np.cos(np.radians(FAM_DEG)))
        f2 = (np.abs(p @ v) > np.cos(np.radians(FAM_DEG)))
        out.append((cnt, f1.mean(), f2.mean(), (f1 | f2).mean()))
    return out


def parallel_arrays(a, b, mid, d, ln, ext, par_cos):
    """Sets of >=3 parallel, coplanar, longitudinally overlapping lines with roughly even spacing.
    Returns per-line array id (-1 none), array sizes, spacing/ext list, spacing CVs."""
    n = len(d)
    arr = -np.ones(n, int)
    sizes, spac, cvs = [], [], []
    evenlines = set()
    G = np.abs(d @ d.T) > par_cos
    used = np.zeros(n, bool)
    order = np.argsort(-G.sum(1))
    aid = 0
    for i in order:
        if used[i]:
            continue
        mem = np.where(G[i] & ~used)[0]
        if len(mem) < 3:
            continue
        ax = d[i]
        # 2D coordinates perpendicular to the axis
        e1 = np.cross(ax, [1, 0, 0]);
        if np.linalg.norm(e1) < 0.3: e1 = np.cross(ax, [0, 1, 0])
        e1 /= np.linalg.norm(e1); e2 = np.cross(ax, e1)
        rel = mid[mem] - mid[i]
        xy = np.stack([rel @ e1, rel @ e2], 1)
        # longitudinal overlap with line i: projection of mid onto axis within +-(len_i/2 + len_j/2)
        t = rel @ ax
        ov = np.abs(t) < 0.5 * (ln[i] + ln[mem]) * 1.0
        mem, xy = mem[ov], xy[ov]
        if len(mem) < 3:
            continue
        # find collinear subset in 2D (coplanar lines): RANSAC 2D line through origin point (line i)
        best, bestm = None, 0
        tol2 = PLANE_TOL * ext
        for j in range(len(mem)):
            if mem[j] == i: continue
            v = xy[j]
            if np.linalg.norm(v) < 1e-9: continue
            v = v / np.linalg.norm(v); nn = np.array([-v[1], v[0]])
            m = np.abs(xy @ nn) < tol2
            if m.sum() > bestm:
                bestm, best = m.sum(), (v, m)
        if best is None or bestm < 3:
            continue
        v, m = best
        sel = mem[m]
        s = np.sort(xy[m] @ v)
        gaps = np.diff(s)
        gaps = gaps[gaps > 0.002 * ext]  # drop duplicates (overlapping segments of one line)
        if len(gaps) < 2:
            continue
        cv = gaps.std() / gaps.mean()
        arr[sel] = aid; used[sel] = True
        sizes.append(len(sel)); spac.append(np.median(gaps) / ext); cvs.append(cv)
        # even run: >=3 consecutive gaps (4 lines) within 25% of each other
        ordr = sel[np.argsort(xy[m] @ v)]; svals = np.sort(xy[m] @ v)
        g = np.diff(svals); run = 0
        for q in range(len(g)):
            if g[q] > 0.002 * ext and q > 0 and g[q-1] > 0.002 * ext and abs(g[q] / g[q-1] - 1) < 0.25:
                run += 1
                if run >= 2:
                    evenlines.update(ordr[q-2:q+2].tolist())
            else:
                run = 0
        aid += 1
    return arr, sizes, spac, cvs, evenlines


def corners(a, b, d, tol, angmin=70, angmax=110):
    """Count right-angle endpoint junctions per line. Returns ncorner per line (0,1,2 = both ends)."""
    n = len(a)
    E = np.vstack([a, b]); owner = np.r_[np.arange(n), np.arange(n)]
    tree = cKDTree(E)
    pairs = tree.query_pairs(tol, output_type='ndarray')
    if len(pairs) == 0:
        return np.zeros(n, int), np.zeros(n, int)
    i, j = owner[pairs[:, 0]], owner[pairs[:, 1]]
    ok = i != j
    i, j, pi, pj = i[ok], j[ok], pairs[ok, 0], pairs[ok, 1]
    ang = np.degrees(np.arccos(np.clip(np.abs(np.sum(d[i] * d[j], 1)), 0, 1)))
    right = (ang > angmin) & (ang < angmax)
    endflag = np.zeros((n, 2), bool)
    pr = np.r_[pi[right], pj[right]]
    endflag[pr % n, pr // n] = True
    anyj = np.zeros((n, 2), bool)
    pa = np.r_[pi, pj]
    anyj[pa % n, pa // n] = True
    return endflag.sum(1), anyj.sum(1)


def arcs(a, b, d, ln, tol, ext):
    """Polyline arcs: chains of end-to-end segments (junction tol = 0.5% ext), each node of
    degree<=2 in the chain graph, turning 5-40 deg per joint with low spread, >=4 segments,
    and the chain's endpoints fit a circle (planar, residual < 1% ext)."""
    n = len(a)
    tol = 0.25 * tol
    E = np.vstack([a, b]); tree = cKDTree(E)
    pairs = tree.query_pairs(tol, output_type='ndarray')
    cand = collections.defaultdict(list)
    for p, q in pairs:
        i, j = p % n, q % n
        if i == j: continue
        ang = np.degrees(np.arccos(np.clip(abs(d[i] @ d[j]), 0, 1)))
        if 5 < ang < 40 and abs(ln[i] / ln[j] - 1) < 1.0:
            cand[i].append((j, ang)); cand[j].append((i, ang))
    # keep nodes with degree <= 2 (a chain), drop junction hubs
    adj = {i: [j for j, _ in v] for i, v in cand.items() if len(v) <= 2}
    adj = {i: [j for j in v if j in adj] for i, v in adj.items()}
    inarc = np.zeros(n, bool); seen = np.zeros(n, bool); chains = 0
    inchain = np.zeros(n, bool)
    for s0 in adj:
        if seen[s0]: continue
        comp, st = [], [s0]; seen[s0] = True
        while st:
            u = st.pop(); comp.append(u)
            for w in adj[u]:
                if not seen[w]:
                    seen[w] = True; st.append(w)
        if len(comp) < 4: continue
        inchain[comp] = True
        # circle fit on the segment midpoints + endpoints (planar check via PCA)
        P = np.vstack([a[comp], b[comp]])
        c = P.mean(0); U, S, Vt = np.linalg.svd(P - c, full_matrices=False)
        if S[2] > 0.01 * ext * np.sqrt(len(P)):  # non-planar
            continue
        xy = (P - c) @ Vt[:2].T
        A = np.c_[2 * xy, np.ones(len(xy))]
        sol, *_ = np.linalg.lstsq(A, (xy ** 2).sum(1), rcond=None)
        cx, cy = sol[:2]; r = np.sqrt(max(sol[2] + cx ** 2 + cy ** 2, 0))
        res = np.abs(np.linalg.norm(xy - [cx, cy], axis=1) - r)
        if r < 0.5 * ext and np.median(res) < 0.01 * ext:
            inarc[comp] = True; chains += 1
    return inarc, chains, inchain


def analyse(S, tag):
    a, b, mid, d, ln, ok = prep(S)
    n = len(a)
    ext, lo, hi = robust_extent(S)
    inside = np.all((mid > lo - 0.05 * ext) & (mid < hi + 0.05 * ext), 1)
    r = dict(n=n, ext=ext, frac_outside_bbox=1 - inside.mean(), bbox=(hi - lo) / ext, ok=ok)
    fam_cos = np.cos(np.radians(FAM_DEG))
    axes, flab = dir_families(d, fam_cos)
    r['n_fam'] = len(axes)
    fs = np.array([(flab == k).mean() for k in range(len(axes))])
    r['fam_fracs'] = fs
    r['frac_nofam'] = (flab < 0).mean()
    cum = np.cumsum(fs)
    r['fam_for_80'] = int(np.searchsorted(cum, 0.8) + 1) if len(cum) and cum[-1] >= 0.8 else -1
    r['top3_fam_frac'] = fs[:3].sum() if len(fs) else 0
    F = manhattan_frame(d, axes, flab)
    if F is not None:
        C = np.abs(d @ F.T)
        mk = np.argmax(C, 1)
        man = C[np.arange(n), mk] > fam_cos
        r['frac_manhattan'] = man.mean()
        r['frac_manhattan20'] = (C[np.arange(n), mk] > np.cos(np.radians(20))).mean()
        r['man_axis_fracs'] = np.sort([(man & (mk == j)).mean() for j in range(3)])[::-1]
        # vertical: axis closest to z
        vz = np.argmax(np.abs(F[:, 2]))
        r['frac_vertical'] = (man & (mk == vz)).mean()
    else:
        man = np.zeros(n, bool); r['frac_manhattan'] = 0; r['frac_manhattan20'] = 0; r['man_axis_fracs'] = np.zeros(3); r['frac_vertical'] = 0
    Cw = np.max(np.abs(d), 1)
    r['frac_worldaxes'] = (Cw > fam_cos).mean()
    # planes
    tol = PLANE_TOL * ext
    min_lines = max(8, int(0.03 * n))
    planes, plab = ransac_planes(a, b, mid, d, tol, min_lines)
    r['n_planes'] = len(planes)
    r['frac_on_plane'] = (plab >= 0).mean()
    r['frac_dom_plane'] = (plab == 0).mean() if planes else 0
    ips = plane_inplane_stats(d, plab, planes)
    if ips:
        w = np.array([c for c, *_ in ips], float)
        r['inplane_two_orth'] = float(np.average([x[3] for x in ips], weights=w))
        r['inplane_second_dir'] = float(np.average([min(x[1], x[2]) for x in ips], weights=w))
    else:
        r['inplane_two_orth'] = np.nan; r['inplane_second_dir'] = np.nan
    # motifs
    arr, sizes, spac, cvs, evenlines = parallel_arrays(a, b, mid, d, ln, ext, np.cos(np.radians(PAR_DEG)))
    r['frac_array'] = (arr >= 0).mean()
    inev = np.zeros(n, bool); inev[list(evenlines)] = True
    r['frac_even_array'] = inev.mean()
    big = np.isin(arr, [i for i, sz in enumerate(sizes) if sz >= 5])
    r['frac_array5'] = big.mean()
    r['array_sizes'] = sizes; r['array_spacing'] = spac; r['array_cv'] = cvs
    jt = JOIN_TOL * ext
    ncor, njoin = corners(a, b, d, jt)
    r['frac_corner1'] = (ncor >= 1).mean(); r['frac_corner2'] = (ncor >= 2).mean()
    r['frac_joined'] = (njoin >= 1).mean(); r['frac_isolated'] = (njoin == 0).mean()
    # planar grid: plane with both orthogonal in-plane directions each having an array of >=3
    grid_lines = np.zeros(n, bool)
    for k in range(len(planes)):
        pm = plab == k
        ids = np.unique(arr[pm & (arr >= 0)])
        if len(ids) < 2: continue
        dirs = np.array([d[arr == i][0] for i in ids])
        G = np.abs(dirs @ dirs.T) < np.cos(np.radians(70))  # orthogonal pairs
        if G.any():
            ii, jj = np.where(G)
            keep = np.unique(np.r_[ids[ii], ids[jj]])
            grid_lines |= pm & np.isin(arr, keep)
    r['frac_grid'] = grid_lines.mean()
    inarc, nchain, inchain = arcs(a, b, d, ln, jt, ext)
    r['frac_arc'] = inarc.mean(); r['n_arcs'] = nchain; r['frac_chain'] = inchain.mean()
    # long lines
    rl = ln / ext
    r['len_rel_med'] = np.median(rl); r['len_rel_p90'] = np.percentile(rl, 90)
    r['frac_long'] = (rl > 0.25).mean(); r['frac_long10'] = (rl > 0.10).mean()
    r['frac_long_isolated'] = ((rl > 0.10) & (njoin == 0)).mean()
    # clutter: no family and no plane
    clut = (flab < 0) & (plab < 0)
    r['frac_clutter'] = clut.mean()
    r['frac_clutter_strict'] = (clut & (arr < 0) & (ncor == 0)).mean()
    # layout: nearest-neighbour midpoint distance / ext; parallel-neighbour spacing / ext
    tree = cKDTree(mid)
    dd, _ = tree.query(mid, k=2)
    r['nn_mid_rel'] = np.median(dd[:, 1]) / ext
    # parallel neighbour perpendicular distance
    G = np.abs(d @ d.T) > np.cos(np.radians(PAR_DEG))
    np.fill_diagonal(G, False)
    pd = []
    for i in np.where(G.any(1))[0][:600]:
        js = np.where(G[i])[0]
        rel = mid[js] - mid[i]
        perp = np.linalg.norm(rel - (rel @ d[i])[:, None] * d[i], axis=1)
        perp = perp[perp > 0.002 * ext]
        if len(perp): pd.append(perp.min())
    r['par_nn_rel'] = np.median(pd) / ext if pd else np.nan
    r['frac_has_parallel'] = G.any(1).mean()
    # density: lines in a unit cube of robust bbox (normalised)
    vol = np.prod(np.maximum((hi - lo) / ext, 0.02))
    r['lines_per_unitvol'] = n / vol
    # per-line labels for shared analysis
    r['labels'] = dict(man=man, fam=flab >= 0, plane=plab >= 0, array=arr >= 0, even=inev,
                       corner=ncor >= 1, corner2=ncor >= 2, grid=grid_lines, arc=inarc,
                       long=rl > 0.10, isolated=njoin == 0, clutter=clut)
    return r


def run(item):
    cell, pid, Q, L, qi, ri = item['cell'], item['pid'], item['Q'], item['L'], item['qi'], item['ri']
    out = dict(cell=cell, pid=pid, group=GROUP[cell], s_gt=item['s_gt'])
    for tag, S, idx in (('Q', Q, qi), ('L', L, ri)):
        r = analyse(S, tag)
        ok = r.pop('ok')
        # map GT indices through the ok mask
        remap = -np.ones(len(S), int); remap[ok] = np.arange(ok.sum())
        gi = remap[np.asarray(idx, int)]; gi = gi[gi >= 0]
        labs = r.pop('labels')
        gt = np.zeros(r['n'], bool); gt[gi] = True
        r['gt_frac'] = gt.mean()
        r['shared'] = {k: (v[gt].mean() if gt.any() else np.nan, v[~gt].mean() if (~gt).any() else np.nan) for k, v in labs.items()}
        out[tag] = r
    return out


if __name__ == '__main__':
    data = pickle.load(open(PKL, 'rb'))
    with Pool(8) as p:
        res = p.map(run, data, chunksize=4)
    pickle.dump(res, open(OUT, 'wb'))
    print('done', len(res))
