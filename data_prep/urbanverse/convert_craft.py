#!/usr/bin/env python3
"""UrbanVerse CraftBench scene (UCLA-VAIL/UrbanVerse-CraftBench-Sim-Ready, 12 hand-built streets, CC-BY-NC-4.0, gated) -> the same
textured triangle soup as convert_usd.py (2026-12-02, Ruey: "I'll go with option 1").  Runs in ~/local_deps/usd_venv :
    ~/local_deps/usd_venv/bin/python -I convert_craft.py SCENE_DIR OUT_ROOT [--name NAME]
SCENE_DIR = the extracted Collected_export_version/ (export_version.usd).  Out: OUT_ROOT/NAME/{geom.npz, materials.json, textures/}.

Why a separate converter: CraftBench stores vehicles, props and some BUILDINGS as GLB payloads that usd-core cannot open (Omniverse's
glTF file-format plugin).  Placement rule of that plugin, reverse-engineered on scene 01 (every single-mesh asset then lands upright,
at plausible size, on the street at z ~ 1.16):
  - the payload prim = the glTF scene's root node: its own xformOps (translate / orient / scale + xformOp:rotateX:unitsResolve 90,
    the Y-up -> Z-up fix, applied first) REPLACE the root node's TRS (they already carry its rotation and scale);
  - every other glTF node becomes a child prim named after the node (sanitised); a mesh becomes a child prim of its node named after
    the mesh; an override (`over` with xformOps) in the scene layer replaces that prim's transform, otherwise the node's TRS / identity;
  - all primitives of a mesh share the mesh prim's transform.
Transforms are composed by hand (XformCache ignores the untyped, unloaded payload prims).  Native USD meshes are converted as in
convert_usd.py (same material_info), skipping /Environment, Plane prims (guide-purpose collision helpers) and /Visuals; the street
surface meshes (Lane / WhiteLine / YellowLine / NearRoad / NearBuffer / Sidewalk / crosswalk) are DEACTIVATED in the export but drawn
in the authors' previews, so they are included (ROAD).
"""
import argparse, io, json, os, re, sys
import numpy as np
from PIL import Image
from pxr import Usd, UsdGeom, UsdShade, Gf
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'hssd'))
import convert_usd as CU
from hssd_scene import read_glb, accessor, uv_xform

TEX_MAX = CU.TEX_MAX
PROP_ABOVE, PROP_TO = 30_000, 15_000    # non-building GLB meshes above PROP_ABOVE tris -> PROP_TO, flat colour (CraftBench repeats
                                       # 30-150k-tri shrubs / benches / lights hundreds of times: 36M tris in scene 09)
ROAD = re.compile(r'/(Lane|WhiteLine|YellowLine|NearRoad|NearBuffer|Sidewalk|crosswalk)/')


def san(s):
    s = re.sub(r'[^A-Za-z0-9_]', '_', s)
    return '_' + s if s[:1].isdigit() else s


def san_b(s):
    """byte-wise sanitising (the importer turns each UTF-8 byte of a non-ASCII name into '_')."""
    s = re.sub(rb'[^A-Za-z0-9_]', b'_', s.encode()).decode()
    return '_' + s if s[:1].isdigit() else s


def base_color(mat):
    """-> (factor rgb list, textureInfo | None): metallic-roughness, else KHR_materials_pbrSpecularGlossiness (older exports)."""
    pbr = mat.get('pbrMetallicRoughness')
    sg = mat.get('extensions', {}).get('KHR_materials_pbrSpecularGlossiness')
    if sg is not None and (pbr is None or ('baseColorTexture' not in pbr and 'diffuseTexture' in sg)):
        return list(map(float, sg.get('diffuseFactor', [1, 1, 1, 1])[:3])), sg.get('diffuseTexture')
    pbr = pbr or {}
    return list(map(float, pbr.get('baseColorFactor', [1, 1, 1, 1])[:3])), pbr.get('baseColorTexture')


def tex_source(t):
    """glTF texture -> image index (plain, EXT_texture_webp, KHR_texture_basisu)."""
    if t.get('source') is not None:
        return t['source']
    for e in ('EXT_texture_webp', 'KHR_texture_basisu', 'MSFT_texture_dds'):
        if e in t.get('extensions', {}):
            return t['extensions'][e].get('source')
    return None


_TM = {}
def tex_mean(j, buf, ii):
    """mean linear-ish RGB (0-1) of glTF image ii (cached by buffer slice)."""
    im = j['images'][ii]
    if 'bufferView' not in im:
        return np.ones(3)
    bv = j['bufferViews'][im['bufferView']]; o = bv.get('byteOffset', 0); k = (id(buf), o, bv['byteLength'])
    if k not in _TM:
        try:
            x = Image.open(io.BytesIO(buf[o:o + bv['byteLength']])).convert('RGB'); x.thumbnail((64, 64))
            _TM[k] = (np.asarray(x, np.float32) / 255).reshape(-1, 3).mean(0)
        except Exception:                                             # noqa: BLE001
            _TM[k] = np.ones(3)
    return _TM[k]


def quat_xyzw(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def node_trs_row(nd):
    """glTF node TRS as a ROW-vector matrix (p' = p @ M), like USD."""
    if 'matrix' in nd:
        return np.array(nd['matrix'], float).reshape(4, 4)               # column-major in glTF = row-vector layout
    M = np.eye(4)
    R = quat_xyzw(nd['rotation']) if 'rotation' in nd else np.eye(3)
    M[:3, :3] = (R * np.array(nd.get('scale', [1, 1, 1]))[None]).T
    M[3, :3] = nd.get('translation', [0, 0, 0])
    return M


def prim_local(p):
    """Local matrix (row vector) from a composed prim's xformOpOrder, for any prim type."""
    a = p.GetAttribute('xformOpOrder')
    order = list(a.Get()) if a and a.HasAuthoredValue() and a.Get() is not None else []
    M = Gf.Matrix4d(1)
    for op in reversed(order):                   # USD's own op semantics (pivots, !invert!, rotateXYZ, ...) via UsdGeom.XformOp
        if op == '!resetXformStack!':
            continue
        inv = op.startswith('!invert!'); a = p.GetAttribute(op[len('!invert!'):] if inv else op)
        if not a or a.Get() is None:
            continue
        M = M * UsdGeom.XformOp(a, inv).GetOpTransform(Usd.TimeCode.Default())
    return np.asarray(M)


def has_ops(p):
    a = p.GetAttribute('xformOpOrder') if p else None
    return bool(a and a.HasAuthoredValue())


_W = {}
def world(p):
    k = p.GetPath()
    if k not in _W:
        par = p.GetParent()
        _W[k] = prim_local(p) @ (world(par) if par and not par.IsPseudoRoot() else np.eye(4))
    return _W[k]


def glb_asset(p, scene):
    for s in p.GetPrimStack():
        for r in list(s.payloadList.prependedItems) + list(s.referenceList.prependedItems) + list(s.payloadList.explicitItems):
            if r.assetPath.lower().endswith('.glb'):
                a = r.assetPath
                return a if os.path.isabs(a) else os.path.normpath(os.path.join(os.path.dirname(s.layer.realPath), a))
    return None


def main(scene, out_root, name):
    scene = os.path.abspath(scene)
    out = os.path.join(out_root, name); os.makedirs(os.path.join(out, 'textures'), exist_ok=True)
    st = Usd.Stage.Open(os.path.join(scene, 'export_version.usd'))
    assert UsdGeom.GetStageUpAxis(st) == 'Z'; mpu = UsdGeom.GetStageMetersPerUnit(st); tc = Usd.TimeCode.Default()
    mats, mat_key, T, UV, M = [], {}, [], [], []
    tex_ids = {}
    n_glb = n_native = n_dup = n_unmatched = 0

    def add_mat(key, info):
        if key not in mat_key:
            mat_key[key] = len(mats); mats.append(info)
        return mat_key[key]

    import collections; asset_tris = collections.Counter()
    glb_roots = []; dups = {}; decim = {}; nonlocal_counts = {'decimated': 0}
    for p in Usd.PrimRange.Stage(st, Usd.TraverseInstanceProxies(Usd.PrimAllPrimsPredicate)):
        path = p.GetPath().pathString
        if not (p.IsActive() and p.IsDefined() and not p.IsAbstract()):
            # deactivated in this export but drawn in the authors' previews: the street surface layers (road, lines, kerb buffer,
            # sidewalk, crosswalk).  Every other inactive / undefined prim stays out.
            if not (p.IsDefined() and p.GetTypeName() == 'Mesh' and ROAD.search(path)):
                continue
        if path.startswith(('/Environment', '/Visuals', '/Render', '/OmniverseKit')):
            continue
        g = glb_asset(p, scene)
        if g:
            glb_roots.append((p, g)); continue
        if not p.IsA(UsdGeom.Mesh) or UsdGeom.Imageable(p).ComputeVisibility(tc) == 'invisible':
            continue
        par = next((a for a, _ in glb_roots if p.GetPath().HasPrefix(a.GetPath())), None)
        if par is not None:                 # '<mesh>_NN' under a GLB payload prim = an INSTANCE of that GLB mesh (points identical to the
            dups.setdefault(par.GetPath(), []).append(p); continue   # glTF mesh, own placement, no material): drawn from the GLB below
        m = UsdGeom.Mesh(p)
        pts = m.GetPointsAttr().Get(tc); fc = m.GetFaceVertexCountsAttr().Get(tc); fi = m.GetFaceVertexIndicesAttr().Get(tc)
        if pts is None or fc is None or len(fc) == 0:
            continue
        pts = np.asarray(pts, np.float64); fc = np.asarray(fc); fi = np.asarray(fi)
        Pw = (np.c_[pts, np.ones(len(pts))] @ world(p))[:, :3] * mpu
        start = np.r_[0, np.cumsum(fc)[:-1]]; nt = np.clip(fc - 2, 0, None)
        face = np.repeat(np.arange(len(fc)), nt); k = np.arange(nt.sum()) - np.repeat(np.cumsum(nt) - nt, nt)
        c0 = start[face]; corners = np.stack([c0, c0 + k + 1, c0 + k + 2], 1)
        tri = Pw[fi[corners]]
        pv = UsdGeom.PrimvarsAPI(p).GetPrimvar('st'); uv = None
        if pv and pv.HasValue():
            v = np.asarray(pv.ComputeFlattened(tc), np.float32); interp = pv.GetInterpolation()
            if interp == 'faceVarying' and len(v) == len(fi):
                uv = v[corners]
            elif interp in ('vertex', 'varying') and len(v) == len(pts):
                uv = v[fi[corners]]
        if uv is None:
            uv = np.zeros((len(tri), 3, 2), np.float32)
        def mi(mt):
            key = 'usd:' + (str(mt.GetPath()) if mt else 'none')
            return add_mat(key, CU.material_info(scene, mt) if key not in mat_key else None)
        tm = np.full(len(tri), mi(UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial()[0]), np.int32)
        for sub in UsdGeom.Subset.GetGeomSubsets(m, 'face', 'materialBind'):
            idx = np.asarray(sub.GetIndicesAttr().Get(tc) or [], np.int64)
            tm[np.isin(face, idx)] = mi(UsdShade.MaterialBindingAPI(sub.GetPrim()).ComputeBoundMaterial()[0])
        T.append(tri.astype(np.float32)); UV.append(uv.astype(np.float32)); M.append(tm); n_native += 1

    # GLB payloads
    for p, g in glb_roots:
        if not os.path.exists(g):
            print('  missing GLB', g); continue
        j, buf = read_glb(g)
        roots = j.get('scenes', [{'nodes': list(range(len(j['nodes'])))}])[j.get('scene', 0)]['nodes']
        Wp = world(p)
        def child(prim, nm):
            return prim.GetChild(san(nm)) if prim else None
        def walk(ni, prim, Mparent, is_root):
            nd = j['nodes'][ni]
            nprim = prim if is_root else child(prim, nd.get('name', f'node_{ni}'))
            if is_root:
                Mn = Wp
            else:
                Ml = prim_local(nprim) if nprim and has_ops(nprim) else node_trs_row(nd)
                Mn = Ml @ Mparent
            if 'mesh' in nd:
                mesh = j['meshes'][nd['mesh']]
                mprim = child(nprim, mesh.get('name', f'mesh_{nd["mesh"]}'))
                Mm = (prim_local(mprim) if mprim and has_ops(mprim) else np.eye(4)) @ Mn
                emit(nd['mesh'], Mm)
            for c in nd.get('children', []):
                walk(c, nprim, Mn, False)
        heavy_ok = '_building_' not in p.GetPath().pathString and 'building' not in p.GetName()
        def emit(mi, Mm):
                mesh = j['meshes'][mi]
                prs = [pr for pr in mesh['primitives'] if pr.get('mode', 4) == 4 and 'POSITION' in pr['attributes']]
                ntri = sum((j['accessors'][pr['indices']]['count'] if 'indices' in pr else j['accessors'][pr['attributes']['POSITION']]['count']) // 3
                           for pr in prs)
                if heavy_ok and ntri > PROP_ABOVE:              # heavy prop (trees, detailed vehicles): decimate once per mesh,
                    key = (g, mi)                                     # untextured in the mean colour of its dominant material
                    if key not in decim:
                        import fast_simplification as fs
                        P, F, cnt = [], [], []
                        for pr in prs:
                            pos = accessor(j, buf, pr['attributes']['POSITION']).astype(float)
                            idx = (accessor(j, buf, pr['indices']).reshape(-1, 3) if 'indices' in pr else np.arange(len(pos)).reshape(-1, 3)).astype(np.int64)
                            F.append(idx + sum(len(x) for x in P)); P.append(pos); cnt.append((len(idx), pr.get('material', -1)))
                        V, inv = np.unique(np.concatenate(P).round(5), axis=0, return_inverse=True)
                        Fw = inv.reshape(-1)[np.concatenate(F)].reshape(-1, 3)
                        Vs, Fs = fs.simplify(V.astype(np.float32), Fw.astype(np.int32), target_reduction=1 - PROP_TO / len(Fw))
                        col = np.zeros(3); wsum = 0.0                 # flat colour = triangle-weighted mean of (factor x texture mean)
                        for n_t, mid in cnt:                          # over ALL primitives (the dominant one alone gave white cars / trees)
                            mat = j['materials'][mid] if mid >= 0 else {}
                            c, ti = base_color(mat); c = np.array(c, float)
                            if ti is not None and tex_source(j['textures'][ti['index']]) is not None:
                                c = c * tex_mean(j, buf, tex_source(j['textures'][ti['index']]))
                            col += n_t * c; wsum += n_t
                        info = dict(tex=None, color=(col / max(wsum, 1)).tolist(), kind='glb', scale=[1, 1], offset=[0, 0])
                        decim[key] = (Vs.astype(float), Fs.astype(np.int64), add_mat(f'flat:{g}:{mi}', info))
                    Vs, Fs, mk = decim[key]
                    Pw = (np.c_[Vs, np.ones(len(Vs))] @ Mm)[:, :3] * mpu
                    T.append(Pw[Fs[:, ::-1] if np.linalg.det(Mm[:3, :3]) < 0 else Fs].astype(np.float32))
                    UV.append(np.zeros((len(Fs), 3, 2), np.float32)); M.append(np.full(len(Fs), mk, np.int32))
                    nonlocal_counts['decimated'] += 1
                    return
                for pi, pr in enumerate(mesh['primitives']):
                    if pr.get('mode', 4) != 4 or 'POSITION' not in pr['attributes']:
                        continue
                    at = pr['attributes']; pos = accessor(j, buf, at['POSITION']).astype(float)
                    idx = (accessor(j, buf, pr['indices']).reshape(-1, 3) if 'indices' in pr else np.arange(len(pos)).reshape(-1, 3)).astype(np.int64)
                    mat = j['materials'][pr['material']] if 'material' in pr else {}
                    col, ti = base_color(mat)
                    if mat.get('extensions', {}).get('KHR_materials_transmission', {}).get('transmissionFactor', 0) >= 0.5:
                        info = dict(tex=None, color=[0.08, 0.09, 0.1], kind='glass', scale=[1, 1], offset=[0, 0]); uv = None
                    else:
                        info = dict(tex=None, color=col, kind='glb', scale=[1, 1], offset=[0, 0]); uv = None
                        if ti is not None:
                            src = tex_source(j['textures'][ti['index']]); ext = ti.get('extensions', {}).get('KHR_texture_transform', {})
                            tcn = f"TEXCOORD_{ext.get('texCoord', ti.get('texCoord', 0))}"
                            if src is not None and tcn in at and 'bufferView' in j['images'][src]:
                                info['tex'] = ('glb', g, src); uv = uv_xform(accessor(j, buf, at[tcn]), ext)
                    Pw = (np.c_[pos, np.ones(len(pos))] @ Mm)[:, :3] * mpu
                    if np.linalg.det(Mm[:3, :3]) < 0:
                        idx = idx[:, ::-1]
                    T.append(Pw[idx].astype(np.float32))
                    UV.append((uv[idx] if uv is not None else np.zeros((len(idx), 3, 2))).astype(np.float32))
                    key = f'glb:{g}:{pr.get("material", -1)}'
                    M.append(np.full(len(idx), add_mat(key, info), np.int32))
        t_before = sum(len(t) for t in T)
        if len(roots) == 1:
            walk(roots[0], p, None, True)
        else:                                                           # several roots: the prim is a wrapper
            for r in roots:
                walk(r, p, Wp, False)
        n_glb += 1
        nv = lambda i: sum(j['accessors'][pr['attributes']['POSITION']]['count'] for pr in j['meshes'][i]['primitives'])
        by_name = {}                                                  # mesh names, node names (-> their mesh), str- and byte-sanitised
        for i, m in enumerate(j['meshes']):
            for f in (san, san_b):
                by_name.setdefault(f(m.get('name', f'mesh_{i}')), i)
        for nd in j['nodes']:
            if 'mesh' in nd and nd.get('name'):
                for f in (san, san_b):
                    by_name.setdefault(f(nd['name']), nd['mesh'])
        for c in dups.get(p.GetPath(), []):
            npts = len(c.GetAttribute('points').Get() or [])        # name = sanitised mesh name + 'NN' or '_NN'; same vertex count
            cand = [i for nm, i in sorted(by_name.items(), key=lambda x: -len(x[0])) if c.GetName().startswith(nm) and npts == nv(i)]
            if not cand:                                              # last resort: the one mesh of the asset with this vertex count
                cand = [i for i in range(len(j['meshes'])) if nv(i) == npts]
                cand = cand if len(cand) == 1 else []
            if not cand:
                print('  unmatched instance', c.GetPath(), npts); n_unmatched += 1; continue
            mi = cand[0]
            emit(mi, world(c)); n_dup += 1
        asset_tris[re.sub(r'_[0-9a-f]{32}.*', '', p.GetName())] += sum(len(t) for t in T) - t_before

    T = np.concatenate(T); UV = np.concatenate(UV); M = np.concatenate(M)
    for i, mi_ in enumerate(mats):                                    # terrain world projection + USD uv transforms (as convert_usd)
        sel = M == i
        if mi_['kind'] == 'terrain':                                  # MDL materials here also cover walls: project along the
            t = T[sel]                                                # face's dominant axis (xy floors, xz / yz walls)
            n = np.abs(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]))
            ax = np.where(n[:, 2] >= np.maximum(n[:, 0], n[:, 1]), 2, np.where(n[:, 0] > n[:, 1], 0, 1))
            keep = {0: [1, 2], 1: [0, 2], 2: [0, 1]}
            uv = np.empty(t.shape[:2] + (2,), np.float32)
            for a, kk in keep.items():
                uv[ax == a] = t[ax == a][..., kk] / CU.GROUND_TILE
            UV[sel] = uv
        elif mi_['kind'] != 'glb' and (mi_.get('scale') != [1.0, 1.0] or mi_.get('offset') != [0.0, 0.0]):
            UV[sel] = UV[sel] * np.float32(mi_['scale']) + np.float32(mi_['offset'])
    out_mats = []
    glb_bufs = {}
    for mi_ in mats:
        rec = dict(color=[float(c) for c in mi_['color'][:3]], kind=mi_['kind'], tex=None)
        src = mi_['tex']
        if src:
            k = src if isinstance(src, str) else f'{src[1]}#{src[2]}'
            if k not in tex_ids:
                try:
                    if isinstance(src, str):
                        im = Image.open(src)
                    else:
                        _, g, ii = src
                        if g not in glb_bufs:
                            glb_bufs = {g: read_glb(g)}
                        j, buf = glb_bufs[g]; bv = j['bufferViews'][j['images'][ii]['bufferView']]; o = bv.get('byteOffset', 0)
                        im = Image.open(io.BytesIO(buf[o:o + bv['byteLength']]))
                    im = im.convert('RGB'); im.thumbnail((TEX_MAX, TEX_MAX))
                    fn = f'{len(tex_ids):04d}.jpg'; im.save(os.path.join(out, 'textures', fn), quality=90)
                    tex_ids[k] = (fn, (np.asarray(im, np.float32) / 255).reshape(-1, 3).mean(0).tolist())
                except Exception as e:                                # noqa: BLE001
                    print('  texture failed', k[-80:], e); tex_ids[k] = (None, None)
            fn, mean = tex_ids[k]
            if mi_.get('flat'):                                       # decimated prop: flat colour = base factor x texture mean
                if mean:
                    rec['color'] = [float(a * b) for a, b in zip(mean, rec['color'])]
            else:
                rec['tex'] = fn
        out_mats.append(rec)
    np.savez_compressed(os.path.join(out, 'geom.npz'), tri=T, uv=UV, mat=M)
    json.dump(out_mats, open(os.path.join(out, 'materials.json'), 'w'), indent=0)
    print('  heaviest GLB assets (tris):', [(k[:40], v) for k, v in asset_tris.most_common(5)], flush=True)
    lo, hi = T.reshape(-1, 3).min(0), T.reshape(-1, 3).max(0)
    print(f'{name}: {len(T)} tris ({n_native} native meshes, {n_glb} GLB assets, {n_dup} GLB mesh instances, {n_unmatched} unmatched, {nonlocal_counts["decimated"]} heavy prop meshes decimated), {len(out_mats)} materials, {len(tex_ids)} textures, '
          f'extent {(hi - lo).round(1)} m', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('scene'); ap.add_argument('out_root'); ap.add_argument('--name')
    a = ap.parse_args()
    main(a.scene, a.out_root, a.name or os.path.basename(os.path.dirname(os.path.abspath(a.scene).rstrip('/'))))
