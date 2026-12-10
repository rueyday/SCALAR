#!/usr/bin/env python3
"""UrbanVerse scene (Isaac Sim USD + MDL, UCLA-VAIL/UrbanVerse-Training-Scenes, CC-BY-4.0) -> compact textured triangle soup for the
rendered-SLAM pipeline (2026-12-02, Ruey: "Start preparing outdoor dataset").  Runs in ~/local_deps/usd_venv (usd-core, numpy, pillow,
fast-simplification; NOT the torch env):
    ~/local_deps/usd_venv/bin/python -I convert_usd.py SCENE_DIR OUT_DIR
Out: OUT_DIR/<scene>/geom.npz  tri (T,3,3) float32 world xyz (Z up, metres), uv (T,3,2) float32, mat (T,) int32
                               materials.json  [{tex: file | null, color: [r,g,b] linear 0-1, kind}]
                               textures/*.jpg  (base colour only, longest side <= TEX_MAX)
Materials: glTF-PBR objects (gltf/pbr.mdl: base_color_factor x baseColorTex with its scale/offset), OmniPBR (diffuse_texture /
diffuse_color_constant), UsdPreviewSurface (diffuseColor), the terrain MDLs (world-projected: uv = xy / GROUND_TILE, texture = the
first *diff*/*albedo*/*basecolor* texture_2d in the .mdl).  Glass (transmission >= 0.5) is rendered opaque dark grey.  Meshes with more
than SIMPLIFY_ABOVE triangles (props only, never buildings: motorcycles, benches, cars up to ~900k) are decimated to SIMPLIFY_TO and drawn untextured in the
mean colour of their texture.  Skipped: /Visuals (ray-caster debug), Plane prims (collision helpers), the Isaac grid ground.
"""
import json, os, re, sys
import numpy as np
from PIL import Image
from pxr import Usd, UsdGeom, UsdShade

TEX_MAX = 1024
GROUND_TILE = 2.0          # m per texture repeat for the world-projected terrain materials
SIMPLIFY_ABOVE, SIMPLIFY_TO = 150_000, 50_000


def tex_path(scene, a):
    p = a.resolvedPath or a.path
    if p and not os.path.isabs(p):
        p = os.path.join(scene, 'SubUSDs', p)
    return p if p and os.path.exists(p) else None


def mdl_texture(mdl):
    txt = open(mdl, errors='ignore').read()
    ts = re.findall(r'texture_2d\("([^"]+)"', txt)
    good = [t for t in ts if re.search(r'diff|albedo|basecolor|base_color|color', t, re.I) and not re.search(r'norm|rough|multi', t, re.I)]
    for t in good + [t for t in ts if not re.search(r'norm|rough|multi|height|ao', t, re.I)]:
        for base in (os.path.dirname(mdl), os.path.join(os.path.dirname(mdl), '..')):
            p = os.path.normpath(os.path.join(base, t))
            if os.path.exists(p):
                return p
    return None


def material_info(scene, mat):
    """-> dict(tex, color, kind, scale, offset)."""
    info = dict(tex=None, color=[0.6, 0.6, 0.6], kind='none', scale=[1.0, 1.0], offset=[0.0, 0.0])
    if not mat:
        return info
    for p in Usd.PrimRange(mat.GetPrim()):
        if p.GetTypeName() != 'Shader':
            continue
        sh = UsdShade.Shader(p); src_a = sh.GetSourceAsset('mdl'); src = src_a.path if src_a else ''
        src_res = src_a.resolvedPath if src_a and src_a.resolvedPath else ''   # CraftBench: MDLs live deep in the collected tree
        ins = {i.GetBaseName(): i.Get() for i in sh.GetInputs()}
        if src.endswith('gltf/pbr.mdl'):
            info['kind'] = 'gltf'
            if 'base_color_factor' in ins and ins['base_color_factor'] is not None:
                info['color'] = list(map(float, ins['base_color_factor']))
            if (ins.get('transmission_factor') or 0) >= 0.5:
                info.update(kind='glass', color=[0.08, 0.09, 0.1], tex=None); return info
            if p.GetName() == 'baseColorTex' and ins.get('texture') is not None:
                info['tex'] = tex_path(scene, ins['texture'])
                info['scale'] = list(map(float, ins.get('scale') or (1, 1))); info['offset'] = list(map(float, ins.get('offset') or (0, 0)))
        elif src.endswith('OmniPBR.mdl'):
            info['kind'] = 'omnipbr'
            if ins.get('diffuse_texture') is not None:
                info['tex'] = tex_path(scene, ins['diffuse_texture'])
            if ins.get('diffuse_color_constant') is not None:
                info['color'] = list(map(float, ins['diffuse_color_constant']))
        elif src.endswith('.mdl'):
            mdl = src_res or (os.path.join(scene, src) if not os.path.isabs(src) else src)
            info.update(kind='terrain', tex=mdl_texture(mdl) if os.path.exists(mdl) else None, color=[0.5, 0.5, 0.5])
        elif sh.GetIdAttr().Get() == 'UsdPreviewSurface' and ins.get('diffuseColor') is not None:
            info.update(kind='preview', color=list(map(float, ins['diffuseColor'])))
    return info


def main(scene, out_root):
    scene = os.path.abspath(scene); name = os.path.basename(scene.rstrip('/'))
    out = os.path.join(out_root, name); os.makedirs(os.path.join(out, 'textures'), exist_ok=True)
    st = Usd.Stage.Open(os.path.join(scene, 'World0.usd'))
    assert UsdGeom.GetStageUpAxis(st) == 'Z', UsdGeom.GetStageUpAxis(st)
    mpu = UsdGeom.GetStageMetersPerUnit(st); tc = Usd.TimeCode.Default(); xc = UsdGeom.XformCache(tc)
    mats, mat_key, tex_ids = [], {}, {}
    T, UV, M = [], [], []
    n_simpl = 0

    def mat_index(m):
        k = str(m.GetPath()) if m else None
        if k not in mat_key:
            mi = material_info(scene, m); mat_key[k] = len(mats); mats.append(mi)
        return mat_key[k]

    for p in Usd.PrimRange.Stage(st, Usd.TraverseInstanceProxies()):
        path = p.GetPath().pathString
        if path.startswith('/Visuals') or path.startswith('/World/ground'):
            continue
        if not p.IsA(UsdGeom.Mesh) or UsdGeom.Imageable(p).ComputeVisibility(tc) == 'invisible':
            continue
        m = UsdGeom.Mesh(p)
        pts = m.GetPointsAttr().Get(tc); fc = m.GetFaceVertexCountsAttr().Get(tc); fi = m.GetFaceVertexIndicesAttr().Get(tc)
        if pts is None or fc is None or len(fc) == 0:
            continue
        pts = np.asarray(pts, np.float64); fc = np.asarray(fc); fi = np.asarray(fi)
        Mw = np.asarray(xc.GetLocalToWorldTransform(p)); Pw = (np.c_[pts, np.ones(len(pts))] @ Mw)[:, :3] * mpu
        # fan triangulation over face-vertex corners
        start = np.r_[0, np.cumsum(fc)[:-1]]; nt = np.clip(fc - 2, 0, None)
        face = np.repeat(np.arange(len(fc)), nt); k = np.arange(nt.sum()) - np.repeat(np.cumsum(nt) - nt, nt)
        c0 = start[face]; corners = np.stack([c0, c0 + k + 1, c0 + k + 2], 1)                       # face-vertex corner ids
        tri = Pw[fi[corners]]
        pv = UsdGeom.PrimvarsAPI(p).GetPrimvar('st')
        uv = None
        if pv and pv.HasValue():
            v = np.asarray(pv.ComputeFlattened(tc), np.float32); interp = pv.GetInterpolation()
            if interp == 'faceVarying' and len(v) == len(fi):
                uv = v[corners]
            elif interp in ('vertex', 'varying') and len(v) == len(pts):
                uv = v[fi[corners]]
        if uv is None:
            uv = np.zeros((len(tri), 3, 2), np.float32)
        tm = np.full(len(tri), mat_index(UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial()[0]), np.int32)
        for sub in UsdGeom.Subset.GetGeomSubsets(m, 'face', 'materialBind'):
            idx = np.asarray(sub.GetIndicesAttr().Get(tc) or [], np.int64)
            sel = np.isin(face, idx)
            tm[sel] = mat_index(UsdShade.MaterialBindingAPI(sub.GetPrim()).ComputeBoundMaterial()[0])
        if len(tri) > SIMPLIFY_ABOVE and '_building_' not in path:   # heavy prop: decimate, drop texture (flat mean colour)
            import fast_simplification as fs
            V, inv = np.unique(tri.reshape(-1, 3).round(5), axis=0, return_inverse=True)
            F = inv.reshape(-1, 3)
            Vs, Fs = fs.simplify(V.astype(np.float32), F.astype(np.int32), target_reduction=1 - SIMPLIFY_TO / len(F))
            dom = np.bincount(tm).argmax(); key = f'flat:{dom}'
            if key not in mat_key:
                mi = dict(mats[dom]); mi['flat'] = True; mat_key[key] = len(mats); mats.append(mi)
            tri = Vs[Fs].astype(np.float64); uv = np.zeros((len(tri), 3, 2), np.float32); tm = np.full(len(tri), mat_key[key], np.int32)
            n_simpl += 1
        T.append(tri.astype(np.float32)); UV.append(uv.astype(np.float32)); M.append(tm)

    T = np.concatenate(T); UV = np.concatenate(UV); M = np.concatenate(M)
    # per-material UV transforms + terrain world projection
    for i, mi in enumerate(mats):
        sel = M == i
        if mi['kind'] == 'terrain':
            UV[sel] = T[sel][..., :2] / GROUND_TILE
        elif mi.get('scale') != [1.0, 1.0] or mi.get('offset') != [0.0, 0.0]:
            UV[sel] = UV[sel] * np.float32(mi['scale']) + np.float32(mi['offset'])
    # textures: copy base colour, resized; flat materials get the texture's mean colour
    out_mats = []
    for mi in mats:
        rec = dict(color=[float(c) for c in mi['color'][:3]], kind=mi['kind'], tex=None)
        if mi['tex']:
            src = mi['tex']
            if src not in tex_ids:
                try:
                    im = Image.open(src).convert('RGB'); im.thumbnail((TEX_MAX, TEX_MAX))
                    fn = f'{len(tex_ids):04d}.jpg'; im.save(os.path.join(out, 'textures', fn), quality=90)
                    tex_ids[src] = (fn, (np.asarray(im, np.float32) / 255).reshape(-1, 3).mean(0).tolist())
                except Exception as e:
                    print('texture failed', src, e); tex_ids[src] = (None, None)
            fn, mean = tex_ids[src]
            if mi.get('flat'):
                if mean:
                    rec['color'] = [float(a * b) for a, b in zip(mean, rec['color'])] if mi['kind'] == 'gltf' else mean
            else:
                rec['tex'] = fn
        out_mats.append(rec)
    np.savez_compressed(os.path.join(out, 'geom.npz'), tri=T, uv=UV, mat=M)
    json.dump(out_mats, open(os.path.join(out, 'materials.json'), 'w'), indent=0)
    lo, hi = T.reshape(-1, 3).min(0), T.reshape(-1, 3).max(0)
    print(f'{name}: {len(T)} tris, {len(out_mats)} materials ({sum(m["tex"] is not None for m in out_mats)} textured), '
          f'{len(tex_ids)} textures, {n_simpl} meshes decimated, extent {(hi - lo).round(1)} m', flush=True)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
