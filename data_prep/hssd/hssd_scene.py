#!/usr/bin/env python3
"""HSSD (hssd-hab) scene assembly for the rendered-SLAM pipeline (2026-11-30, Ruey: "start the HSSD builder").
A scene = stages/<id>.glb + object_instances (objects/<c>/<hash>.glb, objects/openings/<id>.glb, objects/decomposed/<h>/<h>_part_k.glb)
placed by translation / rotation (wxyz) / non_uniform_scale, Y-up -> converted to the pipeline's Z-up (x, y, z) -> (x, -z, y).
trimesh cannot read these GLBs correctly (object textures are KTX2 / KHR_texture_basisu -> black; stage UVs use KHR_texture_transform),
so this is a small glTF reader: node hierarchy, triangle primitives, POSITION / NORMAL / TEXCOORD_n, baseColorFactor, baseColorTexture
with KHR_texture_transform applied to the UVs, images jpeg / png / ktx2 (basisu -unpack -etc1_only, level 0) cached as JPEG by content
hash in ~/hssd_tex. Each object / stage is parsed once into ~/hssd_cache/<key>.pkl (prims in the asset frame).
    prims(scene_id) -> list of dict(pos (n,3) f32 world z-up, nrm (n,3) f32, idx (m,3) u32, uv (n,2) f32 | None, tex path | None, color (4,))
"""
import glob, hashlib, io, json, os, pickle, shutil, struct, subprocess, tempfile
import numpy as np

D = os.path.expanduser('~/datasets/hssd/hssd-hab')
TEX = os.path.expanduser('~/hssd_tex')
CACHE = os.path.expanduser('~/hssd_cache')
BASISU = os.path.expanduser('~/local_deps/basis_universal/bin/basisu')
FLIP_KTX = os.environ.get('HSSD_FLIP_KTX', '0') == '1'
YUP2ZUP = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], float)
CT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
NC = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT4': 16}


def sid(scene):
    return 'hs' + scene[-9:]                                         # 11 characters, unique over the 168 scenes (pack splits by [:11])


def scenes():
    return sorted(os.path.basename(f).split('.')[0] for f in glob.glob(f'{D}/scenes/*.scene_instance.json'))


def read_glb(p):
    f = open(p, 'rb').read()
    L = struct.unpack('<I', f[12:16])[0]; j = json.loads(f[20:20 + L]); o = 20 + L
    return j, (f[o + 8:o + 8 + struct.unpack('<I', f[o:o + 4])[0]] if o < len(f) else b'')


def accessor(j, buf, i):
    a = j['accessors'][i]; n = NC[a['type']]; dt = np.dtype(CT[a['componentType']])
    if 'bufferView' not in a:
        return np.zeros((a['count'], n), np.float32)
    bv = j['bufferViews'][a['bufferView']]; off = bv.get('byteOffset', 0) + a.get('byteOffset', 0)
    stride = bv.get('byteStride', 0) or n * dt.itemsize
    raw = np.frombuffer(buf, np.uint8, count=stride * (a['count'] - 1) + n * dt.itemsize, offset=off)
    x = np.lib.stride_tricks.as_strided(raw, (a['count'], n * dt.itemsize), (stride, 1)).copy().view(dt).reshape(a['count'], n)
    if a.get('normalized') and dt.kind in 'iu':
        x = x.astype(np.float32) / np.iinfo(dt).max
    return x


def node_matrix(nd):
    if 'matrix' in nd:
        return np.array(nd['matrix'], float).reshape(4, 4).T
    from scipy.spatial.transform import Rotation
    M = np.eye(4)
    if 'rotation' in nd:
        M[:3, :3] = Rotation.from_quat(nd['rotation']).as_matrix()          # glTF quaternion = x y z w
    M[:3, :3] = M[:3, :3] * np.array(nd.get('scale', [1, 1, 1]))[None]
    M[:3, 3] = nd.get('translation', [0, 0, 0])
    return M


def image(j, buf, i):
    """-> path of the cached JPEG for glTF image i."""
    im = j['images'][i]; bv = j['bufferViews'][im['bufferView']]; o = bv.get('byteOffset', 0)
    data = buf[o:o + bv['byteLength']]
    out = f'{TEX}/{hashlib.sha1(data).hexdigest()}.jpg'
    if os.path.exists(out):
        return out
    from PIL import Image
    if im.get('mimeType') == 'image/ktx2':
        tmp = tempfile.mkdtemp(prefix='ktx_')
        try:
            open(f'{tmp}/t.ktx2', 'wb').write(data)
            subprocess.run([BASISU, '-unpack', '-no_ktx', '-etc1_only', 't.ktx2'], cwd=tmp, check=True, capture_output=True)
            pim = Image.open(f'{tmp}/t_unpacked_rgb_ETC1_RGB_level_0_face_0_layer_0000.png').convert('RGB')
        finally:
            shutil.rmtree(tmp)
        if FLIP_KTX:
            pim = pim.transpose(Image.FLIP_TOP_BOTTOM)
    else:
        pim = Image.open(io.BytesIO(data)).convert('RGB')
    os.makedirs(TEX, exist_ok=True)
    pim.save(out + '.tmp.jpg', 'JPEG', quality=92); os.replace(out + '.tmp.jpg', out)
    return out


def uv_xform(uv, ext):
    """KHR_texture_transform: uv' = T(offset) R(rotation) S(scale) uv."""
    if not ext:
        return uv
    s = np.array(ext.get('scale', [1, 1]), float); r = float(ext.get('rotation', 0)); o = np.array(ext.get('offset', [0, 0]), float)
    c, sn = np.cos(r), np.sin(r)
    M = np.array([[c, sn], [-sn, c]]) @ np.diag(s)
    return (uv.astype(float) @ M.T + o).astype(np.float32)


def parse(p):
    """GLB -> prims in the asset frame (cached)."""
    key = hashlib.sha1(os.path.relpath(p, D).encode()).hexdigest()
    cp = f'{CACHE}/{key}.pkl'
    if os.path.exists(cp):
        return pickle.load(open(cp, 'rb'))
    j, buf = read_glb(p)
    out = []
    def walk(ni, P):
        nd = j['nodes'][ni]; M = P @ node_matrix(nd)
        if 'mesh' in nd:
            for pr in j['meshes'][nd['mesh']]['primitives']:
                if pr.get('mode', 4) != 4 or 'POSITION' not in pr['attributes']:
                    continue
                at = pr['attributes']
                pos = accessor(j, buf, at['POSITION']).astype(float)
                idx = (accessor(j, buf, pr['indices']).reshape(-1, 3) if 'indices' in pr else np.arange(len(pos)).reshape(-1, 3)).astype(np.uint32)
                nrm = accessor(j, buf, at['NORMAL']).astype(float) if 'NORMAL' in at else None
                mat = j['materials'][pr['material']] if 'material' in pr else {}
                pbr = mat.get('pbrMetallicRoughness', {})
                color = np.array(pbr.get('baseColorFactor', [1, 1, 1, 1]), np.float32)
                tex = uv = None; ti = pbr.get('baseColorTexture')
                if ti is not None:
                    t = j['textures'][ti['index']]
                    src = t.get('source', t.get('extensions', {}).get('KHR_texture_basisu', {}).get('source'))
                    ext = ti.get('extensions', {}).get('KHR_texture_transform', {})
                    tc = f"TEXCOORD_{ext.get('texCoord', ti.get('texCoord', 0))}"
                    if src is not None and tc in at:
                        tex = image(j, buf, src); uv = uv_xform(accessor(j, buf, at[tc]), ext)
                if 'COLOR_0' in at and tex is None:                         # vertex colours: mean as a flat colour
                    c = accessor(j, buf, at['COLOR_0']).astype(np.float32)
                    color = color * np.r_[c[:, :3].mean(0), 1].astype(np.float32)
                Pw = (M[:3, :3] @ pos.T).T + M[:3, 3]
                if nrm is not None:
                    Ni = np.linalg.inv(M[:3, :3]).T; nrm = (Ni @ nrm.T).T; nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
                if np.linalg.det(M[:3, :3]) < 0:
                    idx = idx[:, ::-1].copy()
                out.append(dict(pos=Pw.astype(np.float32), nrm=None if nrm is None else nrm.astype(np.float32), idx=idx,
                                uv=uv, tex=tex, color=color))
        for c in nd.get('children', []):
            walk(c, M)
    sc = j.get('scenes', [{'nodes': list(range(len(j['nodes'])))}])[j.get('scene', 0)]
    for ni in sc['nodes']:
        walk(ni, np.eye(4))
    os.makedirs(CACHE, exist_ok=True)
    pickle.dump(out, open(cp + '.tmp', 'wb')); os.replace(cp + '.tmp', cp)
    return out


_INDEX = None
def asset_path(name):
    """object template name -> its render GLB."""
    global _INDEX
    if _INDEX is None:
        _INDEX = {}
        for f in glob.glob(f'{D}/objects/**/*.glb', recursive=True):
            b = os.path.basename(f)[:-4]
            if not b.endswith(('.collider', '.filteredSupportSurface')):
                _INDEX[b] = f
    return _INDEX.get(name)


def instance_matrix(o):
    from scipy.spatial.transform import Rotation
    w, x, y, z = o.get('rotation', [1, 0, 0, 0])
    M = np.eye(4); M[:3, :3] = Rotation.from_quat([x, y, z, w]).as_matrix() * np.array(o.get('non_uniform_scale', [1, 1, 1]))[None]
    M[:3, 3] = o.get('translation', [0, 0, 0])
    return M


def prims(scene, with_objects=True):
    d = json.load(open(f'{D}/scenes/{scene}.scene_instance.json'))
    st = d['stage_instance']['template_name'].split('/')[-1]
    items = [(f'{D}/stages/{st}.glb', np.eye(4))]
    missing = 0
    if with_objects:
        for o in d.get('object_instances', []):
            p = asset_path(o['template_name'])
            if p is None:
                missing += 1; continue
            items.append((p, instance_matrix(o)))
    out = []
    for p, M in items:
        W = YUP2ZUP @ M; Ni = np.linalg.inv(W[:3, :3]).T; flip = np.linalg.det(W[:3, :3]) < 0
        for q in parse(p):
            r = dict(q)
            r['pos'] = ((W[:3, :3] @ q['pos'].T).T + W[:3, 3]).astype(np.float32)
            if q['nrm'] is not None:
                n = (Ni @ q['nrm'].T).T; r['nrm'] = (n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)).astype(np.float32)
            if flip:
                r['idx'] = q['idx'][:, ::-1].copy()
            out.append(r)
    prims.missing = missing
    return out


def merged(ps):
    """-> (V, F) of all prims (for raycasting / crease references)."""
    V, F, o = [], [], 0
    for p in ps:
        V.append(p['pos']); F.append(p['idx'].astype(np.int64) + o); o += len(p['pos'])
    return np.concatenate(V).astype(float), np.concatenate(F)


def pyrender_scene(ps, tex_max, pyrender, ambient=0.25):
    """Lit scene (HSSD has no baked lighting): one material per texture image / flat colour, normals from the GLB (computed if absent)."""
    from PIL import Image
    sc = pyrender.Scene(ambient_light=[ambient] * 3, bg_color=[0, 0, 0])
    cache = {}
    for p in ps:
        key = p['tex'] if p['tex'] is not None else tuple(np.round(p['color'], 3))
        if key not in cache:
            if p['tex'] is not None:
                im = Image.open(p['tex']).convert('RGB')
                if max(im.size) > tex_max:
                    im = im.resize((min(im.size[0], tex_max), min(im.size[1], tex_max)), 1)
                cache[key] = pyrender.MetallicRoughnessMaterial(
                    baseColorTexture=pyrender.Texture(source=np.asarray(im), source_channels='RGB'),
                    baseColorFactor=list(p['color'][:3]) + [1.0], metallicFactor=0.0, roughnessFactor=1.0, doubleSided=True)
            else:
                cache[key] = pyrender.MetallicRoughnessMaterial(baseColorFactor=list(p['color'][:3]) + [1.0], metallicFactor=0.0,
                                                                roughnessFactor=1.0, doubleSided=True)
        nrm = p['nrm']
        if nrm is None:
            import trimesh
            nrm = trimesh.Trimesh(p['pos'], p['idx'], process=False).vertex_normals.astype(np.float32)
        sc.add(pyrender.Mesh([pyrender.Primitive(positions=p['pos'], normals=nrm, indices=p['idx'], texcoord_0=p['uv'],
                                                 material=cache[key])]))
    return sc
