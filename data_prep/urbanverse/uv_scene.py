"""Load a converted UrbanVerse scene (convert_usd.py output) for rendering / reference building (torch5090 env)."""
import json, os
import numpy as np

ROOT = os.path.expanduser('~/datasets/urbanverse/conv')


def load(scene):
    d = scene if os.path.isdir(scene) else os.path.join(ROOT, scene)
    g = np.load(os.path.join(d, 'geom.npz'))
    return d, g['tri'], g['uv'], g['mat'], json.load(open(os.path.join(d, 'materials.json')))


def trimesh_of(tri):
    import trimesh
    V, inv = np.unique(tri.reshape(-1, 3), axis=0, return_inverse=True)
    return trimesh.Trimesh(V, inv.reshape(-1, 3), process=False)


def pyrender_scene(scene, pyrender, tex_max=1024, ambient=0.35, bg=(0.62, 0.70, 0.80), flip_v=False):
    """One primitive per material, flat-shaded normals per triangle, double sided; sky-coloured background."""
    from PIL import Image
    d, tri, uv, mat, mats = load(scene)
    sc = pyrender.Scene(ambient_light=[ambient] * 3, bg_color=list(bg) + [1.0])
    texcache = {}
    for i in np.unique(mat):
        mi = mats[i]; sel = mat == i
        P = tri[sel].reshape(-1, 3); U = uv[sel].reshape(-1, 2).copy()
        if flip_v:
            U[:, 1] = 1 - U[:, 1]
        n = np.cross(tri[sel][:, 1] - tri[sel][:, 0], tri[sel][:, 2] - tri[sel][:, 0])
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12; N = np.repeat(n, 3, 0).astype(np.float32)
        col = list(np.clip(mi['color'], 0, 1)) + [1.0]
        if mi['tex']:
            if mi['tex'] not in texcache:
                im = Image.open(os.path.join(d, 'textures', mi['tex'])).convert('RGB'); im.thumbnail((tex_max, tex_max))
                texcache[mi['tex']] = pyrender.Texture(source=np.asarray(im), source_channels='RGB')
            m = pyrender.MetallicRoughnessMaterial(baseColorTexture=texcache[mi['tex']], baseColorFactor=col, metallicFactor=0.0,
                                                   roughnessFactor=1.0, doubleSided=True)
        else:
            m = pyrender.MetallicRoughnessMaterial(baseColorFactor=col, metallicFactor=0.0, roughnessFactor=1.0, doubleSided=True)
        sc.add(pyrender.Mesh([pyrender.Primitive(positions=P.astype(np.float32), normals=N, texcoord_0=U.astype(np.float32),
                                                 indices=np.arange(len(P), dtype=np.uint32).reshape(-1, 3), material=m)]))
    return sc, tri
