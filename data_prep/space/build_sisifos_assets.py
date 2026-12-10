"""Build SISIFOS assets for the spacecraft cell (run INSIDE Blender).

    blender -b -P data_prep/space/build_sisifos_assets.py -- \
        --glb_dir ~/SISIFOS/assets/models_nasa --sisifos ~/SISIFOS \
        --mesh_out test_data/space/models --size 10

Writes, under <sisifos>/assets/:
  spacecraft_space.blend   one RF_<label> root per model.  Every mesh is BAKED
                           into the RF frame (world transform applied to the
                           vertex data, children at identity, root at identity),
                           so the RF frame IS the metric body frame G and the
                           exported mesh below is exactly what gets rendered.
  scene.blend              Camera + Sun only (split from Earth.blend)
  earth_only.blend         Earth + Clouds + Atmo only
and per model <mesh_out>/<label>.npz with `vertices` (V,3) / `faces` (F,3) in G,
plus per-face `metallic` / `roughness` (NASA GLBs leave these at defaults --
their look lives in textures) and `part` = (object, material slot) id, which
the flash-LiDAR simulator uses to give each part one surface class.

Normalization: centre = vertex mean (SISIFOS's own convention), scale so the
largest bounding-box side is --size metres (the NASA GLBs use arbitrary units,
1e-3 .. 2.6e4).  Every target mesh gets pass_index 1, because SISIFOS masks
images with `seg == 1` and its own builder numbers mesh parts 1..k (which would
mask out all but one part).
"""
import argparse
import json
import os
import re
import sys

import bpy
import numpy as np
from mathutils import Matrix

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
ap = argparse.ArgumentParser()
ap.add_argument("--glb_dir", required=True)
ap.add_argument("--sisifos", required=True)
ap.add_argument("--mesh_out", required=True)
ap.add_argument("--size", type=float, default=10.0)
args = ap.parse_args(argv)
ASSETS = os.path.join(os.path.expanduser(args.sisifos), "assets")
os.makedirs(args.mesh_out, exist_ok=True)


def label_of(fname):
    s = os.path.splitext(os.path.basename(fname))[0]
    s = re.sub(r"\(([A-Z])\)", r"\1", s)            # "Aura (A)" -> "Aura A"
    s = re.sub(r"\([^)]*\)", "", s)                  # drop other parentheses
    return re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_")


def mat_params(mat):
    """(metallic, roughness) of a material's Principled BSDF (constant inputs;
    textures are ignored).  Missing material -> diffuse (0, 0.5)."""
    if mat is None or not mat.use_nodes:
        return 0.0, 0.5
    for n in mat.node_tree.nodes:
        if n.type == "BSDF_PRINCIPLED":
            return float(n.inputs["Metallic"].default_value), float(n.inputs["Roughness"].default_value)
    return 0.0, 0.5


def world_tris(objs, with_mat=False):
    dg = bpy.context.evaluated_depsgraph_get()
    V, F, MR, PID, off, npart = [], [], [], [], 0, 0
    for o in objs:
        oe = o.evaluated_get(dg)
        me = oe.to_mesh()
        me.calc_loop_triangles()
        v = np.array([(oe.matrix_world @ x.co)[:] for x in me.vertices], float)
        f = np.array([t.vertices[:] for t in me.loop_triangles], int).reshape(-1, 3)
        if len(v) and len(f):
            V.append(v)
            F.append(f + off)
            off += len(v)
            if with_mat:
                mats = [mat_params(s.material) for s in oe.material_slots] or [(0.0, 0.5)]
                mi = np.array([min(t.material_index, len(mats) - 1) for t in me.loop_triangles], int)
                MR.append(np.array(mats)[mi])
                PID.append(npart + mi)
                npart += len(mats)
        oe.to_mesh_clear()
    if with_mat:
        return np.concatenate(V), np.concatenate(F), np.concatenate(MR), np.concatenate(PID)
    return np.concatenate(V), np.concatenate(F)


# ── scene.blend / earth_only.blend from Earth.blend ───────────────────────────
earth_src = os.path.join(ASSETS, "Earth.blend")
bpy.ops.wm.open_mainfile(filepath=earth_src)
for n in ("Earth", "Clouds", "Atmo"):
    bpy.data.objects.remove(bpy.data.objects[n], do_unlink=True)
bpy.context.scene.camera = bpy.data.objects["Camera"]
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(ASSETS, "scene.blend"))
bpy.ops.wm.open_mainfile(filepath=earth_src)
for n in ("Camera", "Sun"):
    bpy.data.objects.remove(bpy.data.objects[n], do_unlink=True)
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(ASSETS, "earth_only.blend"))

# ── spacecraft models ─────────────────────────────────────────────────────────
bpy.ops.wm.read_factory_settings(use_empty=True)
coll = bpy.context.scene.collection
info = {}
for fn in sorted(f for f in os.listdir(args.glb_dir) if f.lower().endswith(".glb")):
    lab = label_of(fn)
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=os.path.join(args.glb_dir, fn))
    new = [o for o in bpy.data.objects if o not in before]
    meshes = [o for o in new if o.type == "MESH"]
    V, F = world_tris(meshes)
    com = V.mean(0)
    ext = V.max(0) - V.min(0)
    sc = args.size / float(ext.max())
    M = Matrix.Scale(sc, 4) @ Matrix.Translation(-1.0 * __import__("mathutils").Vector(com))

    rf = bpy.data.objects.new(f"RF_{lab}", None)
    rf.empty_display_size = 0.0
    rf.hide_viewport = True
    rf.hide_render = True
    coll.objects.link(rf)
    for o in meshes:
        if o.data.users > 1:
            o.data = o.data.copy()
        mw = o.matrix_world.copy()
        o.parent = None
        o.data.transform(M @ mw)
        o.matrix_world = Matrix.Identity(4)
        o.parent = rf
        o.matrix_parent_inverse = Matrix.Identity(4)
        o.pass_index = 1
    for o in new:
        if o.type != "MESH":
            bpy.data.objects.remove(o, do_unlink=True)
    bpy.context.view_layer.update()

    Vg, Fg, MRg, PIDg = world_tris(meshes, with_mat=True)   # now in G (rf at identity)
    np.savez_compressed(os.path.join(args.mesh_out, f"{lab}.npz"),
                        vertices=Vg.astype(np.float64), faces=Fg.astype(np.int64),
                        metallic=MRg[:, 0].astype(np.float32), roughness=MRg[:, 1].astype(np.float32),
                        part=PIDg.astype(np.int32),
                        src=fn, scale_from_glb=sc, com_glb=com)
    e = Vg.max(0) - Vg.min(0)
    info[f"RF_{lab}"] = {"src": fn, "faces": int(len(Fg)), "extent": e.tolist(), "scale": sc}
    print(f"[build] RF_{lab:40s} faces {len(Fg):7d} ext {np.round(e, 2)}", flush=True)

bpy.ops.file.pack_all()
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(ASSETS, "spacecraft_space.blend"))
with open(os.path.join(args.mesh_out, "models.json"), "w") as f:
    json.dump(info, f, indent=1)
print("[build] done", len(info), "models", flush=True)
