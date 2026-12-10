"""Blender startup hook for SISIFOS renders (2026-11-24): turn on Cycles denoising (OptiX, on the GPU) after SISIFOS opens its
scene.  SISIFOS has no denoise option; path-tracing noise is not camera noise (sensor noise is modelled later, at query-map
construction) and noisy frames do not fit on disk losslessly.  Run as:  blender -b -P blender_denoise.py -P main.py -- ..."""
import bpy
from bpy.app.handlers import persistent


@persistent
def _denoise(*_):
    for sc in bpy.data.scenes:
        sc.cycles.use_denoising = True
        try:
            sc.cycles.denoiser = "OPTIX"
        except TypeError:
            sc.cycles.denoiser = "OPENIMAGEDENOISE"
        sc.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"


bpy.app.handlers.load_post.append(_denoise)
bpy.app.handlers.render_pre.append(_denoise)
