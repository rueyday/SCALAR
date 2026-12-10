"""SISIFOS sweep configs for the spacecraft cell: one config per (model, pass).

    python data_prep/space/make_configs.py --models Landsat_8,Aura_A --passes A,B --tag pilot

A pass is an independent inspection: its own trajectory seed (initial tumble
axis/rate, chaser orbit phase) AND its own illumination seed (sun direction), so
pass A vs pass B differ in both viewpoint coverage and lighting -- that is the
mono -> mono (cross-pass) case.

Fixed settings (chosen in the 2026-10-08 pilot, see test_data/space/README.md):
  1024x1024, 50 mm on a 36 mm sensor (fx 1422 px, 39.6 deg FOV), Cycles 16 spp,
  target range R0 20 m, 40 s at 20 Hz, Earth off, stars on (masked anyway),
  pointing_offset_G = 0 (target-centred; SISIFOS's offset exists to break
  degeneracy for NON-tumbling targets and swings the target off-frame here),
  MIN_F2F_PX_MED = 0 (SISIFOS's translational-parallax gate ignores the target's
  own rotation, which is what gives a tumbling target its parallax).
"""
import argparse
import json
import os
import zlib

R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BASE = os.path.expanduser("~/SISIFOS/configs/test_integral.json")


def seed_of(*parts):
    return zlib.crc32("|".join(parts).encode()) & 0x7FFFFFFF


def make(model, pas, hz=20.0, tend=40.0, r0=20.0, res=1024, focal=50.0, spp=16):
    c = json.load(open(BASE))
    b = c["base_config"]
    b["scene_blend_path"] = "assets/scene.blend"
    b["objects"]["Target"]["blend_path"] = "assets/spacecraft_space.blend"
    b["objects"]["Earth"]["blend_path"] = "assets/earth_only.blend"
    b["camera"].update(focal_length=focal, resolution=[res, res])
    b["render"].update(samples=spp)
    b["setup"].update(earth_mode="off", stars_mode="on")
    t = b["trajectory"]
    for k in ("m", "l", "w", "h"):
        t.pop(k, None)
    t.update(seed=seed_of(model, pas, "traj"), illumination_seed=seed_of(model, pas, "sun"),
             tend=tend, tstep=1.0 / hz, IMAGE_MAX_DT_S=1.0 / hz, R0_const=r0,
             MIN_F2F_PX_MED=0.0, pointing_offset_G=[0.0, 0.0, 0.0])
    b.update(save_depth=True, save_normals=False, save_optical_flow=False, save_segmentation=True,
             save_obj_poses=True, save_scene_plots=False, selected_model=f"RF_{model}"[:63],
             model_rotation_z_deg=0.0, frame_ids=None)
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="")
    ap.add_argument("--passes", default="A,B")
    ap.add_argument("--tag", default="v1")
    a = ap.parse_args()
    models = a.models.split(",") if a.models else sorted(
        f[:-4] for f in os.listdir(f"{R}/test_data/space/models") if f.endswith(".npz"))
    out = f"{R}/data_prep/space/configs/{a.tag}"
    os.makedirs(out, exist_ok=True)
    for m in models:
        for p in a.passes.split(","):
            json.dump(make(m, p), open(f"{out}/{m}__{p}.json", "w"), indent=1)
    print(len(models) * len(a.passes.split(",")), "configs ->", out)


if __name__ == "__main__":
    main()
