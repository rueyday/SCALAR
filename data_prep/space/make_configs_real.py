"""REALISTIC SISIFOS configs for the space cell (2026-11-24, Ruey: "make it as realistic as possible and remake the query and
reference map").  Same models, passes and trajectory / sun seeds as make_configs.py (so each pass flies the same tumble), with
every SISIFOS realism feature on:
  * Earth + clouds + atmosphere rendered (earth_mode on; SISIFOS's Earth scale / distance scaling);
  * passes A and C = EARTH-VIEW: data_prep/space/earthview.py raises the chaser above the target (elevation U(35,70) deg), so
    the Earth fills part or all of the background; passes B and D keep SISIFOS's level chaser (stars / Milky Way behind,
    Earth at most at the frame edge).  Sun from the illumination seed in all passes (Earth day or night side).
    SISIFOS's EARTH_BACKGROUND_ENABLE is NOT used: it put the chaser below the target looking up (LOS 81-87 deg up);
  * stars on (16k NASA starmap -- the only one installed);
  * motion blur from the exposure time (enable_blur), fog-glow glare (enable_glare), lens flare at the SISIFOS default;
  * Cycles 32 spp (SISIFOS's "high quality" setting; was 16), denoised (blender_denoise.py, applied at render time);
  * 10 Hz x 40 s = 400 frames (Ruey 2026-11-24: 10 Hz lossless storage; the old cell used 20 Hz).
Frames are stored UNMASKED and noise-free with a 1-bit target mask (render_store.py); masking / sensor noise are chosen at
query-map construction (sisifos_to_tum.py --noise exists; SISIFOS's own noise_strength is not wired into its renderer).

    python data_prep/space/make_configs_real.py --passes A,B,C,D --tag real
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_configs import make, R

EARTH_VIEW = ("A", "C")      # earthview.py is run on these configs after generation


def make_real(model, pas, hz=10.0):
    c = make(model, pas, hz=hz, spp=32)
    b = c["base_config"]
    b["setup"].update(earth_mode="on", stars_mode="on", enable_blur="on", enable_glare="on")
    b["trajectory"].update(EARTH_BACKGROUND_ENABLE=False, SUN_ALIGN_ENABLE=False)
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="")
    ap.add_argument("--passes", default="A,B,C,D")
    ap.add_argument("--tag", default="real")
    a = ap.parse_args()
    models = a.models.split(",") if a.models else sorted(
        f[:-4] for f in os.listdir(f"{R}/test_data/space/models") if f.endswith(".npz"))
    out = f"{R}/data_prep/space/configs/{a.tag}"
    os.makedirs(out, exist_ok=True)
    for m in models:
        for p in a.passes.split(","):
            json.dump(make_real(m, p), open(f"{out}/{m}__{p}.json", "w"), indent=1)
    print(len(models) * len(a.passes.split(",")), "configs ->", out)


if __name__ == "__main__":
    main()
