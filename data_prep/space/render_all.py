"""Render every config with SISIFOS, then convert to TUM sequences.

    python data_prep/space/render_all.py data_prep/space/configs/v1 --jobs 3 [--keep_raw]

Each job runs in its own working dir ~/SISIFOS/jobs/<name>/ (SISIFOS writes to
./renders/<minute timestamp>/ and reads ./modules/..., so parallel jobs in one
cwd would collide); `modules` is symlinked back to the SISIFOS checkout.
Output: test_data/space/seq/<model>__<pass>/ (see sisifos_to_tum.py), plus
render.log and the SISIFOS trajectory/config files copied into it.  The raw
render (unmasked PNGs, depth/seg PNG+NPZ, ~3 GB per sequence) is deleted after
a successful conversion unless --keep_raw.
"""
import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SIS = os.path.expanduser("~/SISIFOS")
BLENDER_PRE = []            # extra `-P script` run before SISIFOS's main.py (e.g. blender_denoise.py)
CONVERT_FLAGS = []          # e.g. ["--raw", "--noise"] for the realistic cell (set by --raw / --noise or by importers)
BLENDER = f"{SIS}/env/Blender_4.5/blender"
PY = sys.executable


def run(cfg, keep_raw):
    name = os.path.basename(cfg)[:-5]
    model = name.split("__")[0]
    seq = f"{R}/test_data/space/seq/{name}"
    if os.path.exists(f"{seq}/meta.json"):
        return name, "skip"
    job = f"{SIS}/jobs/{name}"
    shutil.rmtree(job, ignore_errors=True)
    os.makedirs(job)
    os.symlink(f"{SIS}/modules", f"{job}/modules")
    with open(f"{job}/render.log", "w") as log:
        rc = subprocess.call([BLENDER, "-b", *sum((["-P", p] for p in BLENDER_PRE), []), "-P", f"{SIS}/main.py", "--", "--sweep_config_path",
                              os.path.abspath(cfg)], cwd=job, stdout=log, stderr=subprocess.STDOUT)
    agents = glob.glob(f"{job}/renders/*/Config_1_RF_*/Agent_0") or \
        [d for d in glob.glob(f"{job}/renders/*/Config_1_RF_*") if os.path.isdir(d)]      # trajectory_type filepath
    if rc != 0 or len(agents) != 1:
        return name, f"RENDER FAILED rc={rc} (log {job}/render.log)"
    rc = subprocess.call([PY, f"{R}/data_prep/space/sisifos_to_tum.py", agents[0], seq,
                          "--mesh", f"{R}/test_data/space/models/{model}.npz", *CONVERT_FLAGS],
                         stdout=open(f"{job}/convert.log", "w"), stderr=subprocess.STDOUT)
    if rc != 0:
        return name, f"CONVERT FAILED (log {job}/convert.log)"
    for f in ("camera_traj.csv", "Config.yaml", "gtValues.txt"):
        if os.path.exists(f"{agents[0]}/{f}"):
            shutil.copy(f"{agents[0]}/{f}", f"{seq}/sisifos_{f}")
    shutil.copy(cfg, f"{seq}/sisifos_config.json")
    shutil.copy(f"{job}/render.log", f"{seq}/render.log")
    if not keep_raw:
        shutil.rmtree(job, ignore_errors=True)
    return name, "ok " + json.dumps(json.load(open(f"{seq}/meta.json"))["mask_cover_median"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cfg_dir")
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--keep_raw", action="store_true")
    a = ap.parse_args()
    cfgs = sorted(glob.glob(f"{a.cfg_dir}/*.json"))
    with ThreadPoolExecutor(a.jobs) as ex:
        for name, st in ex.map(lambda c: run(c, a.keep_raw), cfgs):
            print(f"{name}: {st}", flush=True)


if __name__ == "__main__":
    main()
