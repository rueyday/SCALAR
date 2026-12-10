"""Render and STORE the realistic space sequences once (2026-11-24, Ruey: "prepare the sequence ... get all the space dataset so
we don't need to run the heavy job again"; "10 Hz, lossless"). Query / reference map construction is a later, separate step.

Per sequence (= model x pass, configs from make_configs_real.py, 10 Hz x 40 s = 400 frames):
  1. passes A / C: Earth-view trajectory (earthview.py, one-frame SISIFOS run for SISIFOS's own trajectory);
  2. SISIFOS render, every realism feature on, Cycles OptiX-denoised (blender_denoise.py);
  3. sisifos_to_tum.py --raw --ext webp --mask: UNMASKED, NOISE-FREE frames as lossless WebP, a 1-bit target mask per frame
     (seg == 1), gt_tum.txt (camera -> body G, self-checked), K.txt, meta.json, rgb.txt;
  4. the whole sequence dir is packed into ONE tar on /mnt/crucial/space_real/ (exFAT: 2 MB clusters, so never loose files),
     verified (member count), and the local copy keeps only the metadata + every 50th frame as a JPEG thumbnail.
Sensor noise, masking and any SLAM / reference choice are applied later from the tar (sisifos_to_tum.add_noise exists).

    python data_prep/space/render_store.py [--only m__A,...] [--render_jobs 1]
Resumable: a sequence with test_data/space/seq/<seq>/stored.json is skipped.  Unpack one:  tar -xf /mnt/crucial/space_real/<seq>.tar -C <dir>
"""
import argparse, glob, json, os, shutil, subprocess, sys, tarfile, threading, time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import render_all as RA   # noqa: E402
import earthview          # noqa: E402

R = os.path.dirname(os.path.dirname(HERE))
SP = f"{R}/test_data/space"
STORE = "/mnt/crucial/space_real"
RA.BLENDER_PRE = [f"{HERE}/blender_denoise.py"]
RA.CONVERT_FLAGS = ["--raw", "--ext", "webp", "--mask"]
LOG = threading.Lock()


def say(*a):
    with LOG:
        print(time.strftime("[%m-%d %H:%M:%S]"), *a, flush=True)


def drop_cache(path):
    """Evict a written file from the page cache: the unit's MemoryMax counts page cache, and reclaim stalls under the cap
    looked like memory PRESSURE to systemd-oomd, which SIGKILLed the unit twice on 2026-11-25."""
    try:
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd); os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
    except OSError:
        pass


def pack(seq):
    d = f"{SP}/seq/{seq}"
    frames = sorted(glob.glob(f"{d}/rgb/frame_*.webp"))
    n_files = sum(len(fs) for _, _, fs in os.walk(d))
    tmp = f"{STORE}/{seq}.tar.part"
    with tarfile.open(tmp, "w") as t:
        t.add(d, arcname=seq)
    with tarfile.open(tmp) as t:
        n_tar = sum(1 for m in t.getmembers() if m.isfile())
    if n_tar != n_files:
        raise RuntimeError(f"{seq}: tar has {n_tar} files, dir {n_files}")
    os.replace(tmp, f"{STORE}/{seq}.tar")
    drop_cache(f"{STORE}/{seq}.tar")
    from PIL import Image
    os.makedirs(f"{d}/thumbs", exist_ok=True)
    for f in frames[::50]:
        Image.open(f).convert("RGB").save(f"{d}/thumbs/{os.path.basename(f)[:-5]}.jpg", quality=90)
    shutil.rmtree(f"{d}/rgb"); shutil.rmtree(f"{d}/mask", ignore_errors=True)
    info = dict(tar=f"{STORE}/{seq}.tar", tar_bytes=os.path.getsize(f"{STORE}/{seq}.tar"), frames=len(frames), files=n_files)
    json.dump(info, open(f"{d}/stored.json", "w"), indent=1)
    return info


def no_thp():
    """PR_SET_THP_DISABLE for this process and every child (Blender). Blender madvises transparent huge pages; on this
    shared, fragmented machine each such allocation stalled in direct compaction (~1.6k failed compaction stalls/s,
    2026-11-25), which systemd-oomd reads as memory PRESSURE -> it SIGKILLed the unit twice although its MemoryMax was
    never reached."""
    import ctypes
    if ctypes.CDLL(None, use_errno=True).prctl(41, 1, 0, 0, 0) != 0:
        say("warning: PR_SET_THP_DISABLE failed")


def main():
    no_thp()
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg_dir", default=f"{HERE}/configs/real")
    ap.add_argument("--render_jobs", type=int, default=1)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    os.makedirs(STORE, exist_ok=True)
    cfgs = sorted(glob.glob(f"{a.cfg_dir}/*.json"))
    if a.only:
        keep = set(a.only.split(","))
        cfgs = [c for c in cfgs if os.path.basename(c)[:-5] in keep]
    todo = [c for c in cfgs if not os.path.exists(f"{SP}/seq/{os.path.basename(c)[:-5]}/stored.json")]
    say(f"{len(todo)} of {len(cfgs)} sequences to render")
    packer = ThreadPoolExecutor(1)

    def job(cfg):
        seq = os.path.basename(cfg)[:-5]
        if seq.split("__")[-1] in ("A", "C") and json.load(open(cfg))["base_config"].get("trajectory_type") != "filepath":
            msg = earthview.one(cfg)[1]
            say(f"{seq}: earthview {msg}")
            if not msg.startswith("ok"):   # never render an Earth-view pass on SISIFOS's level trajectory
                return None
        t0 = time.time()
        _, st = RA.run(cfg, False)
        say(f"{seq}: render {st} ({(time.time() - t0) / 60:.0f} min)")
        if os.path.exists(f"{SP}/seq/{seq}/meta.json"):
            f = packer.submit(pack, seq)
            f.add_done_callback(lambda f, s=seq: say(f"{s}: stored {f.result() if not f.exception() else repr(f.exception())}"))
            return f

    with ThreadPoolExecutor(a.render_jobs) as rp:
        futs = [f for f in rp.map(job, todo) if f is not None]
    for f in futs:
        f.exception()
    packer.shutdown()
    say("== all sequences rendered and stored")


if __name__ == "__main__":
    main()
