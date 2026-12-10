#!/usr/bin/env python3
"""MP3D habitat GLBs carry Basis-Universal textures (GOOGLE_texture_basis, image/x-basis) that trimesh/pyrender cannot decode.
Rewrite each GLB with JPEG textures (basisu -unpack -> RGBA32 level 0 -> JPEG q92), textures pointing at `source` directly.
    python unbasis_glb.py --src /mnt/crucial/mp3d_download/scene_root/mp3d --dst ~/mp3d_tex --procs 8
"""
import argparse, glob, io, json, os, shutil, struct, subprocess, tempfile
from multiprocessing import Pool
from PIL import Image
BASISU = os.path.expanduser("~/local_deps/basis_universal/bin/basisu")
FLIP = os.environ.get("UNBASIS_FLIP", "1") == "1"   # habitat basis textures are stored y-flipped


def read_glb(p):
    f = open(p, "rb").read()
    L = struct.unpack("<I", f[12:16])[0]; j = json.loads(f[20:20 + L]); o = 20 + L
    BL = struct.unpack("<I", f[o:o + 4])[0]
    return j, f[o + 8:o + 8 + BL]


def unbasis(data, tmp):
    p = os.path.join(tmp, "t.basis"); open(p, "wb").write(data)
    subprocess.run([BASISU, "-unpack", "-no_ktx", "t.basis"], cwd=tmp, check=True, capture_output=True)
    im = Image.open(os.path.join(tmp, "t_unpacked_rgb_RGBA32_0_0000.png")).convert("RGB")
    if FLIP:
        im = im.transpose(Image.FLIP_TOP_BOTTOM)
    for f in os.listdir(tmp):
        os.remove(os.path.join(tmp, f))
    b = io.BytesIO(); im.save(b, "JPEG", quality=92); return b.getvalue()


def convert(args):
    src, dst = args
    if os.path.exists(dst):
        return dst, "skip"
    j, buf = read_glb(src)
    tmp = tempfile.mkdtemp(prefix="unb_")
    try:
        imgs = {}
        for i, im in enumerate(j["images"]):
            bv = j["bufferViews"][im["bufferView"]]; o = bv.get("byteOffset", 0)
            imgs[i] = unbasis(buf[o:o + bv["byteLength"]], tmp) if im.get("mimeType") == "image/x-basis" else buf[o:o + bv["byteLength"]]
    finally:
        shutil.rmtree(tmp)
    # new binary buffer: keep all non-image bufferViews, append jpeg images
    img_bv = {im["bufferView"] for im in j["images"]}
    out = bytearray(); newbv = []; remap = {}
    for k, bv in enumerate(j["bufferViews"]):
        if k in img_bv:
            continue
        o = bv.get("byteOffset", 0); data = buf[o:o + bv["byteLength"]]
        while len(out) % 4: out.append(0)
        nb = dict(bv); nb["byteOffset"] = len(out); out += data; remap[k] = len(newbv); newbv.append(nb)
    for i, im in enumerate(j["images"]):
        while len(out) % 4: out.append(0)
        newbv.append({"buffer": 0, "byteOffset": len(out), "byteLength": len(imgs[i])}); out += imgs[i]
        j["images"][i] = {"name": im.get("name", f"img{i}"), "mimeType": "image/jpeg", "bufferView": len(newbv) - 1}
    for a in j.get("accessors", []):
        if "bufferView" in a:
            a["bufferView"] = remap[a["bufferView"]]
    for t in j.get("textures", []):
        ext = t.pop("extensions", {}).get("GOOGLE_texture_basis")
        if ext is not None:
            t["source"] = ext["source"]
    for key in ("extensionsUsed", "extensionsRequired"):
        if key in j:
            j[key] = [e for e in j[key] if e != "GOOGLE_texture_basis"] or j.pop(key)
    while len(out) % 4: out.append(0)
    j["bufferViews"] = newbv; j["buffers"] = [{"byteLength": len(out)}]
    js = json.dumps(j).encode(); js += b" " * ((4 - len(js) % 4) % 4)
    total = 12 + 8 + len(js) + 8 + len(out)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with open(dst + ".tmp", "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, total)); f.write(struct.pack("<II", len(js), 0x4E4F534A)); f.write(js)
        f.write(struct.pack("<II", len(out), 0x004E4942)); f.write(out)
    os.replace(dst + ".tmp", dst)
    return dst, f"{len(imgs)} textures"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--src", required=True); ap.add_argument("--dst", required=True)
    ap.add_argument("--procs", type=int, default=8); ap.add_argument("--only", default="")
    a = ap.parse_args()
    scenes = sorted(os.path.basename(d) for d in glob.glob(f"{a.src}/*") if os.path.isdir(d))
    if a.only: scenes = [s for s in scenes if s in a.only.split(",")]
    jobs = [(f"{a.src}/{s}/{s}.glb", f"{os.path.expanduser(a.dst)}/{s}/{s}.glb") for s in scenes]
    with Pool(a.procs) as p:
        for d, r in p.imap_unordered(convert, jobs):
            print(d, r, flush=True)
