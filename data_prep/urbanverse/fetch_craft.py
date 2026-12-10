#!/usr/bin/env python3
"""Stream the 12 UrbanVerse CraftBench scenes (UCLA-VAIL/UrbanVerse-CraftBench-Sim-Ready, gated: needs the HF login in
~/.cache/huggingface/token) one at a time: download the scene folder (tar 0.4-2.8 GB + previews + cam0_to_world.txt), extract,
convert_craft.py -> ~/datasets/urbanverse/conv/CraftBench_<scene>_Cousin_01/ (the _Cousin_01 suffix makes build_urbanverse.py treat each
as its own route), copy the previews + camera path next to it (for checks), delete the raw folder.  Done = materials.json exists.
    ~/local_deps/usd_venv/bin/python -u fetch_craft.py [--only scene_01,...]
"""
import argparse, glob, os, shutil, sys, tarfile, time, traceback
from huggingface_hub import HfApi, snapshot_download
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import convert_craft

REPO = 'UCLA-VAIL/UrbanVerse-CraftBench-Sim-Ready'
RAW = os.path.expanduser('~/datasets/urbanverse/craft_raw')
CONV = os.path.expanduser('~/datasets/urbanverse/conv')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--only', default=''); a = ap.parse_args()
    names = sorted(t.path for t in HfApi().list_repo_tree(REPO, repo_type='dataset') if t.path.startswith('scene_'))
    if a.only:
        names = [n for n in names if any(n.startswith(o) for o in a.only.split(','))]
    for s in names:
        out = f'{CONV}/CraftBench_{s}_Cousin_01'
        if os.path.exists(f'{out}/materials.json'):
            print('done already', s, flush=True); continue
        t0 = time.time(); raw = f'{RAW}/{s}'
        try:
            if not os.path.exists(f'{raw}/Collected_export_version.tar') and not os.path.exists(f'{raw}/x/Collected_export_version/export_version.usd'):
                snapshot_download(REPO, repo_type='dataset', local_dir=RAW, allow_patterns=[f'{s}/*'], max_workers=8)
            x = f'{raw}/x'
            if not os.path.exists(f'{x}/Collected_export_version/export_version.usd'):
                shutil.rmtree(x, ignore_errors=True); os.makedirs(x)
                with tarfile.open(f'{raw}/Collected_export_version.tar') as tf:
                    tf.extractall(x, filter='data')
            if os.path.exists(f'{raw}/Collected_export_version.tar'):
                os.remove(f'{raw}/Collected_export_version.tar')
            t1 = time.time()
            convert_craft._W.clear()
            convert_craft.main(f'{x}/Collected_export_version', CONV, os.path.basename(out))
            for f in glob.glob(f'{raw}/preview_*') + [f'{raw}/cam0_to_world.txt']:
                if os.path.exists(f):
                    shutil.copy(f, out)
            print(f'{s}: download+extract {t1 - t0:.0f} s, convert {time.time() - t1:.0f} s', flush=True)
            shutil.rmtree(raw, ignore_errors=True)
        except Exception:                                             # noqa: BLE001  a bad scene is logged and kept for inspection
            print(f'  {s}: FAILED\n{traceback.format_exc()[-1500:]}', flush=True)
    print('fetch_craft done', flush=True)


if __name__ == '__main__':
    main()
