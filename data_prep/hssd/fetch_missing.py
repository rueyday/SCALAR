#!/usr/bin/env python3
"""Second HSSD fetch (2026-11-30): the referenced objects fetch_objects.py missed because they are not under objects/<c>/ --
objects/openings/<id>.glb (doors / windows) and objects/decomposed/<hash>/<hash>_part_<k>.glb (articulated furniture parts) --
plus the object_config.json of every referenced object (render_asset / up / front / scale checks). Resumable."""
import glob, json, os
from huggingface_hub import list_repo_files, snapshot_download
D = os.path.expanduser('~/datasets/hssd/hssd-hab')
need = set()
for f in glob.glob(f'{D}/scenes/*.scene_instance.json'):
    need |= {o['template_name'] for o in json.load(open(f))['object_instances']}
fs = list_repo_files('hssd/hssd-hab', repo_type='dataset')
want = [f for f in fs if f.startswith('objects/') and f.endswith('.glb') and not f.endswith(('.collider.glb', 'SupportSurface.glb'))
        and os.path.basename(f).split('.')[0] in need]   # configs dropped 2026-11-30: 2709 checked, all default up/front, no scale; HF 429s
want = [f for f in want if not os.path.exists(f'{D}/{f}')]
print(len(need), 'referenced;', len(want), 'files to fetch', flush=True)
for tries in range(6):
    try:
        snapshot_download('hssd/hssd-hab', repo_type='dataset', local_dir=D, allow_patterns=want, max_workers=2); print('done', flush=True); break
    except Exception as e:                                            # noqa: BLE001
        print('retry', tries, repr(e)[:200], flush=True)
