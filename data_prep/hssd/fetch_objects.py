#!/usr/bin/env python3
"""Fetch only the HSSD object GLBs the 168 hssd-hab scenes reference (15,681 of 35,174; 8.5 GB; collider meshes skipped)
into ~/datasets/hssd/hssd-hab/objects (ext4: the exFAT /mnt/crucial has 2 MB clusters). Resumable (existing files are skipped)."""
import json, os
from huggingface_hub import snapshot_download
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ids = json.load(open(f'{R}/evaluation/hssd/objects_needed.json'))
pats = [f'objects/{i[0]}/{i}.glb' for i in ids]
for tries in range(6):
    try:
        snapshot_download('hssd/hssd-hab', repo_type='dataset', local_dir=os.path.expanduser('~/datasets/hssd/hssd-hab'),
                          allow_patterns=pats, max_workers=2)
        print('objects done', flush=True); break
    except Exception as e:                                            # noqa: BLE001  rate limits: retry
        print('retry', tries, repr(e)[:200], flush=True)
