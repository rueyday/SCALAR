#!/usr/bin/env python3
"""Stream UrbanVerse scenes: download one scene folder (UCLA-VAIL/UrbanVerse-Training-Scenes, ~1-5 GB of USD + textures), flatten it with
convert_usd.py (~20-80 MB), delete the raw folder.  Order: every route's Cousin_01 first, then Cousin_02, ... so an early stop still
covers all routes.  Done = conv/<scene>/geom.npz exists.  Runs in ~/local_deps/usd_venv:
    ~/local_deps/usd_venv/bin/python -u fetch_convert.py [--limit N]
Unauthenticated HF downloads run at ~1 MB/s (an HF_TOKEN in the environment would raise the rate limit).
"""
import argparse, os, re, shutil, sys, time, traceback
from huggingface_hub import HfApi, snapshot_download
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import convert_usd

REPO = 'UCLA-VAIL/UrbanVerse-Training-Scenes'
RAW = os.path.expanduser('~/datasets/urbanverse/raw')
CONV = os.path.expanduser('~/datasets/urbanverse/conv')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--limit', type=int, default=0); a = ap.parse_args()
    names = [t.path for t in HfApi().list_repo_tree(REPO, repo_type='dataset') if re.search(r'_Cousin_\d+$', t.path)]
    names.sort(key=lambda s: (int(s.rsplit('_', 1)[1]), s))
    todo = [s for s in names if not os.path.exists(f'{CONV}/{s}/geom.npz')]
    print(f'{len(names)} scenes, {len(todo)} to do', flush=True)
    for i, s in enumerate(todo[:a.limit or None]):
        t0 = time.time()
        try:
            for attempt in range(3):
                try:
                    snapshot_download(REPO, repo_type='dataset', local_dir=RAW, allow_patterns=[f'{s}/*'], max_workers=8)
                    break
                except Exception as e:                                # noqa: BLE001  rate limits / network: back off and retry
                    print(f'  {s}: download attempt {attempt} failed: {e!r}'[:300], flush=True); time.sleep(120 * (attempt + 1))
            else:
                continue
            t1 = time.time()
            convert_usd.main(f'{RAW}/{s}', CONV)
            print(f'[{i + 1}/{len(todo)}] {s}: download {t1 - t0:.0f} s, convert {time.time() - t1:.0f} s', flush=True)
        except Exception:                                             # noqa: BLE001  a bad scene is logged and skipped
            print(f'  {s}: FAILED\n{traceback.format_exc()[-1500:]}', flush=True)
        finally:
            shutil.rmtree(f'{RAW}/{s}', ignore_errors=True)
    print('fetch_convert done', flush=True)


if __name__ == '__main__':
    main()
