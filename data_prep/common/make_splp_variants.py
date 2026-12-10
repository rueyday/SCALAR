#!/usr/bin/env python3
"""make_splp_variants.py -- feature/initializer variants of the SPLP configs.

The stock config (variant `base`) is ORB-SLAM2's TUM default: 1000 keypoints,
FAST 20/7. ScanNet++ and NCLT are 960x720 and 1616x1232 respectively, both with
long low-texture wall stretches, and monocular initialization needs
`num_min_triangulated_pts`=50 well-parallaxed points before it will start a map
-- so a scene that spends its first hundred frames facing a blank wall simply
never initializes, and one that loses tracking mid-way re-initializes into a
second, disconnected map.

The variants raise the feature budget and lower the corner threshold, which
costs runtime and (in principle) precision, and the sweep measures whether that
converts into a usable MAP -- more keyframes, more line landmarks, more
correspondences with the LiDAR reference -- rather than into a better ATE.
"""
import argparse, glob, os, re

R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

VARIANTS = {
    # name        keypoints  ini_fast  min_fast  extra Initializer keys
    'base':      dict(kp=1000, ini=20, mn=7),
    'dense':     dict(kp=3000, ini=20, mn=7),
    'lowtex':    dict(kp=3000, ini=10, mn=4),
    'easyinit':  dict(kp=3000, ini=10, mn=4,
                      extra={'Initializer.num_min_triangulated_pts': 30,
                             'Initializer.parallax_deg_threshold': 0.5,
                             'Initializer.num_ransac_iterations': 200}),
}


def emit(src, dst, v):
    s = open(src).read()
    s = re.sub(r'Feature\.max_num_keypoints:.*', f'Feature.max_num_keypoints: {v["kp"]}', s)
    s = re.sub(r'Feature\.ini_fast_threshold:.*', f'Feature.ini_fast_threshold: {v["ini"]}', s)
    s = re.sub(r'Feature\.min_fast_threshold:.*', f'Feature.min_fast_threshold: {v["mn"]}', s)
    for k, val in v.get('extra', {}).items():
        s = s.rstrip() + f'\n{k}: {val}\n'
    open(dst, 'w').write(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--variants', default=','.join(VARIANTS))
    a = ap.parse_args()
    src_dir = f'{R}/evaluation/configs_splp'
    for name in a.variants.split(','):
        v = VARIANTS[name]
        out = f'{src_dir}_{name}'
        os.makedirs(out, exist_ok=True)
        n = 0
        for f in sorted(glob.glob(f'{src_dir}/*.yaml')):
            emit(f, os.path.join(out, os.path.basename(f)), v); n += 1
        print(f'{name:<10} -> {out}  ({n} configs)')


if __name__ == '__main__':
    main()
