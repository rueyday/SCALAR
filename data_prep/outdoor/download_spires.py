"""Download the Oxford Spires subset the outdoor cell needs (HF: ori-drs/oxford_spires_dataset).

    python data_prep/outdoor/download_spires.py [--root ~/datasets/oxford_spires] [--cams cam0]

Only the 13 sequences that ship a ground-truth trajectory (gt-tum.txt, aligned to
the TLS map) are fetched.  Per sequence: raw/images.zip is downloaded, ONLY the
requested cameras are extracted, and the zip is deleted (the full 3-camera zips
are 98 GB; cam0 alone is ~1/3); plus processed/lidar-depths (image-synced depth
from the mobile LiDAR) and every trajectory file.  Plus calibration yamls and the
1 cm TLS map of each site.  Whole dataset is 1.3 TB -- do not snapshot it all.

FRAME CONVENTION (verified 2026-10-09 on keble-college-02): gt-tum.txt is the
BASE frame in the TLS map frame;  T_W_cam = T_W_base @ T_base_lidar @ inv(T_cam_lidar),
T_base_lidar = [0,0,0.124 | q 0,0,1,0].  TLS map projected through that pose vs
the shipped depth PNGs (uint16 / 256 = metres, Euclidean): median 3-8 cm on 6
frames; using the pose as the camera directly is off by 2-10 m.
"""
import argparse
import os
import zipfile

from huggingface_hub import hf_hub_download, snapshot_download

REPO = "ori-drs/oxford_spires_dataset"
EXTRA = [  # scanned sites but NO gt-tum: GT built by registering their LiDAR-SLAM map to the TLS map
    "2024-03-12-keble-college-01", "2024-03-14-blenheim-palace-03", "2024-03-14-blenheim-palace-04",
    "2024-03-15-bodleian-library-01", "2024-03-18-christ-church-01", "2024-03-18-christ-church-04",
    "2024-03-20-christ-church-06",
]
SEQS = [
    "2024-03-12-keble-college-02", "2024-03-12-keble-college-03", "2024-03-12-keble-college-04",
    "2024-03-12-keble-college-05", "2024-03-13-observatory-quarter-01", "2024-03-13-observatory-quarter-02",
    "2024-03-14-blenheim-palace-01", "2024-03-14-blenheim-palace-02", "2024-03-14-blenheim-palace-05",
    "2024-03-18-christ-church-02", "2024-03-18-christ-church-03", "2024-03-20-christ-church-05",
    "2024-05-20-bodleian-library-02",
]
MAPS = ["keble-college/merged-cloud-1cm.pcd", "observatory-quarter/merged-clouds-1cm-no-colour.pcd",
        "blenheim-palace/merged-cloud-1cm.pcd", "christ-church/merged-cloud-1cm.pcd",
        "bodleian-library/merged-cloud-1cm.e57"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.expanduser("~/datasets/oxford_spires"))
    ap.add_argument("--cams", default="cam0")
    ap.add_argument("--seqs", default="")
    ap.add_argument("--vilens", action="store_true",
                    help="also fetch processed/vilens-slam (LiDAR-SLAM poses + undistorted clouds): the "
                         "input for building GT on walks that ship without gt-tum (data_prep/outdoor/make_gt.py)")
    a = ap.parse_args()
    cams = a.cams.split(",")
    seqs = a.seqs.split(",") if a.seqs else SEQS
    snapshot_download(REPO, repo_type="dataset", local_dir=a.root, max_workers=4,
                      allow_patterns=["calibration/*.yaml", "calibration/README.md", "README.md", "LICENSE.md",
                                      "CHANGELOG.md", "sequences/*/processed/trajectory/*"]
                      + [f"sequences/{s}/processed/lidar-depths/*" for s in seqs]
                      + ([f"sequences/{s}/processed/vilens-slam/*" for s in seqs] if a.vilens else [])
                      + [f"ground_truth_map/{m}" for m in MAPS]
                      + [f"ground_truth_map/{m.split('/')[0]}/FinalizeReport.pdf" for m in MAPS])
    print("calibration / trajectories / depths / maps done", flush=True)
    for s in seqs:
        out = f"{a.root}/sequences/{s}/raw"
        if all(os.path.isdir(f"{out}/{c}") and os.listdir(f"{out}/{c}") for c in cams):
            print(s, "images present", flush=True)
            continue
        z = hf_hub_download(REPO, f"sequences/{s}/raw/images.zip", repo_type="dataset", local_dir=a.root)
        with zipfile.ZipFile(z) as zf:
            names = [n for n in zf.namelist() if n.split("/")[0] in cams and n.endswith(".jpg")]
            zf.extractall(out, members=names)
        os.remove(z)
        print(s, "extracted", len(names), "images", flush=True)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
