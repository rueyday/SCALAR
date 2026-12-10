"""EARTH-VIEW trajectories for the realistic space cell (2026-11-24, Ruey: "as realistic as possible").

SISIFOS's tumbling trajectories keep the chaser roughly level with the target (line of sight within a few degrees of the
local horizontal), and from LEO the Earth only fills the view more than ~23 deg below the horizon -- so Earth never
appears. SISIFOS's EARTH_BACKGROUND_ENABLE put the chaser BELOW the target looking up (checked 2026-11-24: LOS 81-87 deg
above the horizon). For the Earth-view passes we therefore take SISIFOS's own trajectory (same seeds: tumble, chaser
motion, sun) and raise the chaser ABOVE the target: each frame's relative position keeps its horizontal direction and the
range R0 but gets elevation e (one per pass, U(35, 70) deg from the pass seed), so the camera looks down at e below the
horizon and the Earth fills part (limb) or all of the background. The camera attitude is the old one turned by the
minimal rotation taking the old line of sight to the new one (keeps SISIFOS's roll behaviour).

    python data_prep/space/earthview.py data_prep/space/configs/real/<m>__A.json [...]
Rewrites each config to trajectory_type "filepath" pointing at test_data/space/traj/<name>/ (camera_traj.csv + SISIFOS's
trajectory side files), after rendering one frame to obtain SISIFOS's trajectory.
"""
import glob, json, os, shutil, subprocess, sys, zlib
import numpy as np
from scipy.spatial.transform import Rotation as Rot

R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SIS = os.path.expanduser("~/SISIFOS")
BLENDER = f"{SIS}/env/Blender_4.5/blender"
E_RANGE = (35.0, 70.0)


def elevation(name):
    u = (zlib.crc32(f"{name}|earthview".encode()) & 0xFFFFFF) / float(0xFFFFFF)
    return E_RANGE[0] + u * (E_RANGE[1] - E_RANGE[0])


def rot_between(a, b):
    v = np.cross(a, b); c = float(a @ b)
    if np.linalg.norm(v) < 1e-12:
        return np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1 + c)


def transform(csv_in, csv_out, e_deg):
    hdr = open(csv_in).readline().strip()
    d = np.genfromtxt(csv_in, delimiter=",", names=True)
    G = np.c_[d["p_G_I_x"], d["p_G_I_y"], d["p_G_I_z"]]; C = np.c_[d["p_C_I_x"], d["p_C_I_y"], d["p_C_I_z"]]
    q = np.c_[d["q_I_C_x"], d["q_I_C_y"], d["q_I_C_z"], d["q_I_C_w"]]
    M = Rot.from_quat(q).as_matrix()
    e = np.deg2rad(e_deg)
    Cn, qn, dep = np.zeros_like(C), np.zeros_like(q), []
    for k in range(len(d)):
        rel = C[k] - G[k]; r0 = np.linalg.norm(rel); up = G[k] / np.linalg.norm(G[k])
        h = rel - (rel @ up) * up; h /= np.linalg.norm(h)
        reln = r0 * (np.cos(e) * h + np.sin(e) * up)
        Cn[k] = G[k] + reln
        Mn = rot_between(-rel / r0, -reln / r0) @ M[k]        # camera looks along -Z: LOS = -M[:,2]
        qn[k] = Rot.from_matrix(Mn).as_quat()
        dep.append(np.degrees(np.arcsin(-(-reln / r0) @ up)))
    cols = list(d.dtype.names)
    A = np.stack([d[c] for c in cols], 1)
    for j, c in enumerate(("p_C_I_x", "p_C_I_y", "p_C_I_z")):
        A[:, cols.index(c)] = Cn[:, j]
    for j, c in enumerate(("q_I_C_x", "q_I_C_y", "q_I_C_z", "q_I_C_w")):
        A[:, cols.index(c)] = qn[:, j]
    np.savetxt(csv_out, A, delimiter=",", header=hdr, comments="", fmt="%.10g")
    return float(np.median(dep))


def one(cfg_path):
    name = os.path.basename(cfg_path)[:-5]
    c = json.load(open(cfg_path)); b = c["base_config"]
    if b.get("trajectory_type") == "filepath":
        return name, "already filepath"
    out = f"{R}/test_data/space/traj/{name}"
    job = f"{SIS}/jobs/traj_{name}"
    shutil.rmtree(job, ignore_errors=True); os.makedirs(job); os.symlink(f"{SIS}/modules", f"{job}/modules")
    c1 = json.loads(json.dumps(c)); c1["base_config"]["frame_ids"] = [0]
    json.dump(c1, open(f"{job}/cfg.json", "w"))
    rc = subprocess.call([BLENDER, "-b", "-P", f"{SIS}/main.py", "--", "--sweep_config_path", f"{job}/cfg.json"],
                         cwd=job, stdout=open(f"{job}/render.log", "w"), stderr=subprocess.STDOUT)
    ag = glob.glob(f"{job}/renders/*/Config_1_RF_*/Agent_0")
    if rc != 0 or len(ag) != 1:
        return name, f"TRAJECTORY FAILED rc={rc} ({job}/render.log)"
    os.makedirs(out, exist_ok=True)
    for f in ("gtValues.txt", "sensormeasurements.txt", "Config.yaml"):
        if os.path.exists(f"{ag[0]}/{f}"):
            shutil.copy(f"{ag[0]}/{f}", f"{out}/{f}")
    shutil.copy(f"{ag[0]}/camera_traj.csv", f"{out}/camera_traj_sisifos.csv")
    e = elevation(name)
    dep = transform(f"{ag[0]}/camera_traj.csv", f"{out}/camera_traj.csv", e)
    json.dump(dict(elevation_deg=e, los_depression_median_deg=dep), open(f"{out}/earthview.json", "w"))
    b["trajectory_type"] = "filepath"; b["trajectory_filepath"] = out
    json.dump(c, open(cfg_path, "w"), indent=1)
    shutil.rmtree(job, ignore_errors=True)
    return name, f"ok elevation {e:.1f} deg, LOS depression median {dep:.1f}"


if __name__ == "__main__":
    for p in sys.argv[1:]:
        print(*one(p), flush=True)
