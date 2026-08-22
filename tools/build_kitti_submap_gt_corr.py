"""
build_kitti_submap_gt_corr.py — submap analog of build_kitti_gt_correspondences.py.

Splits each mono map's keyframes into contiguous ~25% quarters (spans). For each
span it computes the GROUND-TRUTH TRAJECTORY and POSITION (per-span Umeyama SIM(3)
of that span's keyframe centres onto the KITTI GT poses — a submap arrives in its
own local frame with its own scale), builds the submap's lines from those keyframes
ALONE, and precomputes GT line correspondences to the full LiDAR reference the same
endpoint-free way as 7-Scenes (angle + perp under the GT SIM(3)).

Two filters, applied the same way as the full maps:
  (i)  bad trajectory  -> span GT alignment RMSE > --max_rmse (default 8 m)
  (ii) no correspondence-> fewer than --min_corr GT correspondences (default 50)

Per kept submap saves test_data/kitti/submap_gt_corr/<seq>_Q<k>.npz:
  q1,q2,r1,r2, s_gt,R_gt,t_gt, rmse, traj (raw span kf centres), traj_aligned
  (GT-aligned trajectory), kf_ts, corr(K,2), ang_deg, perp_m
plus submap_gt_corr/index.txt.
"""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, 'tools'); sys.path.insert(0, 'third_party/ScalePluckerNet')
from analyze_real_noise import load_segments, quat_to_R, read_db
from eval_kitti_registration import load_kitti_gt, umeyama_sim3
from build_gt_correspondences import gt_correspondences
from build_kitti_gt_corr_v2 import DriftWarp, cam_x_offset, CAM_CHOICE
from eval_kitti_submap import submap_segments        # span-only lines (observation-based)

BASE = 'test_data/kitti'
OUT = os.path.join(BASE, 'submap_gt_corr')

def gt_alignment_span(kf_ts, kf_c, times, pos, max_rmse):
    if len(kf_ts) < 8: return None, f"only {len(kf_ts)} keyframes"
    idx = np.searchsorted(times, kf_ts).clip(0, len(times) - 1); idx_lo = (idx - 1).clip(0)
    pick = np.where(np.abs(times[idx_lo] - kf_ts) < np.abs(times[idx] - kf_ts), idx_lo, idx)
    ok = np.abs(times[pick] - kf_ts) < 0.05
    if ok.sum() < 8: return None, f"only {ok.sum()} timestamp matches"
    s, R, t = umeyama_sim3(kf_c[ok], pos[pick][ok])
    aligned = (s * (R @ kf_c[ok].T)).T + t
    rmse = float(np.sqrt(((aligned - pos[pick][ok]) ** 2).sum(1).mean()))
    if rmse > max_rmse: return None, f"align RMSE {rmse:.2f} m"
    return (s, R, np.asarray(t).reshape(3), rmse, ok, pick), None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seqs', default='03,04,05,06,07,10')
    ap.add_argument('--query', default='mono_best')
    ap.add_argument('--ref', default='lidarv3')
    ap.add_argument('--quarters', type=int, default=4)
    ap.add_argument('--max_rmse', type=float, default=8.0)     # trajectory filter (span)
    ap.add_argument('--min_corr', type=int, default=50)        # correspondence filter
    ap.add_argument('--corridor', type=float, default=40.0)
    ap.add_argument('--ang', type=float, default=15.0)
    ap.add_argument('--perp', type=float, default=1.0)
    ap.add_argument('--len-percentile', type=int, default=40)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    cam_choice = json.load(open(CAM_CHOICE)) if os.path.exists(CAM_CHOICE) else {}
    idx_lines = ["# KITTI SUBMAP GT corr v2: quarters; eval GT = per-span Umeyama SIM(3);"
                 " corr labels = drift-corrected per-ref-keyframe warp (build_kitti_gt_corr_v2);"
                 f" angle<{args.ang}deg perp<{args.perp}m; filters rmse<={args.max_rmse}m, corr>={args.min_corr}",
                 "# seq/Q  status  n_corr  n_tight(0.5m)  rmse_m  n_query  n_ref"]
    for seq in args.seqs.split(','):
        qpath = os.path.join(BASE, f'{seq}_{args.query}.db')
        rpath = os.path.join(BASE, 'lidar_lines', f'{seq}_{args.ref}.db')
        if not (os.path.exists(qpath) and os.path.exists(rpath)):
            print(f'{seq}: missing data'); continue
        qdb = read_db(qpath); gt_times, gt_pos = load_kitti_gt(seq)
        cam = cam_choice.get(seq) if args.query.startswith('mono') else 'cam0'
        try:
            warp = DriftWarp(qdb, seq, x_off=cam_x_offset(seq, cam))
        except RuntimeError as e:
            print(f'{seq}: warp failed ({e})'); continue
        kf_id = np.array([int(k) for k in qdb.get('keyframes', {})])
        kf_ts = np.array([float(v['ts']) for v in qdb['keyframes'].values()])
        kf_c = np.array([-quat_to_R(v['rot_cw']).T @ np.asarray(v['trans_cw'], np.float64)
                         for v in qdb['keyframes'].values()])
        order = np.argsort(kf_ts); kf_id, kf_ts, kf_c = kf_id[order], kf_ts[order], kf_c[order]
        r1, r2 = load_segments(read_db(rpath), len_percentile=args.len_percentile)
        n_kf = len(kf_c)
        for qi in range(args.quarters):
            tag = f'{seq}/Q{qi+1}'
            lo, hi = qi * n_kf // args.quarters, (qi + 1) * n_kf // args.quarters
            traj = kf_c[lo:hi]
            al, err = gt_alignment_span(kf_ts[lo:hi], traj, gt_times, gt_pos, args.max_rmse)
            if al is None:
                print(f'{tag}: FILTER traj ({err})'); idx_lines.append(f'{tag}  filter_traj  0  -  -  -'); continue
            s, R, t, rmse, ok, pick = al
            q1, q2, qref = submap_segments(qdb, kf_id[lo:hi], return_ref=True)
            if len(q1) and args.corridor > 0:
                mid = (q1 + q2) / 2
                near = np.linalg.norm(mid[:, None, :] - traj[None, :, :], axis=-1).min(1) < args.corridor
                q1, q2, qref = q1[near], q2[near], qref[near]
            if len(q1) < 30:
                print(f'{tag}: FILTER lines ({len(q1)}<30)'); idx_lines.append(f'{tag}  filter_lines  0  0  {rmse:.2f}  {len(q1)}  {len(r1)}'); continue
            mids_g = warp.apply_global((q1 + q2) / 2)
            kk = warp.kf_index_for(qref, mids_g)
            w1, w2 = warp.warp(q1, kk), warp.warp(q2, kk)
            corr, ang, perp = gt_correspondences(w1, w2, r1, r2, 1.0, np.eye(3),
                                                 np.zeros(3), args.ang, args.perp)
            n_tight = int((perp < 0.5).sum())
            if len(corr) < args.min_corr:
                print(f'{tag}: FILTER corr ({len(corr)}<{args.min_corr})  rmse={rmse:.2f}m')
                idx_lines.append(f'{tag}  filter_corr  {len(corr)}  {n_tight}  {rmse:.2f}  {len(q1)}  {len(r1)}'); continue
            traj_al = (s * (R @ traj[ok].T)).T + t
            np.savez_compressed(os.path.join(OUT, f'{seq}_Q{qi+1}.npz'),
                q1=q1.astype(np.float32), q2=q2.astype(np.float32),
                r1=r1.astype(np.float32), r2=r2.astype(np.float32),
                s_gt=s, R_gt=R, t_gt=t, rmse=np.float32(rmse),
                traj=traj[ok].astype(np.float32), traj_aligned=traj_al.astype(np.float32),
                kf_ts=kf_ts[lo:hi][ok].astype(np.float64),
                corr=corr, ang_deg=ang.astype(np.float32), perp_m=perp.astype(np.float32))
            print(f'{tag}: KEEP  corr={len(corr)} (tight {n_tight})  rmse={rmse:.2f}m  q={len(q1)} r={len(r1)}')
            idx_lines.append(f'{tag}  keep  {len(corr)}  {n_tight}  {rmse:.2f}  {len(q1)}  {len(r1)}')
    with open(os.path.join(OUT, 'index.txt'), 'w') as f:
        f.write('\n'.join(idx_lines) + '\n')
    kept = sum(1 for l in idx_lines if '  keep  ' in l)
    print(f'\nwrote {OUT}/index.txt  ({kept} submaps kept)')

if __name__ == '__main__':
    main()
