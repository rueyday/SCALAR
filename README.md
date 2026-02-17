# scale-aware-cross-modal-registration
pip install -e .
evo_ape tum /home/rueyday/office0_bnb.txt /home/rueyday/office0_gt.txt -pa --plot_mode xyz

evo_ape tum office0_delta.txt /home/rueyday/office0_gt.txt -pa --plot_mode xyz --pose_relation angle_deg

python add_timestamps.py office0_delta.txt office0_delta_tum.txt 1.0

python rgbd_odom_batch.py \
    --data_dir ./data/office0 \
    --config config_line.txt \
    --output office0_delta.txt \
    --start 0 \
    --end 398