import os
import torch
import numpy as np
from depth_anything_3.api import DepthAnything3

data_path = "/home/rueyday/Downloads/chess/seq-01" 
frames_to_test = 50
model = DepthAnything3.from_pretrained("depth-anything/DA3NESTED-GIANT-LARGE").to("cuda")

image_paths = sorted([os.path.join(data_path, f) for f in os.listdir(data_path) if f.endswith('.color.png')])[:frames_to_test]
gt_pose_paths = sorted([os.path.join(data_path, f) for f in os.listdir(data_path) if f.endswith('.pose.txt')])[:frames_to_test]

prediction = model.inference(image=image_paths, use_ray_pose=True)
pred_poses = prediction.extrinsics 

applied_manual_scale = 1.0

scales = []
for i in range(1, len(pred_poses)):
    gt_prev = np.loadtxt(gt_pose_paths[i-1])
    gt_curr = np.loadtxt(gt_pose_paths[i])
    
    # We multiply the ground truth distance by our test factor
    dist_gt_real = np.linalg.norm(gt_curr[:3, 3] - gt_prev[:3, 3])
    dist_gt_scaled = dist_gt_real * applied_manual_scale
    
    # Get DA3 prediction (which thinks it's 1:1 metric)
    pred_prev, pred_curr = pred_poses[i-1], pred_poses[i]
    dist_pred = np.linalg.norm(pred_curr[:3, 3] - pred_prev[:3, 3])
    
    if dist_gt_scaled > 0.000001:
        # This will now measure: How many "DA3 units" are in our "Scaled GT meter"
        scales.append(dist_gt_scaled / dist_pred)

mean_recovered_scale = np.mean(scales)
print(f"Manual Scale Applied: {applied_manual_scale}")
print(f"Model Recovered Scale: {mean_recovered_scale:.4f}")
