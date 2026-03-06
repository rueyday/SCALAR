import cv2
import numpy as np
import glob, os, torch
from depth_anything_3.api import DepthAnything3

device = torch.device("cuda")
# Loading the Giant model
model = DepthAnything3.from_pretrained("depth-anything/DA3NESTED-GIANT-LARGE")
model = model.to(device=device)

# Ensure absolute path
example_path = "/home/rueyday/Depth-Anything-3/assets/examples/SOH"
images = sorted(glob.glob(os.path.join(example_path, "*.png")))

if not images:
    raise FileNotFoundError(f"No images found at {example_path}")

print(f"Found {len(images)} images. Starting inference on {device}...")

# Removed parallel_execution to match the class signature
with torch.no_grad():
    prediction = model.inference(images)

print("-" * 30)
print(f"Processed shape:  {prediction.processed_images.shape}")
print(f"Depth map shape:  {prediction.depth.shape}")
print(f"Confidence shape: {prediction.conf.shape}")
print(f"Camera Rotation:  {prediction.extrinsics.shape}") 
print(f"Camera Intrinsics:{prediction.intrinsics.shape}")
print("-" * 30)
print("Success! Blackwell is officially splatting.")

# Create an output directory
output_dir = "output_results"
os.makedirs(output_dir, exist_ok=True)

# The depth maps are in prediction.depth (N, H, W)
depth_maps = prediction.depth 

for i, depth in enumerate(depth_maps):
    # 1. Normalize depth to 0-255 for visualization
    depth_min = depth.min()
    depth_max = depth.max()
    depth_norm = (depth - depth_min) / (depth_max - depth_min) * 255.0
    depth_norm = depth_norm.astype(np.uint8)
    
    # 2. Apply a colormap (Magma looks great for depth)
    color_depth = cv2.applyColorMap(depth_norm, cv2.COLORMAP_MAGMA)
    
    # 3. Save to disk
    out_path = os.path.join(output_dir, f"depth_{i}.png")
    cv2.imwrite(out_path, color_depth)
    print(f"Saved visualization to: {out_path}")

# Optional: Save the camera parameters to a text file
np.savez(os.path.join(output_dir, "camera_params.npz"), 
         extrinsics=prediction.extrinsics, 
         intrinsics=prediction.intrinsics)