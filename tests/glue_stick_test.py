import sys
import os
import cv2
import torch
import numpy as np
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.append(str(ROOT / "GlueStick"))

from gluestick.models.two_view_pipeline import TwoViewPipeline

def run_clean_extraction():
    # Configuration
    base_path = "/home/rueyday/data/Replica/office0/results"
    rgb_path = os.path.join(base_path, "frame000000.jpg")
    depth_path = os.path.join(base_path, "depth000000.png")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device} | GPU: {torch.cuda.get_device_name(0)}")

    # 1. Load Model
    conf = {
        'name': 'two_view_pipeline',
        'use_lines': True,
        'extractor': {'name': 'wireframe'},
        'matcher': {
            'name': 'gluestick', 
            'weights': str(ROOT / 'GlueStick/resources/weights/checkpoint_GlueStick_MD.tar')
        },
    }
    pipeline = TwoViewPipeline(conf).to(device).eval()

    # 2. Load and Preprocess
    rgb = cv2.imread(rgb_path)
    depth = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
    if rgb is None: return

    # Normalize image to [0, 1] and move to device
    # img_tensor = torch.from_numpy(rgb).permute(2, 0, 1).float()[None].to(device) / 255.0
    gray = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY)
    img_tensor = torch.from_numpy(gray).float()[None, None].to(device) / 255.0

    # 3. Inference
    with torch.no_grad():
        pred = pipeline({'image0': img_tensor, 'image1': img_tensor})

    # 4. Filter Lines by Depth
    lines = pred['lines0'][0].cpu().numpy()
    h, w = depth.shape[:2]
    
    # We use a mask to filter lines where both endpoints have valid depth
    # Replica depth 0 is usually a "no-hit" or invalid pixel
    valid_lines = []
    for line in lines:
        p1, p2 = line[0].astype(int), line[1].astype(int)
        
        # Boundary clipping
        p1 = np.clip(p1, [0, 0], [w-1, h-1])
        p2 = np.clip(p2, [0, 0], [w-1, h-1])

        if depth[p1[1], p1[0]] > 0 and depth[p2[1], p2[0]] > 0:
            valid_lines.append(line)

    valid_lines = np.array(valid_lines)
    
    # 5. Save Data for Registration
    np.save("structural_lines.npy", valid_lines)
    print(f"Extracted {len(valid_lines)} structural lines.")
    
    # Optional: Quick check image
    for l in valid_lines:
        cv2.line(rgb, tuple(l[0].astype(int)), tuple(l[1].astype(int)), (0, 255, 0), 2)
    cv2.imwrite("debug_lines.jpg", rgb)

if __name__ == "__main__":
    run_clean_extraction()