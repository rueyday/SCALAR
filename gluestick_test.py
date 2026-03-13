import sys
import os
import cv2
import torch
import numpy as np
import open3d as o3d
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.append(str(ROOT / "GlueStick"))
from gluestick.models.two_view_pipeline import TwoViewPipeline

def main():
    data_path = Path("/home/rueyday/Downloads/chess/seq-01")
    num_frames = 1000
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 7-Scenes standard Kinect Intrinsics
    K = np.array([[585.0, 0, 320.0], 
                  [0, 585.0, 240.0], 
                  [0, 0, 1]])
    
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
    
    all_files = sorted(os.listdir(data_path))
    color_files = [f for f in all_files if f.endswith('.color.png')][:num_frames]
    
    all_world_lines = []
    
    print(f"Lifting lines from {len(color_files)} frames in 7-Scenes...")
    
    for filename in color_files:
        prefix = filename.split('.')[0]
        
        rgb_path = data_path / f"{prefix}.color.png"
        depth_path = data_path / f"{prefix}.depth.png"
        pose_path = data_path / f"{prefix}.pose.txt"

        if not (depth_path.exists() and pose_path.exists()):
            continue
        
        rgb = cv2.imread(str(rgb_path))
        depth = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
        pose = np.loadtxt(str(pose_path))
        depth_m = depth.astype(float) / 1000.0
        
        gray = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY)
        img_t = torch.from_numpy(gray).float()[None, None].to(device) / 255.0

        with torch.no_grad():
            pred = pipeline({'image0': img_t, 'image1': img_t})

        lines_2d = pred['lines0'][0].cpu().numpy()
        h, w = depth.shape[:2]

        for line in lines_2d:
            p1_2d, p2_2d = line[0], line[1]
            u1, v1 = np.clip(p1_2d, [0, 0], [w-1, h-1]).astype(int)
            u2, v2 = np.clip(p2_2d, [0, 0], [w-1, h-1]).astype(int)

            d1, d2 = depth_m[v1, u1], depth_m[v2, u2]
            
            if d1 > 0.05 and d2 > 0.05 and d1 < 10.0 and d2 < 10.0:
                p1_cam = np.array([(u1 - K[0, 2]) * d1 / K[0, 0], (v1 - K[1, 2]) * d1 / K[1, 1], d1, 1.0])
                p2_cam = np.array([(u2 - K[0, 2]) * d2 / K[0, 0], (v2 - K[1, 2]) * d2 / K[1, 1], d2, 1.0])
                
                p1_world = (pose @ p1_cam)[:3]
                p2_world = (pose @ p2_cam)[:3]
                all_world_lines.append((p1_world, p2_world))
    
    line_set = o3d.geometry.LineSet()
    pts, edges = [], []
    for j, (p1, p2) in enumerate(all_world_lines):
        pts.extend([p1, p2])
        edges.append([2*j, 2*j + 1])

    line_set.points = o3d.utility.Vector3dVector(np.array(pts))
    line_set.lines = o3d.utility.Vector2iVector(np.array(edges))
    line_set.paint_uniform_color([1, 0, 0])

    print(f"Stitched {len(all_world_lines)} lines.")
    o3d.visualization.draw_geometries([line_set])

if __name__ == "__main__":
    main()