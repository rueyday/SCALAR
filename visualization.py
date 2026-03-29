import open3d as o3d

# Read as a LineSet instead of a PointCloud
line_set = o3d.io.read_line_set("mono_pl_slam_results/lines_3d.ply")

o3d.visualization.draw_geometries([line_set])