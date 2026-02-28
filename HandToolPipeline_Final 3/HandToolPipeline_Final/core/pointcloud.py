
import numpy as np
import open3d as o3d

def framepacket_to_pointcloud(frame, depth):
    rgb = frame.rgb.astype(np.float32) / 255.0
    depth = depth.astype(np.float32)
    H, W = depth.shape

    if frame.intrinsics is None:
        fx = fy = max(H, W)
        cx = W / 2
        cy = H / 2
    else:
        fx, fy = frame.intrinsics["fx"], frame.intrinsics["fy"]
        cx, cy = frame.intrinsics["cx"], frame.intrinsics["cy"]

    u, v = np.meshgrid(np.arange(W), np.arange(H))
    Z = depth
    valid = Z > 0
    X = (u - cx) * Z / fx
    Y = (v - cy) * Z / fy

    pts = np.stack((X, Y, Z), axis=-1)[valid]
    cols = rgb.reshape(-1, 3)[valid.flatten()]

    pcd = o3d.t.geometry.PointCloud()
    pcd.point.positions = o3d.core.Tensor(pts, o3d.core.Dtype.Float32)
    pcd.point.colors = o3d.core.Tensor(cols, o3d.core.Dtype.Float32)
    return pcd
