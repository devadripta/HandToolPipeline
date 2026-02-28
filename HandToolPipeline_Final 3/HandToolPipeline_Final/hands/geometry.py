
import numpy as np
import open3d as o3d

def hand_pointcloud(scene_pcd, hand3d, radius=0.03, max_points=5000):
    import numpy as np
    import open3d as o3d

    pts = scene_pcd.point.positions.numpy()
    mask = np.zeros(len(pts), dtype=bool)

    for joint in hand3d["keypoints_3d"]:
        d = np.linalg.norm(pts - joint[None, :], axis=1)
        mask |= d < radius

    hand_pts = pts[mask]

    # 🔽 CRITICAL: downsample hand geometry
    if len(hand_pts) > max_points:
        idx = np.random.choice(len(hand_pts), max_points, replace=False)
        hand_pts = hand_pts[idx]

    hp = o3d.t.geometry.PointCloud()
    hp.point.positions = o3d.core.Tensor(hand_pts, o3d.core.Dtype.Float32)
    return hp
