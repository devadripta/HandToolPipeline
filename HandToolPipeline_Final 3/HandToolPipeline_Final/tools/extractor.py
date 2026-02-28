import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree


class ToolExtractor:
    def __init__(self, hand_margin=0.04, max_scene_points=100_000):
        """
        hand_margin: radius around hand points to exclude (relative depth space)
        max_scene_points: cap scene points for CPU safety
        """
        self.hand_margin = hand_margin
        self.max_scene_points = max_scene_points

    def subtract_hands(self, scene_pcd, hand_pcds):
        """
        scene_pcd: Open3D tensor PointCloud
        hand_pcds: list of Open3D tensor PointClouds

        returns: Open3D tensor PointCloud (scene minus hands)
        """

        # --- Extract scene points ---
        scene_pts = scene_pcd.point.positions.numpy()

        if len(scene_pts) == 0:
            return scene_pcd

        # --- Downsample scene for performance ---
        if len(scene_pts) > self.max_scene_points:
            idx = np.random.choice(
                len(scene_pts), self.max_scene_points, replace=False
            )
            scene_pts = scene_pts[idx]

        # --- Collect hand points ---
        hand_pts_list = [
            h.point.positions.numpy()
            for h in hand_pcds
            if len(h.point.positions) > 0
        ]

        if len(hand_pts_list) == 0:
            # No hands → nothing to subtract
            tool_pcd = o3d.t.geometry.PointCloud()
            tool_pcd.point.positions = o3d.core.Tensor(
                scene_pts, dtype=o3d.core.Dtype.Float32
            )
            return tool_pcd

        hand_pts = np.concatenate(hand_pts_list, axis=0)

        # --- KD-Tree nearest-neighbor query ---
        tree = cKDTree(hand_pts)
        dists, _ = tree.query(scene_pts, k=1)

        # --- Keep points sufficiently far from hands ---
        tool_pts = scene_pts[dists > self.hand_margin]

        # --- Build output point cloud ---
        tool_pcd = o3d.t.geometry.PointCloud()
        tool_pcd.point.positions = o3d.core.Tensor(
            tool_pts, dtype=o3d.core.Dtype.Float32
        )

        return tool_pcd
