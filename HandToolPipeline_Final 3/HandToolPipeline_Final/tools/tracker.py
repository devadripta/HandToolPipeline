import numpy as np
import open3d as o3d


class ToolTracker:
    def __init__(self, eps=0.03, min_points=500):
        self.eps = eps
        self.min_points = min_points
        self.prev_centroid = None

    def cluster(self, pcd):
        """
        pcd: Open3D tensor PointCloud
        returns: list of numpy arrays (clusters)
        """
        pts = pcd.point.positions.numpy()

        if len(pts) < self.min_points:
            return []

        labels = np.array(
            pcd.to_legacy()
               .cluster_dbscan(eps=self.eps, min_points=self.min_points)
        )

        clusters = []
        for lbl in np.unique(labels):
            if lbl == -1:
                continue
            clusters.append(pts[labels == lbl])

        return clusters

    def select_tool_cluster(self, clusters):
        """
        Conservative selection: largest coherent cluster
        """
        if not clusters:
            return None

        clusters = sorted(clusters, key=lambda c: len(c), reverse=True)
        return clusters[0]

    def update(self, tool_candidate_pcd):
        clusters = self.cluster(tool_candidate_pcd)
        tool_pts = self.select_tool_cluster(clusters)

        if tool_pts is None:
            return None, None

        centroid = tool_pts.mean(axis=0)
        self.prev_centroid = centroid

        tool_pcd = o3d.t.geometry.PointCloud()
        tool_pcd.point.positions = o3d.core.Tensor(
            tool_pts, o3d.core.Dtype.Float32
        )

        return tool_pcd, centroid
