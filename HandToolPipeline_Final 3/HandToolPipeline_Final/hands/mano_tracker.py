import numpy as np
from scipy.spatial import ConvexHull, distance_matrix

def enclosed_area(hand3d):
    pts = np.array(hand3d["keypoints_3d"])
    if len(pts) < 3:
        return 0.0
    hull = ConvexHull(pts[:, :2])
    return hull.area

def finger_separation(hand3d):
    pts = np.array(hand3d["keypoints_3d"])
    return distance_matrix(pts, pts)

def grasp_aperture(hand3d):
    # Thumb tip (4), Index tip (8) in MediaPipe
    thumb = np.array(hand3d["keypoints_3d"][4])
    index = np.array(hand3d["keypoints_3d"][8])
    return np.linalg.norm(thumb - index)
