import numpy as np

def hand_tool_distance(hand3d, tool_centroid):
    pts = np.array(hand3d["keypoints_3d"])
    dists = np.linalg.norm(pts - tool_centroid[None, :], axis=1)
    return dists.min()

def grasp_contact(dist, threshold=0.04):
    return dist < threshold
