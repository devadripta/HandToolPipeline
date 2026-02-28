
import numpy as np

def lift_hand(hand2d, depth, intrinsics):
    H, W = depth.shape
    if intrinsics is None:
        fx = fy = max(H, W)
        cx = W / 2
        cy = H / 2
    else:
        fx, fy, cx, cy = intrinsics["fx"], intrinsics["fy"], intrinsics["cx"], intrinsics["cy"]

    pts = []
    for u, v in hand2d["keypoints_2d"]:
        u = max(0, min(W-1, u))
        v = max(0, min(H-1, v))
        Z = depth[v, u]
        X = (u - cx) * Z / fx
        Y = (v - cy) * Z / fy
        pts.append([X, Y, Z])

    return {"handedness": hand2d["handedness"], "keypoints_3d": np.array(pts, dtype="float32")}
