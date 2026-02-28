import cv2
import numpy as np
from collections import deque
import mediapipe as mp

MP_CONNECTIONS = mp.solutions.hands.HAND_CONNECTIONS



class OverlayRenderer:
    def __init__(self, trail_len=30):
        self.trail = deque(maxlen=trail_len)

    # ---------- Hand overlay ----------
    def draw_hands(self, frame, hands_2d):
        h, w, _ = frame.shape
        for hand in hands_2d:
            if "landmarks" not in hand:
                continue
            lm = hand["landmarks"]
            pts = []
            for p in lm.landmark:
                x = int(p.x * w)
                y = int(p.y * h)
                pts.append((x, y))
                cv2.circle(frame, (x, y), 3, (0, 0, 255), -1)
        
        # Draw skeleton
        for i, j in MP_CONNECTIONS:
            p1 = pts[i]
            p2 = pts[j]
            cv2.line(frame, p1, p2, (0, 0, 255), 2)
        
        return frame

    # ---------- Tool centroid + trail ----------
    def draw_tool_centroid(self, frame, centroid_3d, intrinsics, color=(0, 255, 0)):
        if centroid_3d is None:
            return frame

        # Project 3D -> 2D
        fx, fy, cx, cy = intrinsics
        X, Y, Z = centroid_3d
        if Z <= 1e-6:
            return frame

        u = int(fx * X / Z + cx)
        v = int(fy * Y / Z + cy)

        self.trail.append((u, v))

        # Draw trail
        for i in range(1, len(self.trail)):
            cv2.line(frame, self.trail[i - 1], self.trail[i], (0, 200, 0), 2)

        # Draw centroid
        cv2.circle(frame, (u, v), 6, color, -1)
        return frame

    # ---------- Tool envelope (non-rigid safe) ----------
    def draw_tool_envelope(self, frame, tool_pcd, intrinsics, color=(0, 255, 0)):
        if tool_pcd is None or len(tool_pcd.point.positions) < 10:
            return frame

        pts3d = tool_pcd.point.positions.numpy()
        fx, fy, cx, cy = intrinsics

        # Project to 2D
        zs = pts3d[:, 2]
        valid = zs > 1e-6
        pts3d = pts3d[valid]
        zs = zs[valid]

        us = (fx * pts3d[:, 0] / zs + cx).astype(np.int32)
        vs = (fy * pts3d[:, 1] / zs + cy).astype(np.int32)

        pts2d = np.stack([us, vs], axis=1)

        # Convex hull for envelope
        if len(pts2d) >= 3:
            hull = cv2.convexHull(pts2d)
            overlay = frame.copy()
            cv2.fillPoly(overlay, [hull], color)
            cv2.addWeighted(overlay, 0.2, frame, 0.8, 0, frame)

        return frame

    # ---------- Feedback text ----------
    def draw_feedback(self, frame, feedback_lines, origin=(10, 30)):
        y = origin[1]
        for line in feedback_lines:
            cv2.putText(frame, line, (origin[0], y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            y += 22
        return frame
