import cv2
import time
import numpy as np


class FramePacket:
    """
    Unified frame container used throughout the pipeline.
    """

    def __init__(self, rgb, depth, intrinsics, timestamp):
        self.rgb = rgb
        self.depth = depth
        self.intrinsics = intrinsics
        self.timestamp = timestamp


class VideoSource:
    """
    Generic RGB video source (mp4 / mov / avi / YouTube-downloaded files).
    Produces FramePacket-compatible output.
    """

    def __init__(self, path):
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open video file: {path}")

        # Read resolution
        w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        # Reasonable pinhole approximation
        fx = fy = 0.9 * max(w, h)
        cx = w / 2.0
        cy = h / 2.0

        # 🔑 IMPORTANT: intrinsics as DICT (pipeline contract)
        self.intrinsics = {
            "fx": fx,
            "fy": fy,
            "cx": cx,
            "cy": cy
        }

    def next(self):
        ret, frame = self.cap.read()
        if not ret:
            return None

        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        return FramePacket(
            rgb=frame,
            depth=None,              # no depth → MiDaS will be used
            intrinsics=self.intrinsics,
            timestamp=time.time()
        )

    def close(self):
        self.cap.release()
