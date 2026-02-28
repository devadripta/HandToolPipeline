
import cv2, time
from core.frame_packet import FramePacket
from sources.base import BaseFrameSource

class YouTubeSource(BaseFrameSource):
    def __init__(self, path):
        self.cap = cv2.VideoCapture(path)

    def has_next(self):
        return self.cap.isOpened()

    def next(self):
        ret, frame = self.cap.read()
        if not ret:
            raise StopIteration
        return FramePacket(frame, None, None, time.time(), "youtube")

    def reset(self):
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    def close(self):
        self.cap.release()
