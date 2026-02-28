
import mediapipe as mp

class HandDetector:
    def __init__(self):
        self.hands = mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.6
        )

    def detect(self, rgb):
        res = self.hands.process(rgb[..., ::-1])
        out = []
        if res.multi_hand_landmarks:
            for lm, handed in zip(res.multi_hand_landmarks, res.multi_handedness):
                pts = [(int(p.x * rgb.shape[1]), int(p.y * rgb.shape[0])) for p in lm.landmark]
                out.append({
                    "keypoints_2d": pts,
                    "handedness": handed.classification[0].label.lower()
                })
        return out
