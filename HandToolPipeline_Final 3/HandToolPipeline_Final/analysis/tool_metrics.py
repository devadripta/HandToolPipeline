import numpy as np

class ToolMotion:
    def __init__(self):
        self.prev = None
        self.prev_vel = None

    def update(self, centroid, dt=1/30):
        if self.prev is None:
            self.prev = centroid
            return {"speed": 0.0, "accel": 0.0}

        vel = (centroid - self.prev) / dt
        speed = np.linalg.norm(vel)

        accel = 0.0
        if self.prev_vel is not None:
            accel = np.linalg.norm((vel - self.prev_vel) / dt)

        self.prev = centroid
        self.prev_vel = vel

        return {"speed": speed, "accel": accel}
