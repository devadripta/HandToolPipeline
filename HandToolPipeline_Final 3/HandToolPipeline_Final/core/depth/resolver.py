
from core.depth.midas_large import GLOBAL_MIDAS

def resolve_depth(frame):
    if frame.depth is not None:
        return frame.depth
    return GLOBAL_MIDAS.predict(frame.rgb)
