
from dataclasses import dataclass
import numpy as np
from typing import Optional, Dict

@dataclass
class FramePacket:
    rgb: np.ndarray
    depth: Optional[np.ndarray]
    intrinsics: Optional[Dict]
    timestamp: float
    source: str
