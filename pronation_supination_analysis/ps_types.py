from dataclasses import dataclass
from typing import Dict, Optional

@dataclass
class Point:
    x: float
    y: float
    xn: float
    yn: float
    z: Optional[float] = None
    conf: Optional[float] = None

@dataclass
class FrameOutput:
    frame_index: int
    time_ms: int
    landmarks: Dict[str, Point]
    forearm: Dict[str, Point]