"""
Optional async vision slot for F1TENTH head-to-head rival/low-obstacle detection.

Official RoboRacer/F1TENTH rules allow monocular or stereo/RGB-D cameras for
raw-data onboard processing (no built-in VIO/SLAM pose chips). City-traffic
YOLO weights are intentionally NOT loaded here; attach a dedicated lightweight
F1TENTH rival detector when racing H2H with a camera.
"""

from dataclasses import dataclass
from typing import Any, List, Optional, Protocol


@dataclass
class VisionRivalObservation:
    """Single rival/low-obstacle observation in the ego car body frame."""

    x_rel_m: float
    y_rel_m: float
    vx_rel_mps: float = 0.0
    vy_rel_mps: float = 0.0
    confidence: float = 1.0
    label: str = "f1tenth_rival"


class F1TenthVisionRivalSlot(Protocol):
    """Lightweight protocol for optional camera-based F1TENTH rival detection."""

    def detect_rivals(
        self,
        frame_bgr: Optional[Any],
        timestamp_sec: float = 0.0,
    ) -> List[VisionRivalObservation]: ...


class NullVisionRivalSlot:
    """Zero-overhead default slot used when no F1TENTH vision detector is attached."""

    def detect_rivals(
        self,
        frame_bgr: Optional[Any],
        timestamp_sec: float = 0.0,
    ) -> List[VisionRivalObservation]:
        return []
