"""
src.tracking - Dev 1 Module: Predict-Correct Hand Tracking, 3D Kinematics & Dwell Timer.

Branch: `feat/tracking`
Tickets: [T03], [T04], [T05], [T06]
Exports planned: Hand3DPose, RawHandDetection, RawHandDetector,
KalmanConfig, KalmanEstimate, KalmanLandmarkEstimator, TrackingPipeline.

Uses PEP 562 lazy loading for MediaPipe/OpenCV-backed symbols (`RawHandDetection`,
`RawHandDetector`) so pure-NumPy imports such as `import src.tracking.kinematics`
or `from src.tracking import KalmanLandmarkEstimator` never pull MediaPipe,
OpenCV, or Matplotlib into `sys.modules`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, List

from .kalman_estimator import KalmanConfig, KalmanEstimate, KalmanLandmarkEstimator
from .kinematics import Hand3DPose, generate_simulated_hand_pose
from .pipeline import GestureMode, TrackingPipeline, TrackingPipelineConfig

if TYPE_CHECKING:
    from .detector import RawHandDetection, RawHandDetector

_LAZY_DETECTOR_EXPORTS = frozenset({"RawHandDetection", "RawHandDetector"})

__all__ = [
    "Hand3DPose",
    "generate_simulated_hand_pose",
    "KalmanConfig",
    "KalmanEstimate",
    "KalmanLandmarkEstimator",
    "GestureMode",
    "TrackingPipeline",
    "TrackingPipelineConfig",
    "RawHandDetection",
    "RawHandDetector",
]


def __getattr__(name: str) -> Any:
    if name in _LAZY_DETECTOR_EXPORTS:
        from . import detector as _detector

        return getattr(_detector, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> List[str]:
    return sorted(set(globals()) | set(__all__))
