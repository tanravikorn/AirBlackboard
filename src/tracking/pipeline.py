"""
pipeline.py - Unified Predict-Correct Hand Tracking Pipeline, 1F/2F Gesture & Dwell Timer.

Unifies raw MediaPipe hand detection (`RawHandDetector`), live-switchable landmark
estimators (`TrackerMode.KALMAN`, `TrackerMode.ONE_EURO`, `TrackerMode.RAW`),
3D SO(3)- and scale-invariant 1-Finger Draw / 2-Finger Hover (`1F_2F`) gesture
detection with Schmitt Trigger hysteresis and a dedicated scalar 1-Euro filter,
and the GoodNotes Hold-to-Snap stationary dwell timer into a single
`TrackingPipeline` conforming strictly to `src.contracts.TrackingPipelineProtocol`.

Gesture contract (`1F_2F`)
--------------------------
- **1-Finger Draw (`PINCH_START` / `PINCHING`)**: Index finger extended
  (`straightness >= index_enter_straightness`) AND middle finger curled
  (`straightness <= middle_curl_enter`). Active cursor tracks `INDEX_TIP`
  directly (zero Heisenberg pinch drift).
- **2-Finger Hover / Rest (`HOVER` / `PINCH_STOP`)**: Middle finger extended
  (`straightness >= middle_extend_exit`, e.g., 2-finger hover or open palm) OR
  index finger curled (`straightness < index_exit_straightness`, e.g., fist).
- **Eraser (`is_eraser_gesture`)**: Always `False` so relaxing into 2 fingers or
  an open palm never triggers accidental erasing; users switch to Eraser via the
  Air-Toolbar or `E` key.

Design invariants
-----------------
- Pure-NumPy at import time: `RawHandDetector` (MediaPipe/OpenCV) is imported
  lazily inside `TrackingPipeline.__init__` only when no custom detector is injected.
- Single-stage filtering only: raw detections are unfiltered, and active cursor
  coordinates are derived directly from the single active estimator's landmarks
  (eliminating v1 double-filtering lag).
- Zero imports from `src.legacy_*`.

Units
-----
- `timestamp`, `dt`, `default_dt`, `max_dwell_dt`, `dwell_duration_sec`: seconds (s)
- `cursor_xy`, `predicted_cursor_xy`, `measured_cursor_xy`, `dwell_radius_px`: pixels (px)
- `pinch_dist_3d_m`, `ref_scale`: meters (m) — 3D middle-finger chord ||MIDDLE_TIP - MIDDLE_MCP||
- `pinch_ratio`, `pinch_progress`, `*_straightness`, `middle_*`: dimensionless in [0.0, 1.0]
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from pathlib import Path
import sys
from typing import Any, Optional, Tuple, Union

import numpy as np

from src.contracts import (
    HandTrackingFrame,
    INDEX_DIP,
    INDEX_MCP,
    INDEX_PIP,
    INDEX_TIP,
    MIDDLE_DIP,
    MIDDLE_MCP,
    MIDDLE_PIP,
    MIDDLE_TIP,
    PinchState,
    THUMB_TIP,
    TrackerMode,
    TrackingStatus,
    clamp_unit,
)
from src.filters import OneEuroFilter

from .kalman_estimator import KalmanConfig, KalmanEstimate, KalmanLandmarkEstimator
from .kinematics import Hand3DPose

_NUM_LANDMARKS: int = 21
_MAX_FINITE_METRIC: float = sys.float_info.max
_ONE_EURO_MAX_DT: float = 1.0
_ONE_EURO_MIN_DT: float = 1e-3


class GestureMode(Enum):
    """Live-switchable 3D hand gesture interaction mode for A/B comparison."""

    ONE_FINGER = "1F_2F"     # 1-Finger Draw (INDEX_TIP) / 2-Finger Hover (default)
    PINCH_3D = "3D_PINCH"    # Pure-% 3D Thumb+Index Draw / Thumb+Middle Instant Eraser


def _is_finite_number(value: Any) -> bool:
    """Return True iff `value` is a finite int/float (explicitly rejecting bool)."""
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(float(value))
    )


def _index_tip_xy(landmarks_pixel: np.ndarray) -> Tuple[float, float]:
    """Extract 2D pixel coordinates (px) of `INDEX_TIP` as the active stylus cursor."""
    return (float(landmarks_pixel[INDEX_TIP, 0]), float(landmarks_pixel[INDEX_TIP, 1]))


def _midpoint_xy(landmarks_pixel: np.ndarray, tip_idx: int) -> Tuple[float, float]:
    """Compute overflow-safe 2D pixel midpoint (px) between `THUMB_TIP` and `tip_idx`."""
    mid = 0.5 * landmarks_pixel[THUMB_TIP] + 0.5 * landmarks_pixel[tip_idx]
    return (float(mid[0]), float(mid[1]))


def _safe_dist_3d(a: np.ndarray, b: np.ndarray) -> float:
    """Overflow-safe 3D Euclidean distance ||a - b|| via max-scaling (zero RuntimeWarning)."""
    with np.errstate(over="ignore", invalid="ignore"):
        diff = np.abs(a - b)
        scale = float(np.max(diff))
        if scale == 0.0:
            return 0.0
        if not math.isfinite(scale):
            return float("inf")
        scaled = diff / scale
        return float(scale * math.sqrt(float(np.sum(scaled * scaled))))


def _finger_straightness_3d(
    world_3d: np.ndarray,
    mcp: int,
    pip: int,
    dip: int,
    tip: int,
) -> Tuple[float, float]:
    """
    Compute `(chord_m, straightness)` for a 4-joint finger chain in 3D metric space.

    `straightness = ||TIP - MCP|| / (||PIP - MCP|| + ||DIP - PIP|| + ||TIP - DIP||)`
    lies strictly in `[0.0, 1.0]` and is 100% invariant to 3D translation, uniform
    hand scaling, and arbitrary SO(3) 3D rotations (Pitch/Yaw/Roll).
    """
    seg1 = _safe_dist_3d(world_3d[mcp], world_3d[pip])
    seg2 = _safe_dist_3d(world_3d[pip], world_3d[dip])
    seg3 = _safe_dist_3d(world_3d[dip], world_3d[tip])
    chord = _safe_dist_3d(world_3d[mcp], world_3d[tip])
    with np.errstate(over="ignore", invalid="ignore"):
        bone_sum = seg1 + seg2 + seg3
    if not (math.isfinite(chord) and math.isfinite(bone_sum)) or bone_sum <= 1e-9:
        return chord, 0.0
    return chord, clamp_unit(chord / bone_sum)


def _sanitize_metric(value: float) -> float:
    """Clamp non-negative scalar telemetry so HandTrackingFrame never leaks inf/NaN."""
    if math.isfinite(value):
        return max(0.0, float(value))
    return _MAX_FINITE_METRIC


@dataclass(frozen=True)
class TrackingPipelineConfig:
    """
    Configuration for `TrackingPipeline` covering estimator mode, single-stage
    `OneEuroFilter` tuning, 3D SO(3)-invariant 1F/2F Schmitt-trigger thresholds,
    and GoodNotes Hold-to-Snap dwell timer bounds.
    """

    # Active estimation backend (live-switchable via `set_mode`) & gesture mode (`set_gesture_mode`)
    tracker_mode: TrackerMode = TrackerMode.KALMAN
    gesture_mode: GestureMode = GestureMode.ONE_FINGER
    kalman_config: Optional[KalmanConfig] = None

    # Single-stage 1-Euro filter tuning for TrackerMode.ONE_EURO
    # 2D pixel speeds are ~0..1000 px/s; 3D metric speeds are ~0..0.5 m/s (~1000x smaller).
    one_euro_2d_min_cutoff: float = 1.0
    one_euro_2d_beta: float = 0.015
    one_euro_2d_d_cutoff: float = 1.0
    one_euro_3d_min_cutoff: float = 1.5
    one_euro_3d_beta: float = 15.0
    one_euro_3d_d_cutoff: float = 1.0

    # 3D SO(3)- & scale-invariant 1F/2F Schmitt Trigger thresholds (straightness in (0, 1))
    #   Enter DRAW (1-Finger) : index >= 0.78 AND middle <= 0.72
    #   Exit to HOVER (2-Finger / Fist / Open Palm) : index < 0.68 OR middle >= 0.82
    index_enter_straightness: float = 0.78
    index_exit_straightness: float = 0.68
    middle_curl_enter: float = 0.72
    middle_extend_exit: float = 0.82

    # Dedicated translation- & SO(3)-invariant scalar 1-Euro filter on [idx_str, mid_str]
    # Tuned for dimensionless [0.0, 1.0] straightness speeds (~0..15 /s)
    gesture_filter_min_cutoff: float = 2.0
    gesture_filter_beta: float = 1.5
    gesture_filter_d_cutoff: float = 1.0

    # Pure-% 3D Metric Pinch thresholds (used when `gesture_mode == GestureMode.PINCH_3D`)
    # Ratio (% of anatomical palm scale) is strictly primary across normal hands (4-12.5 cm);
    # `pinch_*_distance_m` acts purely as an upper safety ceiling for oversized hands.
    pinch_enter_distance_m: float = 0.030   # 3.0 cm safety cap
    pinch_exit_distance_m: float = 0.044    # 4.4 cm safety cap
    pinch_enter_ratio: float = 0.24         # 24% of palm scale (primary enter)
    pinch_exit_ratio: float = 0.34          # 34% of palm scale (crisp 10% deadband)
    pinch_filter_min_cutoff: float = 2.0    # Scalar 1-Euro min_cutoff (Hz) on [dist_idx, dist_mid]
    pinch_filter_beta: float = 30.0         # Scalar 1-Euro beta (metric speeds ~0..0.5 m/s)
    pinch_filter_d_cutoff: float = 1.0      # Scalar 1-Euro derivative cutoff (Hz)
    enable_rigid_palm_scale: bool = True    # Active-stroke lower-bound EMA palm anchor

    # Configurable enter/release confirmation debounce (consecutive MEASURED frames)
    gesture_enter_debounce_frames: int = 1
    gesture_release_debounce_frames: int = 1

    # GoodNotes Hold-to-Snap stationary dwell timer
    dwell_radius_px: float = 10.0          # Maximum drift from stillness anchor (px)
    max_dwell_dt: float = 0.1              # Cap per-frame dwell increment on stall spikes (s)
    default_dt: float = 1.0 / 60.0         # Initial frame dt fallback (s)

    # RawHandDetector defaults (used only when no detector is injected)
    model_path: Union[str, Path] = "models/hand_landmarker.task"
    min_detection_confidence: float = 0.5
    min_presence_confidence: float = 0.5
    min_tracking_confidence: float = 0.5

    def __post_init__(self) -> None:
        if not isinstance(self.tracker_mode, TrackerMode):
            raise TypeError(
                f"tracker_mode must be a TrackerMode enum, got {self.tracker_mode!r}"
            )
        if not isinstance(self.gesture_mode, GestureMode):
            raise TypeError(
                f"gesture_mode must be a GestureMode enum, got {self.gesture_mode!r}"
            )
        if self.kalman_config is not None and not isinstance(self.kalman_config, KalmanConfig):
            raise TypeError(
                f"kalman_config must be KalmanConfig or None, got {type(self.kalman_config).__name__}"
            )
        if not isinstance(self.enable_rigid_palm_scale, bool):
            raise TypeError(
                f"TrackingPipelineConfig.enable_rigid_palm_scale must be a bool, "
                f"got {self.enable_rigid_palm_scale!r}"
            )

        for deb_name, deb_val in (
            ("gesture_enter_debounce_frames", self.gesture_enter_debounce_frames),
            ("gesture_release_debounce_frames", self.gesture_release_debounce_frames),
        ):
            if isinstance(deb_val, bool) or not isinstance(deb_val, int) or deb_val < 1:
                raise ValueError(
                    f"TrackingPipelineConfig.{deb_name} must be an int >= 1, got {deb_val!r}"
                )

        positive_fields = (
            ("one_euro_2d_min_cutoff", self.one_euro_2d_min_cutoff),
            ("one_euro_2d_d_cutoff", self.one_euro_2d_d_cutoff),
            ("one_euro_3d_min_cutoff", self.one_euro_3d_min_cutoff),
            ("one_euro_3d_d_cutoff", self.one_euro_3d_d_cutoff),
            ("gesture_filter_min_cutoff", self.gesture_filter_min_cutoff),
            ("gesture_filter_d_cutoff", self.gesture_filter_d_cutoff),
            ("pinch_enter_distance_m", self.pinch_enter_distance_m),
            ("pinch_exit_distance_m", self.pinch_exit_distance_m),
            ("pinch_enter_ratio", self.pinch_enter_ratio),
            ("pinch_exit_ratio", self.pinch_exit_ratio),
            ("pinch_filter_min_cutoff", self.pinch_filter_min_cutoff),
            ("pinch_filter_d_cutoff", self.pinch_filter_d_cutoff),
            ("dwell_radius_px", self.dwell_radius_px),
            ("max_dwell_dt", self.max_dwell_dt),
            ("default_dt", self.default_dt),
        )
        for name, val in positive_fields:
            if not _is_finite_number(val) or float(val) <= 0.0:
                raise ValueError(
                    f"TrackingPipelineConfig.{name} must be a finite number > 0, got {val!r}"
                )

        non_negative_fields = (
            ("one_euro_2d_beta", self.one_euro_2d_beta),
            ("one_euro_3d_beta", self.one_euro_3d_beta),
            ("gesture_filter_beta", self.gesture_filter_beta),
            ("pinch_filter_beta", self.pinch_filter_beta),
        )
        for name, val in non_negative_fields:
            if not _is_finite_number(val) or float(val) < 0.0:
                raise ValueError(
                    f"TrackingPipelineConfig.{name} must be a finite number >= 0, got {val!r}"
                )

        unit_open_fields = (
            ("index_enter_straightness", self.index_enter_straightness),
            ("index_exit_straightness", self.index_exit_straightness),
            ("middle_curl_enter", self.middle_curl_enter),
            ("middle_extend_exit", self.middle_extend_exit),
        )
        for name, val in unit_open_fields:
            if not _is_finite_number(val) or not (0.0 < float(val) < 1.0):
                raise ValueError(
                    f"TrackingPipelineConfig.{name} must be in (0.0, 1.0), got {val!r}"
                )

        if self.index_exit_straightness >= self.index_enter_straightness:
            raise ValueError(
                "Require index_exit_straightness < index_enter_straightness, "
                f"got {self.index_exit_straightness} >= {self.index_enter_straightness}"
            )
        if self.middle_curl_enter >= self.middle_extend_exit:
            raise ValueError(
                "Require middle_curl_enter < middle_extend_exit, "
                f"got {self.middle_curl_enter} >= {self.middle_extend_exit}"
            )
        if self.pinch_enter_distance_m >= self.pinch_exit_distance_m:
            raise ValueError(
                "Require pinch_enter_distance_m < pinch_exit_distance_m, "
                f"got {self.pinch_enter_distance_m} >= {self.pinch_exit_distance_m}"
            )
        if self.pinch_enter_ratio >= self.pinch_exit_ratio:
            raise ValueError(
                "Require pinch_enter_ratio < pinch_exit_ratio, "
                f"got {self.pinch_enter_ratio} >= {self.pinch_exit_ratio}"
            )

        for conf_name, conf_val in (
            ("min_detection_confidence", self.min_detection_confidence),
            ("min_presence_confidence", self.min_presence_confidence),
            ("min_tracking_confidence", self.min_tracking_confidence),
        ):
            if not _is_finite_number(conf_val) or not (0.0 <= float(conf_val) <= 1.0):
                raise ValueError(
                    f"TrackingPipelineConfig.{conf_name} must be in [0.0, 1.0], got {conf_val!r}"
                )

        if not isinstance(self.model_path, (str, Path)) or not str(self.model_path).strip():
            raise ValueError(f"model_path must be a non-empty path, got {self.model_path!r}")


class TrackingPipeline:
    """
    Unified Dev 1 tracking engine conforming to `TrackingPipelineProtocol`.

    Pipeline stages per frame:
    1. Raw unfiltered hand detection via `RawHandDetector` (or injected detector).
    2. Single-stage landmark estimation via live-switchable `TrackerMode`
       (`KALMAN`, `ONE_EURO`, or `RAW`).
    3. 3D orthonormal kinematics (`Hand3DPose`) + rotation- & scale-invariant
       3D 1-Finger Draw / 2-Finger Hover (`1F_2F`) Schmitt-trigger state machine.
    4. Active `INDEX_TIP` cursor & Debug HUD telemetry (`predicted_cursor_xy`,
       `measured_cursor_xy`).
    5. GoodNotes Hold-to-Snap stillness dwell timer (`dwell_duration_sec`).
    """

    def __init__(
        self,
        config: Optional[TrackingPipelineConfig] = None,
        *,
        mode: Optional[TrackerMode] = None,
        gesture_mode: Optional[GestureMode] = None,
        detector: Optional[Any] = None,
        model_path: Optional[Union[str, Path]] = None,
    ) -> None:
        """
        Parameters
        ----------
        config : Optional[TrackingPipelineConfig]
            Pipeline tuning parameters. Defaults to `TrackingPipelineConfig()`.
        mode : Optional[TrackerMode]
            Optional initial `TrackerMode` overriding `config.tracker_mode`.
        detector : Optional[Any]
            Optional pre-built or mock detector implementing
            `detect_primary(frame_bgr, timestamp) -> Optional[RawHandDetection]`
            (or `detect(...)`). If None, lazily constructs `RawHandDetector`.
        model_path : Optional[Union[str, Path]]
            Optional override for MediaPipe `hand_landmarker.task` path when
            constructing the default `RawHandDetector`.
        """
        if config is None:
            resolved_config = TrackingPipelineConfig()
        elif isinstance(config, TrackingPipelineConfig):
            resolved_config = config
        else:
            raise TypeError(
                f"config must be TrackingPipelineConfig or None, got {type(config).__name__}"
            )

        if mode is not None and not isinstance(mode, TrackerMode):
            raise TypeError(f"mode must be a TrackerMode enum, got {mode!r}")
        if gesture_mode is not None and not isinstance(gesture_mode, GestureMode):
            raise TypeError(f"gesture_mode must be a GestureMode enum, got {gesture_mode!r}")

        self.config: TrackingPipelineConfig = resolved_config
        self._mode: TrackerMode = mode if mode is not None else resolved_config.tracker_mode
        self._gesture_mode: GestureMode = (
            gesture_mode if gesture_mode is not None else resolved_config.gesture_mode
        )
        self._closed: bool = False

        # Estimators (only the active mode runs per frame; zero double-filtering)
        self._kalman: KalmanLandmarkEstimator = KalmanLandmarkEstimator(
            config=resolved_config.kalman_config
        )
        self._one_euro_2d: OneEuroFilter = OneEuroFilter(
            min_cutoff=resolved_config.one_euro_2d_min_cutoff,
            beta=resolved_config.one_euro_2d_beta,
            d_cutoff=resolved_config.one_euro_2d_d_cutoff,
        )
        self._one_euro_3d: OneEuroFilter = OneEuroFilter(
            min_cutoff=resolved_config.one_euro_3d_min_cutoff,
            beta=resolved_config.one_euro_3d_beta,
            d_cutoff=resolved_config.one_euro_3d_d_cutoff,
        )
        # Dedicated translation- & SO(3)-invariant scalar 1-Euro filters for 1F/2F & 3D Pinch
        self._gesture_filter: OneEuroFilter = OneEuroFilter(
            min_cutoff=resolved_config.gesture_filter_min_cutoff,
            beta=resolved_config.gesture_filter_beta,
            d_cutoff=resolved_config.gesture_filter_d_cutoff,
        )
        self._pinch_filter_3d: OneEuroFilter = OneEuroFilter(
            min_cutoff=resolved_config.pinch_filter_min_cutoff,
            beta=resolved_config.pinch_filter_beta,
            d_cutoff=resolved_config.pinch_filter_d_cutoff,
        )

        # Schmitt-trigger draw/eraser latch, debounce & rigid palm-scale anchor state
        self._is_pinched: bool = False
        self._is_eraser_gesture: bool = False
        self._enter_confirm_count: int = 0
        self._enter_candidate_eraser: Optional[bool] = None
        self._exit_confirm_count: int = 0
        self._palm_scale_anchor: Optional[float] = None
        self._last_index_straightness: float = 0.0
        self._last_middle_straightness: float = 0.0

        # GoodNotes Hold-to-Snap dwell timer state
        self._dwell_anchor_xy: Optional[Tuple[float, float]] = None
        self._dwell_duration_sec: float = 0.0

        # Timing & last-known detection metadata (used during KALMAN GATED/COASTING)
        self._prev_timestamp: Optional[float] = None
        self._one_euro_clock: Optional[float] = None
        self._gesture_clock: Optional[float] = None
        self._pinch_clock: Optional[float] = None
        self._last_handedness: str = "Right"
        self._last_confidence: float = 0.0
        self._last_z_norm: Optional[np.ndarray] = None
        self._last_frame_shape: Tuple[int, int] = (720, 1280)
        self._last_kalman_estimate: Optional[KalmanEstimate] = None

        # Detector (lazy-loaded only when not injected so module import stays pure NumPy)
        self._owns_detector: bool = detector is None
        if detector is not None:
            self._detector: Any = detector
        else:
            from .detector import RawHandDetector

            resolved_model_path = (
                model_path if model_path is not None else resolved_config.model_path
            )
            if not isinstance(resolved_model_path, (str, Path)) or not str(resolved_model_path).strip():
                raise ValueError(
                    f"model_path must be a non-empty path, got {resolved_model_path!r}"
                )
            self._detector = RawHandDetector(
                model_path=resolved_model_path,
                num_hands=1,
                min_detection_confidence=resolved_config.min_detection_confidence,
                min_presence_confidence=resolved_config.min_presence_confidence,
                min_tracking_confidence=resolved_config.min_tracking_confidence,
            )

    @property
    def mode(self) -> TrackerMode:
        """Currently active estimation mode (`KALMAN`, `ONE_EURO`, or `RAW`)."""
        return self._mode

    @property
    def gesture_mode(self) -> GestureMode:
        """Currently active gesture mode (`GestureMode.ONE_FINGER` or `GestureMode.PINCH_3D`)."""
        return self._gesture_mode

    @property
    def is_pinched(self) -> bool:
        """True while the active gesture (`1F_2F` draw or `3D_PINCH`) latch is active."""
        return self._is_pinched

    @property
    def is_eraser_gesture(self) -> bool:
        """True while a Thumb+Middle instant eraser pinch is latched (always False in 1F/2F)."""
        return self._is_eraser_gesture

    @property
    def last_index_straightness(self) -> float:
        """Most recent 3D index finger straightness in [0.0, 1.0] (0.0 when LOST)."""
        return self._last_index_straightness

    @property
    def last_middle_straightness(self) -> float:
        """Most recent 3D middle finger straightness in [0.0, 1.0] (0.0 when LOST)."""
        return self._last_middle_straightness

    @property
    def last_kalman_estimate(self) -> Optional[KalmanEstimate]:
        """Most recent `KalmanEstimate` (innovation/Mahalanobis telemetry) in `KALMAN` mode, else None."""
        return self._last_kalman_estimate

    # ------------------------------------------------------------------
    # TrackingPipelineProtocol Lifecycle Methods
    # ------------------------------------------------------------------

    def _reset_filters(self) -> None:
        """Reset all estimator states cleanly without wiping active draw continuity."""
        self._kalman.reset()
        self._one_euro_2d.reset()
        self._one_euro_3d.reset()
        self._gesture_filter.reset()
        self._pinch_filter_3d.reset()
        self._one_euro_clock = None
        self._gesture_clock = None
        self._pinch_clock = None
        self._last_z_norm = None
        self._last_kalman_estimate = None

    def set_gesture_mode(self, mode: GestureMode) -> None:
        """
        Switch live between `GestureMode.ONE_FINGER` (`1F/2F`) and
        `GestureMode.PINCH_3D` (`3D_PINCH`) for real-time A/B comparison.

        Resets gesture latches, scalar gesture filters, and dwell timer cleanly
        while keeping the active 2D/3D landmark tracker warm (zero cursor jump).
        """
        if self._closed:
            raise RuntimeError("Cannot call set_gesture_mode() after TrackingPipeline.close().")
        if not isinstance(mode, GestureMode):
            raise TypeError(f"gesture_mode must be a GestureMode enum, got {mode!r}")
        if mode == self._gesture_mode:
            return
        self._gesture_mode = mode
        self._is_pinched = False
        self._is_eraser_gesture = False
        self._enter_confirm_count = 0
        self._enter_candidate_eraser = None
        self._exit_confirm_count = 0
        self._palm_scale_anchor = None
        self._gesture_filter.reset()
        self._pinch_filter_3d.reset()
        self._gesture_clock = None
        self._pinch_clock = None
        self._dwell_anchor_xy = None
        self._dwell_duration_sec = 0.0

    def set_mode(self, mode: TrackerMode) -> None:
        """
        Switch live between `TrackerMode.KALMAN`, `TrackerMode.ONE_EURO`, and
        `TrackerMode.RAW`, resetting filter states and dwell anchor cleanly to
        avoid position spikes on the transition frame.
        """
        if self._closed:
            raise RuntimeError("Cannot call set_mode() after TrackingPipeline.close().")
        if not isinstance(mode, TrackerMode):
            raise TypeError(f"mode must be a TrackerMode enum, got {mode!r}")
        if mode == self._mode:
            return
        self._mode = mode
        self._reset_filters()
        self._dwell_anchor_xy = None
        self._dwell_duration_sec = 0.0

    def reset(self) -> None:
        """Clear filter states, coasting counters, gesture latches, and dwell timers."""
        self._reset_filters()
        self._is_pinched = False
        self._is_eraser_gesture = False
        self._enter_confirm_count = 0
        self._enter_candidate_eraser = None
        self._exit_confirm_count = 0
        self._palm_scale_anchor = None
        self._last_index_straightness = 0.0
        self._last_middle_straightness = 0.0
        self._dwell_anchor_xy = None
        self._dwell_duration_sec = 0.0
        self._prev_timestamp = None
        self._last_handedness = "Right"
        self._last_confidence = 0.0

    def close(self) -> None:
        """Release underlying MediaPipe resources safely (idempotent)."""
        if self._closed:
            return
        self._closed = True
        self.reset()
        detector = self._detector
        self._detector = None
        if detector is not None and self._owns_detector:
            close_fn = getattr(detector, "close", None)
            if callable(close_fn):
                close_fn()

    def __enter__(self) -> TrackingPipeline:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Internal Helpers: Validation, Timing, 1F/2F Gesture & Dwell
    # ------------------------------------------------------------------

    @staticmethod
    def _validate_timestamp(timestamp: float) -> float:
        """Validate that frame timestamp (s) is a finite float (not bool)."""
        if not _is_finite_number(timestamp):
            raise ValueError(f"timestamp must be a finite float (seconds), got {timestamp!r}")
        return float(timestamp)

    @staticmethod
    def _validate_frame_bgr(frame_bgr: np.ndarray) -> Tuple[int, int]:
        """Validate BGR uint8 image contract and return `(height, width)`."""
        if not isinstance(frame_bgr, np.ndarray):
            raise ValueError(f"frame_bgr must be a numpy ndarray, got {type(frame_bgr).__name__}")
        if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
            raise ValueError(f"frame_bgr must have shape (H, W, 3), got {frame_bgr.shape}")
        if frame_bgr.dtype != np.uint8:
            raise ValueError(f"frame_bgr must have dtype uint8, got {frame_bgr.dtype}")
        return int(frame_bgr.shape[0]), int(frame_bgr.shape[1])

    @staticmethod
    def _validate_detection(detection: Any) -> Tuple[np.ndarray, np.ndarray, np.ndarray, str, float]:
        """Extract and validate defensive float64 landmark arrays from a raw detection."""
        arr_2d = np.array(detection.landmarks_2d, dtype=np.float64, copy=True)
        arr_px = np.array(detection.landmarks_pixel, dtype=np.float64, copy=True)
        arr_3d = np.array(detection.world_landmarks_3d, dtype=np.float64, copy=True)

        if arr_2d.shape != (_NUM_LANDMARKS, 3):
            raise ValueError(f"detection.landmarks_2d must have shape (21, 3), got {arr_2d.shape}")
        if arr_px.shape != (_NUM_LANDMARKS, 2):
            raise ValueError(
                f"detection.landmarks_pixel must have shape (21, 2), got {arr_px.shape}"
            )
        if arr_3d.shape != (_NUM_LANDMARKS, 3):
            raise ValueError(
                f"detection.world_landmarks_3d must have shape (21, 3), got {arr_3d.shape}"
            )
        if not (np.isfinite(arr_2d).all() and np.isfinite(arr_px).all() and np.isfinite(arr_3d).all()):
            raise ValueError("detection landmark arrays must contain only finite values")

        if not _is_finite_number(detection.confidence):
            raise ValueError(f"detection.confidence must be finite, got {detection.confidence!r}")
        conf = float(detection.confidence)
        raw_hand = detection.handedness
        handedness = (
            str(raw_hand).strip()
            if raw_hand is not None and str(raw_hand).strip()
            else "Right"
        )
        return arr_2d, arr_px, arr_3d, handedness, conf

    def _advance_one_euro_clock(self, raw_dt: Optional[float]) -> float:
        """
        Advance a strictly monotonic bounded clock for `OneEuroFilter` so huge
        epoch/float timestamps or out-of-order frames can never rewind `t_prev`
        or overflow `2 * pi * cutoff * t_e` inside `src.filters.OneEuroFilter`.
        """
        if self._one_euro_clock is None:
            self._one_euro_clock = 0.0
            return 0.0
        step = self.config.default_dt if raw_dt is None else raw_dt
        bounded_step = max(_ONE_EURO_MIN_DT, min(_ONE_EURO_MAX_DT, float(step)))
        self._one_euro_clock += bounded_step
        return self._one_euro_clock

    def _advance_gesture_clock(self, raw_dt: Optional[float]) -> float:
        """Advance a strictly monotonic bounded clock for the scalar 1F/2F `OneEuroFilter`."""
        if self._gesture_clock is None:
            self._gesture_clock = 0.0
            return 0.0
        step = self.config.default_dt if raw_dt is None else raw_dt
        bounded_step = max(_ONE_EURO_MIN_DT, min(_ONE_EURO_MAX_DT, float(step)))
        self._gesture_clock += bounded_step
        return self._gesture_clock

    def _advance_pinch_clock(self, raw_dt: Optional[float]) -> float:
        """Advance a strictly monotonic bounded clock for the scalar 3D pinch `OneEuroFilter`."""
        if self._pinch_clock is None:
            self._pinch_clock = 0.0
            return 0.0
        step = self.config.default_dt if raw_dt is None else raw_dt
        bounded_step = max(_ONE_EURO_MIN_DT, min(_ONE_EURO_MAX_DT, float(step)))
        self._pinch_clock += bounded_step
        return self._pinch_clock

    def _compute_dts(self, ts: float) -> Tuple[float, float, Optional[float]]:
        """
        Compute `(kalman_dt, dwell_dt, raw_positive_dt)` in seconds and advance
        `_prev_timestamp` monotonically. Non-monotonic timestamps yield
        `dwell_dt = 0.0` so dwell never counts backward or accumulates phantom
        time on duplicate timestamps.
        """
        if self._prev_timestamp is None:
            self._prev_timestamp = ts
            return self.config.default_dt, 0.0, None

        with np.errstate(over="ignore"):
            raw_dt = ts - self._prev_timestamp
        if raw_dt > 0.0:
            self._prev_timestamp = ts
            if not math.isfinite(raw_dt):
                return self._kalman.config.max_dt, self.config.max_dwell_dt, _ONE_EURO_MAX_DT
            kalman_dt = raw_dt
            dwell_dt = min(raw_dt, self.config.max_dwell_dt)
            return kalman_dt, dwell_dt, raw_dt

        # Duplicate or out-of-order timestamp: keep monotonic watermark, zero dwell increment,
        # and use default_dt for both Kalman and OneEuroFilter to prevent velocity impulses.
        return self.config.default_dt, 0.0, self.config.default_dt

    def _detect_primary(self, frame_bgr: np.ndarray, ts: float) -> Optional[Any]:
        """Query the underlying detector via `detect_primary` or `detect`."""
        detect_primary = getattr(self._detector, "detect_primary", None)
        if callable(detect_primary):
            return detect_primary(frame_bgr, timestamp=ts)
        detections = self._detector.detect(frame_bgr, timestamp=ts)
        return detections[0] if detections else None

    @staticmethod
    def _build_normalized_2d(
        landmarks_pixel: np.ndarray,
        z_norm: Optional[np.ndarray],
        frame_shape: Tuple[int, int],
    ) -> np.ndarray:
        """Reconstruct `(21, 3)` normalized landmarks consistent with estimated pixels."""
        height, width = frame_shape
        norm_2d = np.zeros((_NUM_LANDMARKS, 3), dtype=np.float64)
        norm_2d[:, 0] = landmarks_pixel[:, 0] / float(width)
        norm_2d[:, 1] = landmarks_pixel[:, 1] / float(height)
        if z_norm is not None:
            norm_2d[:, 2] = z_norm
        return norm_2d

    def _evaluate_gesture(
        self,
        pose: Hand3DPose,
        tracking_status: TrackingStatus,
        raw_landmarks_3d: Optional[np.ndarray] = None,
        raw_pos_dt: Optional[float] = None,
    ) -> Tuple[PinchState, float, float, float]:
        """
        Evaluate 3D SO(3)- and scale-invariant 1-Finger Draw / 2-Finger Hover (`1F_2F`)
        gesture + Schmitt Trigger hysteresis with a dedicated scalar 1-Euro filter on
        `[index_straightness, middle_straightness]` (bypassed in `TrackerMode.RAW`).

        On confirmed `TrackingStatus.MEASURED` frames in `KALMAN`/`ONE_EURO` modes,
        finger straightness is computed directly from raw 3D world landmarks and
        smoothed via `_gesture_filter` so differential 3D landmark filter lag during
        fast hand sweeps cannot distort joint geometry or break an active stroke.
        During `COASTING` or `GATED` frames, the active draw latch is frozen and
        `_gesture_filter` is not fed untrusted outliers (still reporting predicted
        3D middle-finger chord length, straightness, and progress).

        Returns
        -------
        Tuple[PinchState, float, float, float]
            `(pinch_state, mid_chord_3d_m, mid_straightness, draw_progress)`
        """
        if (
            self._mode != TrackerMode.RAW
            and tracking_status == TrackingStatus.MEASURED
            and raw_landmarks_3d is not None
        ):
            src_3d = raw_landmarks_3d
        else:
            src_3d = pose.world_landmarks_3d

        _, idx_str = _finger_straightness_3d(src_3d, INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP)
        _, mid_str = _finger_straightness_3d(
            src_3d, MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP
        )
        # Filtered 3D middle-finger chord length (meters) from the active estimator's pose
        mid_chord = _safe_dist_3d(
            pose.world_landmarks_3d[MIDDLE_MCP],
            pose.world_landmarks_3d[MIDDLE_TIP],
        )

        if self._mode != TrackerMode.RAW and tracking_status == TrackingStatus.MEASURED:
            if math.isfinite(idx_str) and math.isfinite(mid_str):
                gest_ts = self._advance_gesture_clock(raw_pos_dt)
                raw_pair = np.array([idx_str, mid_str], dtype=np.float64)
                with np.errstate(over="ignore", invalid="ignore"):
                    filt_pair = np.asarray(
                        self._gesture_filter.filter(raw_pair, timestamp=gest_ts),
                        dtype=np.float64,
                    )
                if np.isfinite(filt_pair).all():
                    idx_str = clamp_unit(float(filt_pair[0]))
                    mid_str = clamp_unit(float(filt_pair[1]))
                else:
                    self._gesture_filter.reset()
                    self._gesture_clock = 0.0
                    with np.errstate(over="ignore", invalid="ignore"):
                        self._gesture_filter.filter(raw_pair, timestamp=0.0)
            else:
                self._gesture_filter.reset()
                self._gesture_clock = None

        self._last_index_straightness = idx_str
        self._last_middle_straightness = mid_str

        if tracking_status != TrackingStatus.MEASURED:
            pinch_state = PinchState.PINCHING if self._is_pinched else PinchState.HOVER
        elif not self._is_pinched:
            self._exit_confirm_count = 0
            enter_draw = (
                idx_str >= self.config.index_enter_straightness
                and mid_str <= self.config.middle_curl_enter
            )
            if enter_draw:
                self._enter_confirm_count += 1
                if self._enter_confirm_count >= self.config.gesture_enter_debounce_frames:
                    self._is_pinched = True
                    self._enter_confirm_count = 0
                    pinch_state = PinchState.PINCH_START
                else:
                    pinch_state = PinchState.HOVER
            else:
                self._enter_confirm_count = 0
                pinch_state = PinchState.HOVER
        else:
            self._enter_confirm_count = 0
            exit_draw = (
                idx_str < self.config.index_exit_straightness
                or mid_str >= self.config.middle_extend_exit
            )
            if exit_draw:
                self._exit_confirm_count += 1
                if self._exit_confirm_count >= self.config.gesture_release_debounce_frames:
                    self._is_pinched = False
                    self._exit_confirm_count = 0
                    pinch_state = PinchState.PINCH_STOP
                else:
                    pinch_state = PinchState.PINCHING
            else:
                self._exit_confirm_count = 0
                pinch_state = PinchState.PINCHING

        # Continuous, monotonic draw readiness in [0.0 (2-finger/fist hover), 1.0 (1-finger draw)]
        if idx_str < self.config.index_exit_straightness or (
            not self._is_pinched and idx_str < self.config.index_enter_straightness
        ):
            progress = 0.0
        else:
            progress = clamp_unit(
                (self.config.middle_extend_exit - mid_str)
                / (self.config.middle_extend_exit - self.config.middle_curl_enter)
            )

        return (
            pinch_state,
            _sanitize_metric(mid_chord),
            _sanitize_metric(mid_str),
            progress,
        )

    def _effective_pinch_thresholds_m(self, ref_scale: float) -> Tuple[float, float]:
        """
        Compute scale-consistent effective `(eff_enter_m, eff_exit_m)` thresholds in meters
        for `GestureMode.PINCH_3D`. Skeleton-proportional ratio (`pinch_*_ratio * ref_scale`)
        is strictly primary across normal hands (4-12.5 cm), while `pinch_*_distance_m` acts
        purely as an upper safety ceiling for oversized hands.
        """
        eff_exit_m = min(
            self.config.pinch_exit_distance_m,
            self.config.pinch_exit_ratio * ref_scale,
        )
        raw_enter_m = min(
            self.config.pinch_enter_distance_m,
            self.config.pinch_enter_ratio * ref_scale,
        )
        min_deadband_m = min(
            0.5 * (self.config.pinch_exit_distance_m - self.config.pinch_enter_distance_m),
            (self.config.pinch_exit_ratio - self.config.pinch_enter_ratio) * ref_scale,
        )
        eff_enter_m = min(raw_enter_m, eff_exit_m - min_deadband_m)
        return eff_enter_m, eff_exit_m

    @staticmethod
    def _compute_pinch_progress(dist_m: float, eff_enter_m: float, eff_exit_m: float) -> float:
        """Continuous, monotonic 3D pinch progress in [0.0 (at/beyond exit), 1.0 (at/below enter)]."""
        if not math.isfinite(dist_m) or dist_m >= eff_exit_m:
            return 0.0
        if dist_m <= eff_enter_m:
            return 1.0
        return clamp_unit((eff_exit_m - dist_m) / (eff_exit_m - eff_enter_m))

    def _resolve_palm_scale(self, pose: Hand3DPose, tracking_status: TrackingStatus) -> float:
        """
        Return anatomical palm reference scale (meters) for `GestureMode.PINCH_3D`.
        While HOVERING, returns exact `pose.ref_scale`. While PINCHING, applies a slow
        EMA lower-bound anchor (`>= 0.85 * anchor`) against transient flip foreshortening.
        """
        raw_scale = pose.ref_scale
        if not self.config.enable_rigid_palm_scale:
            return raw_scale

        if tracking_status == TrackingStatus.MEASURED:
            if self._palm_scale_anchor is None:
                self._palm_scale_anchor = raw_scale
            elif 0.80 * self._palm_scale_anchor <= raw_scale <= 1.25 * self._palm_scale_anchor:
                self._palm_scale_anchor = 0.95 * self._palm_scale_anchor + 0.05 * raw_scale
            elif raw_scale < 0.80 * self._palm_scale_anchor:
                self._palm_scale_anchor = 0.99 * self._palm_scale_anchor + 0.01 * raw_scale

        if not self._is_pinched or self._palm_scale_anchor is None:
            return raw_scale
        return max(raw_scale, 0.85 * self._palm_scale_anchor)

    def _evaluate_pinch_3d(
        self,
        pose: Hand3DPose,
        tracking_status: TrackingStatus,
        raw_landmarks_3d: Optional[np.ndarray] = None,
        raw_pos_dt: Optional[float] = None,
    ) -> Tuple[PinchState, int, float, float, float, bool]:
        """
        Evaluate Pure-% 3D SO(3)-invariant tip-to-tip pinch + Schmitt Trigger hysteresis
        (Thumb+Index Draw / Thumb+Middle Instant Eraser) with scalar 1-Euro smoothing.
        """
        ref_scale = self._resolve_palm_scale(pose, tracking_status)
        eff_enter_m, eff_exit_m = self._effective_pinch_thresholds_m(ref_scale)

        if (
            self._mode != TrackerMode.RAW
            and tracking_status == TrackingStatus.MEASURED
            and raw_landmarks_3d is not None
        ):
            src_3d = raw_landmarks_3d
        else:
            src_3d = pose.world_landmarks_3d

        thumb_3d = src_3d[THUMB_TIP]
        dist_index = _safe_dist_3d(thumb_3d, src_3d[INDEX_TIP])
        dist_middle = _safe_dist_3d(thumb_3d, src_3d[MIDDLE_TIP])

        if self._mode != TrackerMode.RAW and tracking_status == TrackingStatus.MEASURED:
            if math.isfinite(dist_index) and math.isfinite(dist_middle):
                pinch_ts = self._advance_pinch_clock(raw_pos_dt)
                raw_pair = np.array([dist_index, dist_middle], dtype=np.float64)
                with np.errstate(over="ignore", invalid="ignore"):
                    filt_pair = np.asarray(
                        self._pinch_filter_3d.filter(raw_pair, timestamp=pinch_ts),
                        dtype=np.float64,
                    )
                if np.isfinite(filt_pair).all():
                    dist_index = max(0.0, float(filt_pair[0]))
                    dist_middle = max(0.0, float(filt_pair[1]))
                else:
                    self._pinch_filter_3d.reset()
                    self._pinch_clock = 0.0
                    with np.errstate(over="ignore", invalid="ignore"):
                        self._pinch_filter_3d.filter(raw_pair, timestamp=0.0)
            else:
                self._pinch_filter_3d.reset()
                self._pinch_clock = None

        with np.errstate(over="ignore", invalid="ignore"):
            ratio_index = float(dist_index / ref_scale) if math.isfinite(dist_index) else float("inf")
            ratio_middle = float(dist_middle / ref_scale) if math.isfinite(dist_middle) else float("inf")

        if tracking_status != TrackingStatus.MEASURED:
            if self._is_pinched:
                if self._is_eraser_gesture:
                    active_tip_idx = MIDDLE_TIP
                    dist_3d, ratio = dist_middle, ratio_middle
                else:
                    active_tip_idx = INDEX_TIP
                    dist_3d, ratio = dist_index, ratio_index
                pinch_state = PinchState.PINCHING
            else:
                active_tip_idx = INDEX_TIP
                dist_3d, ratio = dist_index, ratio_index
                pinch_state = PinchState.HOVER
        elif not self._is_pinched:
            self._exit_confirm_count = 0
            enter_index = dist_index <= eff_enter_m
            enter_middle = dist_middle <= eff_enter_m

            if enter_middle and (not enter_index or dist_middle < dist_index - 0.006):
                cand_eraser = True
                active_tip_idx = MIDDLE_TIP
                dist_3d, ratio = dist_middle, ratio_middle
            elif enter_index:
                cand_eraser = False
                active_tip_idx = INDEX_TIP
                dist_3d, ratio = dist_index, ratio_index
            else:
                cand_eraser = None
                active_tip_idx = INDEX_TIP
                dist_3d, ratio = dist_index, ratio_index

            if cand_eraser is not None:
                if self._enter_candidate_eraser == cand_eraser:
                    self._enter_confirm_count += 1
                else:
                    self._enter_candidate_eraser = cand_eraser
                    self._enter_confirm_count = 1
                if self._enter_confirm_count >= self.config.gesture_enter_debounce_frames:
                    self._is_pinched = True
                    self._is_eraser_gesture = cand_eraser
                    self._enter_confirm_count = 0
                    self._enter_candidate_eraser = None
                    pinch_state = PinchState.PINCH_START
                else:
                    self._is_eraser_gesture = False
                    pinch_state = PinchState.HOVER
            else:
                self._enter_confirm_count = 0
                self._enter_candidate_eraser = None
                self._is_eraser_gesture = False
                pinch_state = PinchState.HOVER
        else:
            self._enter_confirm_count = 0
            self._enter_candidate_eraser = None
            if self._is_eraser_gesture:
                active_tip_idx = MIDDLE_TIP
                dist_3d, ratio = dist_middle, ratio_middle
            else:
                active_tip_idx = INDEX_TIP
                dist_3d, ratio = dist_index, ratio_index

            if dist_3d >= eff_exit_m:
                self._exit_confirm_count += 1
                if self._exit_confirm_count >= self.config.gesture_release_debounce_frames:
                    self._is_pinched = False
                    self._is_eraser_gesture = False
                    self._exit_confirm_count = 0
                    pinch_state = PinchState.PINCH_STOP
                else:
                    pinch_state = PinchState.PINCHING
            else:
                self._exit_confirm_count = 0
                pinch_state = PinchState.PINCHING

        progress = self._compute_pinch_progress(dist_3d, eff_enter_m, eff_exit_m)
        return (
            pinch_state,
            active_tip_idx,
            _sanitize_metric(dist_3d),
            _sanitize_metric(ratio),
            progress,
            self._is_eraser_gesture,
        )

    def _update_dwell_timer(
        self,
        pinch_state: PinchState,
        is_eraser_gesture: bool,
        cursor_xy: Optional[Tuple[float, float]],
        dwell_dt: float,
        tracking_status: TrackingStatus,
    ) -> float:
        """
        Update GoodNotes Hold-to-Snap stationary dwell timer.

        Accumulates `dwell_duration_sec += dwell_dt` while `PINCHING` (draw only),
        `tracking_status == TrackingStatus.MEASURED`, and cursor remains within
        `<= dwell_radius_px` (default 10.0 px) of the stillness anchor.
        During `COASTING` or `GATED` frames, dwell is frozen (no phantom dwell
        accumulation when the hand is absent/occluded, while still resetting if
        cursor drifts beyond `dwell_radius_px`). Resets anchor and zeroes
        duration immediately on movement > radius, eraser gesture, gesture release,
        or hand loss.
        """
        if pinch_state == PinchState.PINCH_START and not is_eraser_gesture and cursor_xy is not None:
            self._dwell_anchor_xy = cursor_xy
            self._dwell_duration_sec = 0.0
            return 0.0

        if pinch_state == PinchState.PINCHING and not is_eraser_gesture and cursor_xy is not None:
            if self._dwell_anchor_xy is None:
                self._dwell_anchor_xy = cursor_xy
                self._dwell_duration_sec = 0.0
            else:
                disp = math.hypot(
                    cursor_xy[0] - self._dwell_anchor_xy[0],
                    cursor_xy[1] - self._dwell_anchor_xy[1],
                )
                if disp <= self.config.dwell_radius_px:
                    if tracking_status == TrackingStatus.MEASURED:
                        self._dwell_duration_sec += dwell_dt
                else:
                    self._dwell_anchor_xy = cursor_xy
                    self._dwell_duration_sec = 0.0
            return self._dwell_duration_sec

        self._dwell_anchor_xy = None
        self._dwell_duration_sec = 0.0
        return 0.0

    def _build_lost_frame(self, ts: float) -> HandTrackingFrame:
        """
        Build a `TrackingStatus.LOST` frame, emitting a one-shot `PINCH_STOP`
        if the hand was lost while drawing so active strokes close cleanly.
        """
        was_pinched = self._is_pinched
        self._is_pinched = False
        self._is_eraser_gesture = False
        self._enter_confirm_count = 0
        self._enter_candidate_eraser = None
        self._exit_confirm_count = 0
        self._palm_scale_anchor = None
        self._last_index_straightness = 0.0
        self._last_middle_straightness = 0.0
        self._gesture_filter.reset()
        self._pinch_filter_3d.reset()
        self._gesture_clock = None
        self._pinch_clock = None
        self._dwell_anchor_xy = None
        self._dwell_duration_sec = 0.0
        self._last_z_norm = None

        return HandTrackingFrame(
            timestamp=ts,
            pose=None,
            pinch_state=PinchState.PINCH_STOP if was_pinched else PinchState.HOVER,
            cursor_xy=None,
            pinch_progress=0.0,
            is_eraser_gesture=False,
            tracking_status=TrackingStatus.LOST,
            tracker_mode=self._mode,
            predicted_cursor_xy=None,
            measured_cursor_xy=None,
            dwell_duration_sec=0.0,
            pinch_dist_3d_m=0.0,
            pinch_ratio=0.0,
        )

    # ------------------------------------------------------------------
    # Main Processing Entry Points
    # ------------------------------------------------------------------

    def process_detection(
        self,
        detection: Optional[Any],
        frame_shape: Tuple[int, int],
        timestamp: float,
    ) -> HandTrackingFrame:
        """
        Execute stages 2-5 directly from a `RawHandDetection` (or None) without
        invoking MediaPipe inference. Useful for deterministic offline replay and
        pure-NumPy unit tests.

        Parameters
        ----------
        detection : Optional[RawHandDetection]
            Raw unfiltered detection for the primary hand, or None if absent.
        frame_shape : Tuple[int, int]
            Image `(height, width)` in pixels (px), both strictly positive.
        timestamp : float
            Frame timestamp in seconds (s).

        Returns
        -------
        HandTrackingFrame
            Unified contract frame ready for `run.py`, Dev 2, Dev 3, and Dev 4.
        """
        if self._closed:
            raise RuntimeError("Cannot call process_detection() after TrackingPipeline.close().")

        ts = self._validate_timestamp(timestamp)
        if not isinstance(frame_shape, (tuple, list)) or len(frame_shape) != 2:
            raise ValueError(f"frame_shape must be a (height, width) pair, got {frame_shape!r}")
        raw_h, raw_w = frame_shape
        if (
            isinstance(raw_h, bool)
            or isinstance(raw_w, bool)
            or not isinstance(raw_h, (int, np.integer))
            or not isinstance(raw_w, (int, np.integer))
        ):
            raise ValueError(f"frame_shape dimensions must be ints, got {frame_shape!r}")
        height, width = int(raw_h), int(raw_w)
        if height <= 0 or width <= 0:
            raise ValueError(f"frame_shape dimensions must be > 0, got {frame_shape!r}")

        validated_det: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, str, float]] = None
        if detection is not None:
            validated_det = self._validate_detection(detection)

        self._last_frame_shape = (height, width)
        kalman_dt, dwell_dt, raw_pos_dt = self._compute_dts(ts)

        # Stage 2: Live-switchable single-stage estimation
        status: TrackingStatus
        est_px: Optional[np.ndarray] = None
        est_3d: Optional[np.ndarray] = None
        predicted_px: Optional[np.ndarray] = None
        measured_px: Optional[np.ndarray] = None
        norm_2d_override: Optional[np.ndarray] = None

        if self._mode == TrackerMode.KALMAN:
            if validated_det is not None:
                arr_2d, arr_px, arr_3d, handedness, conf = validated_det
                measured_px = arr_px
                estimate = self._kalman.update(arr_px, arr_3d, kalman_dt)
                status = estimate.status
                if status == TrackingStatus.MEASURED or self._last_z_norm is None:
                    self._last_handedness = handedness
                    self._last_confidence = conf
                    self._last_z_norm = arr_2d[:, 2].copy()
            else:
                estimate = self._kalman.update(None, None, kalman_dt)
                status = estimate.status

            self._last_kalman_estimate = estimate
            if status == TrackingStatus.LOST or estimate.landmarks_pixel is None or estimate.world_landmarks_3d is None:
                return self._build_lost_frame(ts)

            est_px = estimate.landmarks_pixel
            est_3d = estimate.world_landmarks_3d
            predicted_px = estimate.predicted_landmarks_pixel

        elif self._mode == TrackerMode.ONE_EURO:
            self._last_kalman_estimate = None
            if validated_det is None:
                self._one_euro_2d.reset()
                self._one_euro_3d.reset()
                self._one_euro_clock = None
                return self._build_lost_frame(ts)

            arr_2d, arr_px, arr_3d, handedness, conf = validated_det
            measured_px = arr_px
            self._last_handedness = handedness
            self._last_confidence = conf
            self._last_z_norm = arr_2d[:, 2].copy()

            oe_ts = self._advance_one_euro_clock(raw_pos_dt)
            with np.errstate(over="ignore", invalid="ignore"):
                est_px = np.asarray(
                    self._one_euro_2d.filter(arr_px, timestamp=oe_ts), dtype=np.float64
                )
                est_3d = np.asarray(
                    self._one_euro_3d.filter(arr_3d, timestamp=oe_ts), dtype=np.float64
                )
            if not (np.isfinite(est_px).all() and np.isfinite(est_3d).all()):
                # Recover cleanly from extreme ~1e308 derivative overflow without NaN poisoning
                self._one_euro_2d.reset()
                self._one_euro_3d.reset()
                self._one_euro_clock = 0.0
                est_px = np.asarray(
                    self._one_euro_2d.filter(arr_px, timestamp=0.0), dtype=np.float64
                )
                est_3d = np.asarray(
                    self._one_euro_3d.filter(arr_3d, timestamp=0.0), dtype=np.float64
                )
            status = TrackingStatus.MEASURED
            predicted_px = None

        else:  # TrackerMode.RAW
            self._last_kalman_estimate = None
            if validated_det is None:
                return self._build_lost_frame(ts)

            arr_2d, arr_px, arr_3d, handedness, conf = validated_det
            measured_px = arr_px
            self._last_handedness = handedness
            self._last_confidence = conf
            self._last_z_norm = arr_2d[:, 2].copy()

            est_px = arr_px
            est_3d = arr_3d
            norm_2d_override = arr_2d
            status = TrackingStatus.MEASURED
            predicted_px = None

        # Build Hand3DPose from estimated landmarks
        norm_2d = (
            norm_2d_override
            if norm_2d_override is not None
            else self._build_normalized_2d(est_px, self._last_z_norm, (height, width))
        )
        pose = Hand3DPose(
            handedness=self._last_handedness,
            confidence=self._last_confidence,
            landmarks_2d=norm_2d,
            landmarks_pixel=est_px,
            world_landmarks_3d=est_3d,
        )

        # Stage 3 & 4: Active Gesture Mode (`1F_2F` vs `3D_PINCH`) + Single-stage cursor telemetry
        raw_3d_for_gesture = validated_det[2] if validated_det is not None else None
        if self._gesture_mode == GestureMode.PINCH_3D:
            (
                pinch_state,
                active_tip_idx,
                dist_3d_m,
                metric_ratio,
                draw_progress,
                is_eraser,
            ) = self._evaluate_pinch_3d(
                pose,
                status,
                raw_landmarks_3d=raw_3d_for_gesture,
                raw_pos_dt=raw_pos_dt,
            )
            cursor_xy = _midpoint_xy(pose.landmarks_pixel, active_tip_idx)
            predicted_cursor_xy = (
                _midpoint_xy(predicted_px, active_tip_idx) if predicted_px is not None else None
            )
            measured_cursor_xy = (
                _midpoint_xy(measured_px, active_tip_idx) if measured_px is not None else None
            )
        else:
            pinch_state, dist_3d_m, metric_ratio, draw_progress = self._evaluate_gesture(
                pose,
                status,
                raw_landmarks_3d=raw_3d_for_gesture,
                raw_pos_dt=raw_pos_dt,
            )
            is_eraser = False
            cursor_xy = _index_tip_xy(pose.landmarks_pixel)
            predicted_cursor_xy = _index_tip_xy(predicted_px) if predicted_px is not None else None
            measured_cursor_xy = _index_tip_xy(measured_px) if measured_px is not None else None

        # Stage 5: GoodNotes Hold-to-Snap stationary dwell timer
        dwell_sec = self._update_dwell_timer(pinch_state, is_eraser, cursor_xy, dwell_dt, status)

        return HandTrackingFrame(
            timestamp=ts,
            pose=pose,
            pinch_state=pinch_state,
            cursor_xy=cursor_xy,
            pinch_progress=draw_progress,
            is_eraser_gesture=is_eraser,
            tracking_status=status,
            tracker_mode=self._mode,
            predicted_cursor_xy=predicted_cursor_xy,
            measured_cursor_xy=measured_cursor_xy,
            dwell_duration_sec=dwell_sec,
            pinch_dist_3d_m=dist_3d_m,
            pinch_ratio=metric_ratio,
        )

    def process(self, frame_bgr: np.ndarray, timestamp: float) -> HandTrackingFrame:
        """
        Detect, estimate (Predict-Correct / 1-Euro / Raw), and evaluate 1F/2F gesture + dwell.

        Parameters
        ----------
        frame_bgr : np.ndarray
            OpenCV BGR camera image of shape (H, W, 3) with dtype uint8.
        timestamp : float
            Frame timestamp in seconds (s).

        Returns
        -------
        HandTrackingFrame
            Unified tracking frame conforming to `src.contracts.HandTrackingFrame`.
        """
        if self._closed:
            raise RuntimeError("Cannot call process() after TrackingPipeline.close().")

        ts = self._validate_timestamp(timestamp)
        height, width = self._validate_frame_bgr(frame_bgr)
        if height == 0 or width == 0:
            return self.process_detection(None, self._last_frame_shape, ts)
        raw_det = self._detect_primary(frame_bgr, ts)
        return self.process_detection(raw_det, (height, width), ts)
