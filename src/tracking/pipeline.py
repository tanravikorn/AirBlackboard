"""
pipeline.py - Unified Predict-Correct Hand Tracking Pipeline, 3D Pinch & Dwell Timer.

Unifies raw MediaPipe hand detection (`RawHandDetector`), live-switchable landmark
estimators (`TrackerMode.KALMAN`, `TrackerMode.ONE_EURO`, `TrackerMode.RAW`),
rotation-invariant 3D metric pinch detection with Schmitt Trigger hysteresis
(Draw + Thumb/Middle Instant Eraser), and the GoodNotes Hold-to-Snap stationary
dwell timer into a single `TrackingPipeline` conforming strictly to
`src.contracts.TrackingPipelineProtocol`.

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
- `pinch_dist_3d_m`, `pinch_enter_distance_m`, `pinch_exit_distance_m`, `ref_scale`: meters (m)
- `pinch_ratio`, `pinch_enter_ratio`, `pinch_exit_ratio`, `pinch_progress`: dimensionless
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import sys
from typing import Any, Optional, Tuple, Union

import numpy as np

from src.contracts import (
    HandTrackingFrame,
    INDEX_TIP,
    MIDDLE_TIP,
    PinchState,
    THUMB_TIP,
    TrackerMode,
    TrackingStatus,
    clamp_unit,
)
from src.filters import OneEuroFilter

from .kalman_estimator import KalmanConfig, KalmanLandmarkEstimator
from .kinematics import Hand3DPose

_NUM_LANDMARKS: int = 21
_MAX_FINITE_METRIC: float = sys.float_info.max
_ONE_EURO_MAX_DT: float = 1.0
_ONE_EURO_MIN_DT: float = 1e-3


def _is_finite_number(value: Any) -> bool:
    """Return True iff `value` is a finite int/float (explicitly rejecting bool)."""
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(float(value))
    )


def _midpoint_xy(landmarks_pixel: np.ndarray, tip_idx: int) -> Tuple[float, float]:
    """Compute overflow-safe 2D pixel midpoint between THUMB_TIP and `tip_idx`."""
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


def _sanitize_metric(value: float) -> float:
    """Clamp non-negative scalar telemetry so HandTrackingFrame never leaks inf/NaN."""
    if math.isfinite(value):
        return max(0.0, float(value))
    return _MAX_FINITE_METRIC


@dataclass(frozen=True)
class TrackingPipelineConfig:
    """
    Configuration for `TrackingPipeline` covering estimator mode, single-stage
    `OneEuroFilter` tuning, 3D metric Schmitt-trigger pinch thresholds, and
    GoodNotes Hold-to-Snap dwell timer bounds.
    """

    # Active estimation backend (live-switchable via `set_mode`)
    tracker_mode: TrackerMode = TrackerMode.KALMAN
    kalman_config: Optional[KalmanConfig] = None

    # Single-stage 1-Euro filter tuning for TrackerMode.ONE_EURO
    # 2D pixel speeds are ~0..1000 px/s; 3D metric speeds are ~0..0.5 m/s (~1000x smaller).
    one_euro_2d_min_cutoff: float = 1.0
    one_euro_2d_beta: float = 0.015
    one_euro_2d_d_cutoff: float = 1.0
    one_euro_3d_min_cutoff: float = 1.5
    one_euro_3d_beta: float = 15.0
    one_euro_3d_d_cutoff: float = 1.0

    # 3D Metric Pinch + Schmitt Trigger Hysteresis thresholds
    pinch_enter_distance_m: float = 0.030  # 3.0 cm
    pinch_exit_distance_m: float = 0.042   # 4.2 cm
    pinch_enter_ratio: float = 0.30        # 30% of anatomical palm scale
    pinch_exit_ratio: float = 0.42         # 42% of anatomical palm scale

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
        if self.kalman_config is not None and not isinstance(self.kalman_config, KalmanConfig):
            raise TypeError(
                f"kalman_config must be KalmanConfig or None, got {type(self.kalman_config).__name__}"
            )

        positive_fields = (
            ("one_euro_2d_min_cutoff", self.one_euro_2d_min_cutoff),
            ("one_euro_2d_d_cutoff", self.one_euro_2d_d_cutoff),
            ("one_euro_3d_min_cutoff", self.one_euro_3d_min_cutoff),
            ("one_euro_3d_d_cutoff", self.one_euro_3d_d_cutoff),
            ("pinch_enter_distance_m", self.pinch_enter_distance_m),
            ("pinch_exit_distance_m", self.pinch_exit_distance_m),
            ("pinch_enter_ratio", self.pinch_enter_ratio),
            ("pinch_exit_ratio", self.pinch_exit_ratio),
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
        )
        for name, val in non_negative_fields:
            if not _is_finite_number(val) or float(val) < 0.0:
                raise ValueError(
                    f"TrackingPipelineConfig.{name} must be a finite number >= 0, got {val!r}"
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
    3. 3D orthonormal kinematics (`Hand3DPose`) + rotation-invariant 3D metric
       pinch detection with Schmitt Trigger hysteresis (Draw & Thumb+Middle Eraser).
    4. Active cursor & Debug HUD telemetry (`predicted_cursor_xy`, `measured_cursor_xy`).
    5. GoodNotes Hold-to-Snap stillness dwell timer (`dwell_duration_sec`).
    """

    def __init__(
        self,
        config: Optional[TrackingPipelineConfig] = None,
        *,
        mode: Optional[TrackerMode] = None,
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

        self.config: TrackingPipelineConfig = resolved_config
        self._mode: TrackerMode = mode if mode is not None else resolved_config.tracker_mode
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

        # Pinch Schmitt-trigger state
        self._is_pinched: bool = False
        self._is_eraser_gesture: bool = False

        # GoodNotes Hold-to-Snap dwell timer state
        self._dwell_anchor_xy: Optional[Tuple[float, float]] = None
        self._dwell_duration_sec: float = 0.0

        # Timing & last-known detection metadata (used during KALMAN GATED/COASTING)
        self._prev_timestamp: Optional[float] = None
        self._one_euro_clock: Optional[float] = None
        self._last_handedness: str = "Right"
        self._last_confidence: float = 0.0
        self._last_z_norm: Optional[np.ndarray] = None
        self._last_frame_shape: Tuple[int, int] = (720, 1280)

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
    def is_pinched(self) -> bool:
        """True while the Schmitt-trigger pinch state machine is latched."""
        return self._is_pinched

    @property
    def is_eraser_gesture(self) -> bool:
        """True while a Thumb+Middle instant eraser pinch is latched."""
        return self._is_eraser_gesture

    # ------------------------------------------------------------------
    # TrackingPipelineProtocol Lifecycle Methods
    # ------------------------------------------------------------------

    def _reset_filters(self) -> None:
        """Reset all estimator states cleanly without wiping active pinch continuity."""
        self._kalman.reset()
        self._one_euro_2d.reset()
        self._one_euro_3d.reset()
        self._one_euro_clock = None
        self._last_z_norm = None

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
        """Clear filter states, coasting counters, pinch latches, and dwell timers."""
        self._reset_filters()
        self._is_pinched = False
        self._is_eraser_gesture = False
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
    # Internal Helpers: Validation, Timing, Pinch Hysteresis & Dwell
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

    def _effective_pinch_thresholds_m(self, ref_scale: float) -> Tuple[float, float]:
        """
        Compute scale-consistent effective `(eff_enter_m, eff_exit_m)` thresholds in meters.

        Preserves the exact OR/OR dual-threshold semantics (`dist <= enter_dist OR
        ratio <= enter_ratio`, `dist >= exit_dist OR ratio >= exit_ratio`) across
        normal adult hand scales (~8.5-12.5 cm), while guaranteeing a strictly
        positive hysteresis deadband (`>= min_deadband_m`) for very small or very
        large hands so Enter and Exit can never cross or collapse to 0 mm.
        """
        eff_exit_m = min(
            self.config.pinch_exit_distance_m,
            self.config.pinch_exit_ratio * ref_scale,
        )
        raw_enter_m = max(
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
        """Continuous, monotonic pinch progress in [0.0 (at/beyond exit), 1.0 (at/below enter)]."""
        if not math.isfinite(dist_m) or dist_m >= eff_exit_m:
            return 0.0
        if dist_m <= eff_enter_m:
            return 1.0
        return clamp_unit((eff_exit_m - dist_m) / (eff_exit_m - eff_enter_m))

    def _evaluate_pinch(
        self,
        pose: Hand3DPose,
        tracking_status: TrackingStatus,
    ) -> Tuple[PinchState, int, float, float, float, bool]:
        """
        Evaluate rotation-invariant 3D metric pinch + Schmitt Trigger hysteresis.

        Pinch latch transitions (`HOVER -> PINCH_START` and `PINCHING -> PINCH_STOP`)
        are evaluated only on confirmed `TrackingStatus.MEASURED` frames. During
        `COASTING` or `GATED` frames, the active latch is frozen (still reporting
        predicted 3D distance, ratio, and progress) so blind velocity extrapolation
        can neither draw phantom strokes nor prematurely break active strokes.

        Returns
        -------
        Tuple[PinchState, int, float, float, float, bool]
            `(pinch_state, active_tip_idx, dist_3d_m, ratio, pinch_progress, is_eraser)`
        """
        thumb_3d = pose.thumb_tip_3d
        index_3d = pose.index_tip_3d
        middle_3d = pose.middle_tip_3d
        ref_scale = pose.ref_scale  # Guaranteed >= MIN_REF_SCALE_M (0.04 m)

        eff_enter_m, eff_exit_m = self._effective_pinch_thresholds_m(ref_scale)

        dist_index = _safe_dist_3d(thumb_3d, index_3d)
        dist_middle = _safe_dist_3d(thumb_3d, middle_3d)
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
            enter_index = dist_index <= eff_enter_m
            enter_middle = dist_middle <= eff_enter_m

            if enter_middle and (not enter_index or dist_middle < dist_index):
                self._is_pinched = True
                self._is_eraser_gesture = True
                pinch_state = PinchState.PINCH_START
                active_tip_idx = MIDDLE_TIP
                dist_3d, ratio = dist_middle, ratio_middle
            elif enter_index:
                self._is_pinched = True
                self._is_eraser_gesture = False
                pinch_state = PinchState.PINCH_START
                active_tip_idx = INDEX_TIP
                dist_3d, ratio = dist_index, ratio_index
            else:
                self._is_eraser_gesture = False
                pinch_state = PinchState.HOVER
                active_tip_idx = INDEX_TIP
                dist_3d, ratio = dist_index, ratio_index
        else:
            # Stay locked to the active finger pair until its exit threshold is reached
            # so strokes never flip between Draw and Eraser mid-gesture.
            if self._is_eraser_gesture:
                active_tip_idx = MIDDLE_TIP
                dist_3d, ratio = dist_middle, ratio_middle
            else:
                active_tip_idx = INDEX_TIP
                dist_3d, ratio = dist_index, ratio_index

            if dist_3d >= eff_exit_m:
                self._is_pinched = False
                self._is_eraser_gesture = False
                pinch_state = PinchState.PINCH_STOP
            else:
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
        duration immediately on movement > radius, eraser gesture, pinch release,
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
        if the hand was lost while pinched so active strokes close cleanly.
        """
        was_pinched = self._is_pinched
        self._is_pinched = False
        self._is_eraser_gesture = False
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

            if status == TrackingStatus.LOST or estimate.landmarks_pixel is None or estimate.world_landmarks_3d is None:
                return self._build_lost_frame(ts)

            est_px = estimate.landmarks_pixel
            est_3d = estimate.world_landmarks_3d
            predicted_px = estimate.predicted_landmarks_pixel

        elif self._mode == TrackerMode.ONE_EURO:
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

        # Stage 3: 3D Metric Pinch + Schmitt Hysteresis (frozen during COASTING/GATED)
        (
            pinch_state,
            active_tip_idx,
            dist_3d_m,
            pinch_ratio,
            pinch_progress,
            is_eraser,
        ) = self._evaluate_pinch(pose, status)

        # Stage 4: Single-stage cursor & Debug HUD telemetry (consistent active finger pair)
        cursor_xy = _midpoint_xy(pose.landmarks_pixel, active_tip_idx)
        predicted_cursor_xy = (
            _midpoint_xy(predicted_px, active_tip_idx) if predicted_px is not None else None
        )
        measured_cursor_xy = (
            _midpoint_xy(measured_px, active_tip_idx) if measured_px is not None else None
        )

        # Stage 5: GoodNotes Hold-to-Snap stationary dwell timer
        dwell_sec = self._update_dwell_timer(pinch_state, is_eraser, cursor_xy, dwell_dt, status)

        return HandTrackingFrame(
            timestamp=ts,
            pose=pose,
            pinch_state=pinch_state,
            cursor_xy=cursor_xy,
            pinch_progress=pinch_progress,
            is_eraser_gesture=is_eraser,
            tracking_status=status,
            tracker_mode=self._mode,
            predicted_cursor_xy=predicted_cursor_xy,
            measured_cursor_xy=measured_cursor_xy,
            dwell_duration_sec=dwell_sec,
            pinch_dist_3d_m=dist_3d_m,
            pinch_ratio=pinch_ratio,
        )

    def process(self, frame_bgr: np.ndarray, timestamp: float) -> HandTrackingFrame:
        """
        Detect, estimate (Predict-Correct / 1-Euro / Raw), and evaluate 3D pinch + dwell.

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
            # Empty frame: propagate missing measurement safely using last valid frame shape
            return self.process_detection(None, self._last_frame_shape, ts)

        detection = self._detect_primary(frame_bgr, ts)
        return self.process_detection(detection, (height, width), ts)
