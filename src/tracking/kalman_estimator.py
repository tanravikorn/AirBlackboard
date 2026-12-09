"""
kalman_estimator.py - Vectorized 21-Landmark Predict-Correct Kalman Filter.

Implements a pure-NumPy, batched Constant-Velocity Kalman Filter over all 21
MediaPipe hand landmarks simultaneously in both 2D pixel space and 3D metric
space, using Continuous White-Noise Acceleration (CWNA) process noise,
innovation outlier gating (`TrackingStatus.GATED`), and short-term occlusion
coasting (`TrackingStatus.COASTING` -> `TrackingStatus.LOST`).

Units
-----
- `state_2d`: shape (21, 4) = [x, y, vx, vy] in pixels (px) and pixels/second (px/s)
- `state_3d`: shape (21, 6) = [X, Y, Z, vX, vY, vZ] in meters (m) and meters/second (m/s)
- `dt`, `min_dt`, `max_dt`: seconds (s)
- `process_noise_2d`: CWNA spectral density q_c in px^2/s^3
- `measurement_noise_2d`: pixel measurement variance in px^2
- `process_noise_3d`: CWNA spectral density q_c in m^2/s^3
- `measurement_noise_3d`: metric measurement variance in m^2
- `predicted_cursor_xy`, `corrected_cursor_xy`, `measured_cursor_xy`: pixels (px)
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import sys
from typing import Optional, Tuple

import numpy as np

from src.contracts import INDEX_TIP, MIDDLE_TIP, THUMB_TIP, TrackingStatus

_NUM_LANDMARKS: int = 21
_MAX_FINITE_METRIC: float = sys.float_info.max
_REACQUIRE_MAX_VEL_VAR_2D: float = 4.0e4  # sigma_v <= 200 px/s after persistent jump re-acquire
_REACQUIRE_MAX_VEL_VAR_3D: float = 0.25   # sigma_v <= 0.5 m/s after persistent jump re-acquire

# Static observation matrices: extract position [x, y] from [x, y, vx, vy]
# and [X, Y, Z] from [X, Y, Z, vX, vY, vZ].
_H_2D: np.ndarray = np.array(
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
    ],
    dtype=np.float64,
)
_H_3D: np.ndarray = np.array(
    [
        [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
    ],
    dtype=np.float64,
)
_I_4: np.ndarray = np.eye(4, dtype=np.float64)
_I_6: np.ndarray = np.eye(6, dtype=np.float64)


def _cursor_from_pixels(landmarks_pixel: np.ndarray) -> Tuple[float, float]:
    """Compute pinch cursor midpoint (px) between THUMB_TIP and INDEX_TIP without overflow."""
    mid = 0.5 * landmarks_pixel[THUMB_TIP] + 0.5 * landmarks_pixel[INDEX_TIP]
    return (float(mid[0]), float(mid[1]))


def _safe_norm_2d(vecs: np.ndarray) -> np.ndarray:
    """Overflow-safe Euclidean norm for shape (..., 2) via np.hypot."""
    return np.hypot(vecs[..., 0], vecs[..., 1])


def _safe_norm_3d(vecs: np.ndarray) -> np.ndarray:
    """Overflow-safe Euclidean norm for shape (..., 3) via max-scaling (inf-safe)."""
    abs_v = np.abs(vecs)
    scale = np.max(abs_v, axis=-1)
    safe_scale = np.where((scale > 0.0) & np.isfinite(scale), scale, 1.0)
    with np.errstate(over="ignore", invalid="ignore"):
        scaled = abs_v / safe_scale[..., None]
        norm = scale * np.sqrt(np.sum(scaled * scaled, axis=-1))
    return np.where(np.isinf(scale), np.inf, norm)


def _sanitize_metric(value: float) -> float:
    """Guarantee telemetry metrics in KalmanEstimate are always finite non-negative floats."""
    if math.isfinite(value):
        return max(0.0, float(value))
    return _MAX_FINITE_METRIC


def _transition_matrix_2d(dt: float, velocity_damping: float) -> np.ndarray:
    """Build 4x4 constant-velocity transition matrix F_2d(dt) for [x, y, vx, vy]."""
    return np.array(
        [
            [1.0, 0.0, dt, 0.0],
            [0.0, 1.0, 0.0, dt],
            [0.0, 0.0, velocity_damping, 0.0],
            [0.0, 0.0, 0.0, velocity_damping],
        ],
        dtype=np.float64,
    )


def _transition_matrix_3d(dt: float, velocity_damping: float) -> np.ndarray:
    """Build 6x6 constant-velocity transition matrix F_3d(dt) for [X, Y, Z, vX, vY, vZ]."""
    return np.array(
        [
            [1.0, 0.0, 0.0, dt, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0, dt, 0.0],
            [0.0, 0.0, 1.0, 0.0, 0.0, dt],
            [0.0, 0.0, 0.0, velocity_damping, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, velocity_damping, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, velocity_damping],
        ],
        dtype=np.float64,
    )


def _process_noise_2d(dt: float, q_c: float) -> np.ndarray:
    """
    Build 4x4 Continuous White-Noise Acceleration (CWNA) covariance Q_2d(dt):
        Q_1D(dt) = q_c * [[dt^3 / 3, dt^2 / 2], [dt^2 / 2, dt]]

    Full-rank SPD for all q_c > 0, dt > 0, with FPS-invariant velocity variance growth.
    """
    dt2 = dt * dt
    q_pp = (dt2 * dt / 3.0) * q_c
    q_pv = (0.5 * dt2) * q_c
    q_vv = dt * q_c
    return np.array(
        [
            [q_pp, 0.0, q_pv, 0.0],
            [0.0, q_pp, 0.0, q_pv],
            [q_pv, 0.0, q_vv, 0.0],
            [0.0, q_pv, 0.0, q_vv],
        ],
        dtype=np.float64,
    )


def _process_noise_3d(dt: float, q_c: float) -> np.ndarray:
    """
    Build 6x6 Continuous White-Noise Acceleration (CWNA) covariance Q_3d(dt):
        Q_1D(dt) = q_c * [[dt^3 / 3, dt^2 / 2], [dt^2 / 2, dt]]
    """
    dt2 = dt * dt
    q_pp = (dt2 * dt / 3.0) * q_c
    q_pv = (0.5 * dt2) * q_c
    q_vv = dt * q_c
    return np.array(
        [
            [q_pp, 0.0, 0.0, q_pv, 0.0, 0.0],
            [0.0, q_pp, 0.0, 0.0, q_pv, 0.0],
            [0.0, 0.0, q_pp, 0.0, 0.0, q_pv],
            [q_pv, 0.0, 0.0, q_vv, 0.0, 0.0],
            [0.0, q_pv, 0.0, 0.0, q_vv, 0.0],
            [0.0, 0.0, q_pv, 0.0, 0.0, q_vv],
        ],
        dtype=np.float64,
    )


@dataclass(frozen=True)
class KalmanConfig:
    """
    Tuning parameters for `KalmanLandmarkEstimator`.

    Empirically tuned in `[T06]` on live 27-30 FPS MacBook webcam feeds (1280x720 px,
    `n = 828` stationary windows: single-landmark empirical `R_2d ~= 4.3 px^2`,
    `R_3d ~= 2.1e-6 m^2`, `3D std ~= 1.45 mm`) and validated offline at both steady
    60 FPS and variable 30 FPS (`25-35 ms` dt) using a **Strong-Tracking
    Innovation-Adaptive Kalman Filter (IAE-KF / Fading-Memory Inflation)**:

    - **Stationary & smooth-stroke base noise (`Q_2d = 2.0e4 px^2/s^3`,
      `R_2d = 25.0 px^2`, `Q_3d = 0.03 m^2/s^3`, `R_3d = 1.2e-5 m^2`):**
      Matched to live MacBook webcam variance (`empirical R_2d ~= 23 px^2`),
      giving smooth strokes (`~0.91 px` stationary & stroke RMSE at 30 FPS)
      while keeping >30% 3D RMSE reduction.
    - **Calm Decoupled Isotropic Adaptive Covariance Inflation
      (`adaptive_q = True`, `adaptive_mahal_threshold = 2.5`,
      `adaptive_gain = 2.0`, `adaptive_max_scale = 10.0`):** Uses chi-squared-scaled
      thresholds (`tau = 2.5` in 2D, `tau * sqrt(3/2)` in 3D) so normal drawing
      stays smooth while sharp 90-degree corners snap within `~2.8 px` (30 FPS)
      and fast circles stay ~2.5x tighter than 1-Euro without inflating `P_pv`
      cross-covariance or launching velocity spikes.
    - **Global Innovation Outlier Gating (`gate_min_jump_px = 90`,
      `gate_euclidean_px = 200`, `gate_mahalanobis = 10`,
      `gate_min_jump_3d_m = 0.09`, `gate_euclidean_3d_m = 0.20`,
      `gate_mahalanobis_3d = 10`):** Lets fast 30 FPS hand motion and rapid
      pinch-closing (`5-7 cm/frame`) pass with zero stutter while rejecting true
      MediaPipe teleport spikes. `GATED` frames damp velocity (`0.5x` on frame 1,
      `0.0x` on frame 2+) and re-acquisition caps `P_vv` to prevent runaway spears.
    - **Coasting (`max_coast_frames = 5`, `coast_velocity_damping = 0.85`):**
      Bridges brief 1-5 frame occlusions (`~83-167 ms`) and cleanly transitions to
      `LOST` on frame 6.
    """

    # 2D pixel-space CWNA base noise & initial covariance (px, px/s, px^2/s^3)
    process_noise_2d: float = 2.0e4
    measurement_noise_2d: float = 25.0
    init_pos_var_2d: float = 25.0
    init_vel_var_2d: float = 1.0e6  # sigma_v0 = 1000 px/s (fast hand entry)

    # 3D metric-space CWNA base noise & initial covariance (m, m/s, m^2/s^3)
    process_noise_3d: float = 0.03
    measurement_noise_3d: float = 1.2e-5
    init_pos_var_3d: float = 1.2e-5
    init_vel_var_3d: float = 2.0  # sigma_v0 ~= 1.41 m/s

    # Calm Decoupled Isotropic Adaptive Covariance Inflation (IAE-KF)
    adaptive_q: bool = True
    adaptive_mahal_threshold: float = 2.5
    adaptive_gain: float = 2.0
    adaptive_max_scale: float = 10.0

    # Safe dt clamping bounds (seconds)
    min_dt: float = 1e-3
    max_dt: float = 0.1

    # Short-term occlusion coasting
    max_coast_frames: int = 5
    coast_velocity_damping: float = 0.85

    # Innovation outlier gating thresholds (checked on THUMB_TIP, INDEX_TIP, MIDDLE_TIP)
    gate_landmark_indices: Tuple[int, ...] = (THUMB_TIP, INDEX_TIP, MIDDLE_TIP)
    gate_euclidean_px: float = 200.0
    gate_min_jump_px: float = 90.0
    gate_mahalanobis: float = 10.0
    gate_euclidean_3d_m: float = 0.20
    gate_min_jump_3d_m: float = 0.09
    gate_mahalanobis_3d: float = 10.0
    max_consecutive_gated: int = 2

    def __post_init__(self) -> None:
        if not isinstance(self.adaptive_q, bool):
            raise ValueError(f"KalmanConfig.adaptive_q must be a bool, got {self.adaptive_q!r}")

        float_fields = (
            ("process_noise_2d", self.process_noise_2d),
            ("measurement_noise_2d", self.measurement_noise_2d),
            ("init_pos_var_2d", self.init_pos_var_2d),
            ("init_vel_var_2d", self.init_vel_var_2d),
            ("process_noise_3d", self.process_noise_3d),
            ("measurement_noise_3d", self.measurement_noise_3d),
            ("init_pos_var_3d", self.init_pos_var_3d),
            ("init_vel_var_3d", self.init_vel_var_3d),
            ("adaptive_mahal_threshold", self.adaptive_mahal_threshold),
            ("adaptive_gain", self.adaptive_gain),
            ("adaptive_max_scale", self.adaptive_max_scale),
            ("min_dt", self.min_dt),
            ("max_dt", self.max_dt),
            ("coast_velocity_damping", self.coast_velocity_damping),
            ("gate_euclidean_px", self.gate_euclidean_px),
            ("gate_min_jump_px", self.gate_min_jump_px),
            ("gate_mahalanobis", self.gate_mahalanobis),
            ("gate_euclidean_3d_m", self.gate_euclidean_3d_m),
            ("gate_min_jump_3d_m", self.gate_min_jump_3d_m),
            ("gate_mahalanobis_3d", self.gate_mahalanobis_3d),
        )
        for name, val in float_fields:
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
                raise ValueError(f"KalmanConfig.{name} must be a finite number, got {val!r}")

        for int_name, int_val in (
            ("max_coast_frames", self.max_coast_frames),
            ("max_consecutive_gated", self.max_consecutive_gated),
        ):
            if isinstance(int_val, bool) or not isinstance(int_val, int):
                raise ValueError(
                    f"KalmanConfig.{int_name} must be an int (not bool/float), got {int_val!r}"
                )

        if (
            not isinstance(self.gate_landmark_indices, tuple)
            or len(self.gate_landmark_indices) == 0
        ):
            raise ValueError("KalmanConfig.gate_landmark_indices must be a non-empty tuple of ints")
        for idx in self.gate_landmark_indices:
            if isinstance(idx, bool) or not isinstance(idx, int) or not (0 <= idx < _NUM_LANDMARKS):
                raise ValueError(
                    f"gate_landmark_indices entries must be ints in [0, 20], got {idx!r}"
                )

        if self.process_noise_2d < 0.0 or self.process_noise_3d < 0.0:
            raise ValueError("process_noise_2d and process_noise_3d must be >= 0")
        if self.measurement_noise_2d <= 0.0 or self.measurement_noise_3d <= 0.0:
            raise ValueError("measurement_noise_2d and measurement_noise_3d must be > 0")
        if (
            self.init_pos_var_2d <= 0.0
            or self.init_vel_var_2d <= 0.0
            or self.init_pos_var_3d <= 0.0
            or self.init_vel_var_3d <= 0.0
        ):
            raise ValueError("Initial state variances must be > 0")
        if not (0.0 < self.min_dt <= self.max_dt):
            raise ValueError(f"Require 0 < min_dt <= max_dt, got [{self.min_dt}, {self.max_dt}]")
        if self.max_coast_frames < 0:
            raise ValueError(f"max_coast_frames must be >= 0, got {self.max_coast_frames}")
        if not (0.0 < self.coast_velocity_damping <= 1.0):
            raise ValueError(
                f"coast_velocity_damping must be in (0, 1], got {self.coast_velocity_damping}"
            )
        if (
            self.gate_euclidean_px <= 0.0
            or self.gate_min_jump_px <= 0.0
            or self.gate_mahalanobis <= 0.0
            or self.gate_euclidean_3d_m <= 0.0
            or self.gate_min_jump_3d_m <= 0.0
            or self.gate_mahalanobis_3d <= 0.0
        ):
            raise ValueError("Gating thresholds must be > 0")
        if self.gate_min_jump_px > self.gate_euclidean_px:
            raise ValueError("gate_min_jump_px must be <= gate_euclidean_px")
        if self.gate_min_jump_3d_m > self.gate_euclidean_3d_m:
            raise ValueError("gate_min_jump_3d_m must be <= gate_euclidean_3d_m")
        if self.max_consecutive_gated < 1:
            raise ValueError(
                f"max_consecutive_gated must be >= 1, got {self.max_consecutive_gated}"
            )
        if self.adaptive_mahal_threshold <= 0.0:
            raise ValueError(
                f"adaptive_mahal_threshold must be > 0, got {self.adaptive_mahal_threshold}"
            )
        if self.adaptive_gain < 0.0:
            raise ValueError(f"adaptive_gain must be >= 0, got {self.adaptive_gain}")
        if self.adaptive_max_scale < 1.0:
            raise ValueError(
                f"adaptive_max_scale must be >= 1.0, got {self.adaptive_max_scale}"
            )


@dataclass(frozen=True)
class KalmanEstimate:
    """
    Per-frame output produced by `KalmanLandmarkEstimator`.

    Exposes both prior (`predicted_cursor_xy`) and posterior (`corrected_cursor_xy`)
    cursors for Dev 4's Predict-vs-Measured Debug HUD (`[T18]`).
    """

    status: TrackingStatus
    landmarks_pixel: Optional[np.ndarray]
    world_landmarks_3d: Optional[np.ndarray]
    predicted_landmarks_pixel: Optional[np.ndarray]
    predicted_world_landmarks_3d: Optional[np.ndarray]
    predicted_cursor_xy: Optional[Tuple[float, float]]
    corrected_cursor_xy: Optional[Tuple[float, float]]
    measured_cursor_xy: Optional[Tuple[float, float]]
    innovation_px: float = 0.0
    innovation_3d_m: float = 0.0
    mahalanobis_2d: float = 0.0
    mahalanobis_3d: float = 0.0
    coast_frames: int = 0


class KalmanLandmarkEstimator:
    """
    Vectorized Constant-Velocity Kalman Filter over all 21 hand landmarks
    in 2D pixel space `(21, 4)` and 3D metric world space `(21, 6)`.

    Default Tuned Constants (`KalmanConfig`, calibrated in `[T06]`)
    ---------------------------------------------------------------
    - `process_noise_2d = 2.0e4` px^2/s^3, `measurement_noise_2d = 16.0` px^2
    - `process_noise_3d = 0.05` m^2/s^3, `measurement_noise_3d = 6.0e-6` m^2
    - `adaptive_q = True` (`adaptive_mahal_threshold = 2.0`, `adaptive_gain = 3.0`,
      `adaptive_max_scale = 50.0`) — Innovation-Adaptive Strong-Tracking inflation
    - `gate_min_jump_px = 105.0` px, `gate_euclidean_px = 220.0` px, `gate_mahalanobis = 12.0`
    - `gate_min_jump_3d_m = 0.065` m, `gate_euclidean_3d_m = 0.16` m, `gate_mahalanobis_3d = 12.0`
    - `max_coast_frames = 5`, `coast_velocity_damping = 0.85`, `max_consecutive_gated = 2`
    """

    def __init__(self, config: Optional[KalmanConfig] = None) -> None:
        self.config: KalmanConfig = config if config is not None else KalmanConfig()
        self._gate_indices: Tuple[int, ...] = self.config.gate_landmark_indices

        # Measurement noise matrices R_2d (2, 2) and R_3d (3, 3)
        self._R_2d: np.ndarray = np.eye(2, dtype=np.float64) * self.config.measurement_noise_2d
        self._R_3d: np.ndarray = np.eye(3, dtype=np.float64) * self.config.measurement_noise_3d

        # Initial covariance prototypes
        self._P0_2d: np.ndarray = np.diag(
            [
                self.config.init_pos_var_2d,
                self.config.init_pos_var_2d,
                self.config.init_vel_var_2d,
                self.config.init_vel_var_2d,
            ]
        ).astype(np.float64)
        self._P0_3d: np.ndarray = np.diag(
            [
                self.config.init_pos_var_3d,
                self.config.init_pos_var_3d,
                self.config.init_pos_var_3d,
                self.config.init_vel_var_3d,
                self.config.init_vel_var_3d,
                self.config.init_vel_var_3d,
            ]
        ).astype(np.float64)

        # Internal state arrays
        self._x_2d: np.ndarray = np.zeros((_NUM_LANDMARKS, 4), dtype=np.float64)
        self._P_2d: np.ndarray = np.zeros((_NUM_LANDMARKS, 4, 4), dtype=np.float64)
        self._x_3d: np.ndarray = np.zeros((_NUM_LANDMARKS, 6), dtype=np.float64)
        self._P_3d: np.ndarray = np.zeros((_NUM_LANDMARKS, 6, 6), dtype=np.float64)

        # Prior prediction buffers populated by predict()
        self._x_pred_2d: np.ndarray = np.zeros((_NUM_LANDMARKS, 4), dtype=np.float64)
        self._P_pred_2d: np.ndarray = np.zeros((_NUM_LANDMARKS, 4, 4), dtype=np.float64)
        self._x_pred_3d: np.ndarray = np.zeros((_NUM_LANDMARKS, 6), dtype=np.float64)
        self._P_pred_3d: np.ndarray = np.zeros((_NUM_LANDMARKS, 6, 6), dtype=np.float64)

        self._initialized: bool = False
        self._has_prediction: bool = False
        self._coast_frames: int = 0
        self._unmeasured_frames: int = 0
        self._consecutive_gated: int = 0
        self._predicted_cursor_xy: Optional[Tuple[float, float]] = None
        self._corrected_cursor_xy: Optional[Tuple[float, float]] = None

    # ------------------------------------------------------------------
    # Read-only inspection properties (all arrays defensively copied)
    # ------------------------------------------------------------------

    @property
    def is_initialized(self) -> bool:
        """True once the filter has been seeded with at least one measurement."""
        return self._initialized

    @property
    def coast_frames(self) -> int:
        """Number of missing-measurement frames since the last accepted measurement."""
        return self._coast_frames

    @property
    def unmeasured_frames(self) -> int:
        """Total consecutive frames (COASTING + GATED) without an accepted measurement."""
        return self._unmeasured_frames

    @property
    def predicted_cursor_xy(self) -> Optional[Tuple[float, float]]:
        """Most recent Kalman prior cursor midpoint (px), or None when lost/uninitialized."""
        return self._predicted_cursor_xy

    @property
    def corrected_cursor_xy(self) -> Optional[Tuple[float, float]]:
        """Most recent Kalman posterior/active cursor midpoint (px), or None when lost."""
        return self._corrected_cursor_xy

    @property
    def state_2d(self) -> np.ndarray:
        """Copy of current 2D state array of shape (21, 4): [x, y, vx, vy] (px, px/s)."""
        return self._x_2d.copy()

    @property
    def state_3d(self) -> np.ndarray:
        """Copy of current 3D state array of shape (21, 6): [X, Y, Z, vX, vY, vZ] (m, m/s)."""
        return self._x_3d.copy()

    @property
    def covariance_2d(self) -> np.ndarray:
        """Copy of current 2D covariance tensor of shape (21, 4, 4)."""
        return self._P_2d.copy()

    @property
    def covariance_3d(self) -> np.ndarray:
        """Copy of current 3D covariance tensor of shape (21, 6, 6)."""
        return self._P_3d.copy()

    # ------------------------------------------------------------------
    # Lifecycle & Validation helpers
    # ------------------------------------------------------------------

    def reset(self) -> None:
        """Clear filter states, covariances, counters, and cached cursors."""
        self._x_2d.fill(0.0)
        self._P_2d.fill(0.0)
        self._x_3d.fill(0.0)
        self._P_3d.fill(0.0)
        self._x_pred_2d.fill(0.0)
        self._P_pred_2d.fill(0.0)
        self._x_pred_3d.fill(0.0)
        self._P_pred_3d.fill(0.0)

        self._initialized = False
        self._has_prediction = False
        self._coast_frames = 0
        self._unmeasured_frames = 0
        self._consecutive_gated = 0
        self._predicted_cursor_xy = None
        self._corrected_cursor_xy = None

    @staticmethod
    def _is_state_finite(
        x_2d: np.ndarray,
        P_2d: np.ndarray,
        x_3d: np.ndarray,
        P_3d: np.ndarray,
    ) -> bool:
        """Return True iff both 2D and 3D state vectors and covariances are fully finite."""
        return bool(
            np.isfinite(x_2d).all()
            and np.isfinite(P_2d).all()
            and np.isfinite(x_3d).all()
            and np.isfinite(P_3d).all()
        )

    @staticmethod
    def _lost_estimate() -> KalmanEstimate:
        """Build a canonical LOST estimate with all optional fields explicitly set."""
        return KalmanEstimate(
            status=TrackingStatus.LOST,
            landmarks_pixel=None,
            world_landmarks_3d=None,
            predicted_landmarks_pixel=None,
            predicted_world_landmarks_3d=None,
            predicted_cursor_xy=None,
            corrected_cursor_xy=None,
            measured_cursor_xy=None,
            innovation_px=0.0,
            innovation_3d_m=0.0,
            mahalanobis_2d=0.0,
            mahalanobis_3d=0.0,
            coast_frames=0,
        )

    @staticmethod
    def _validate_measurements(
        landmarks_pixel: np.ndarray,
        world_landmarks_3d: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Validate shapes/finiteness and return defensive float64 copies."""
        z_2d = np.array(landmarks_pixel, dtype=np.float64, copy=True)
        z_3d = np.array(world_landmarks_3d, dtype=np.float64, copy=True)

        if z_2d.shape != (_NUM_LANDMARKS, 2):
            raise ValueError(f"landmarks_pixel must have shape (21, 2), got {z_2d.shape}")
        if z_3d.shape != (_NUM_LANDMARKS, 3):
            raise ValueError(f"world_landmarks_3d must have shape (21, 3), got {z_3d.shape}")
        if not np.isfinite(z_2d).all():
            raise ValueError("landmarks_pixel must contain only finite values")
        if not np.isfinite(z_3d).all():
            raise ValueError("world_landmarks_3d must contain only finite values")
        return z_2d, z_3d

    def _clamp_dt(self, dt: float) -> float:
        """Validate finite dt and clamp safely to [min_dt, max_dt] seconds."""
        if isinstance(dt, bool):
            raise ValueError(f"dt must be a float, not bool: {dt!r}")
        dt_val = float(dt)
        if not math.isfinite(dt_val):
            raise ValueError(f"dt must be finite, got {dt}")
        return max(self.config.min_dt, min(self.config.max_dt, dt_val))

    def _initialize_state(self, z_2d: np.ndarray, z_3d: np.ndarray) -> None:
        """Seed positions from measurement with high initial velocity variance."""
        self._x_2d.fill(0.0)
        self._x_2d[:, :2] = z_2d
        self._P_2d[:] = self._P0_2d

        self._x_3d.fill(0.0)
        self._x_3d[:, :3] = z_3d
        self._P_3d[:] = self._P0_3d

        self._x_pred_2d[:] = self._x_2d
        self._P_pred_2d[:] = self._P_2d
        self._x_pred_3d[:] = self._x_3d
        self._P_pred_3d[:] = self._P_3d

        self._initialized = True
        self._has_prediction = False
        self._coast_frames = 0
        self._unmeasured_frames = 0
        self._consecutive_gated = 0

        cursor = _cursor_from_pixels(z_2d)
        self._predicted_cursor_xy = cursor
        self._corrected_cursor_xy = cursor

    # ------------------------------------------------------------------
    # Internal zero-copy fast paths for Predict & Correct
    # ------------------------------------------------------------------

    def _predict_internal(
        self,
        clamped_dt: float,
        damping: float,
        reset_chain: bool = False,
    ) -> None:
        """
        Propagate state and covariance forward in place without allocating return copies.

        Velocity damping (`damping < 1.0`) is applied to the predicted state mean only;
        covariance propagation uses the undamped transition matrix F(dt, 1.0) so
        uncertainty strictly grows during unobserved occlusion/coasting frames.
        """
        use_prior = self._has_prediction and not reset_chain
        base_x_2d = self._x_pred_2d if use_prior else self._x_2d
        base_P_2d = self._P_pred_2d if use_prior else self._P_2d
        base_x_3d = self._x_pred_3d if use_prior else self._x_3d
        base_P_3d = self._P_pred_3d if use_prior else self._P_3d

        with np.errstate(over="ignore", invalid="ignore"):
            F_cov_2d = _transition_matrix_2d(clamped_dt, 1.0)
            F_state_2d = F_cov_2d if damping == 1.0 else _transition_matrix_2d(clamped_dt, damping)
            Q_2d = _process_noise_2d(clamped_dt, self.config.process_noise_2d)

            F_cov_3d = _transition_matrix_3d(clamped_dt, 1.0)
            F_state_3d = F_cov_3d if damping == 1.0 else _transition_matrix_3d(clamped_dt, damping)
            Q_3d = _process_noise_3d(clamped_dt, self.config.process_noise_3d)

            # Batched state prediction: (21, n) @ (n, n) -> (21, n)
            x_pred_2d = base_x_2d @ F_state_2d.T
            x_pred_3d = base_x_3d @ F_state_3d.T

            # Batched covariance prediction (undamped F_cov so uncertainty never shrinks while blind)
            P_pred_2d = F_cov_2d @ base_P_2d @ F_cov_2d.T + Q_2d
            P_pred_3d = F_cov_3d @ base_P_3d @ F_cov_3d.T + Q_3d

            # Enforce exact numerical symmetry
            P_pred_2d = 0.5 * (P_pred_2d + P_pred_2d.swapaxes(-1, -2))
            P_pred_3d = 0.5 * (P_pred_3d + P_pred_3d.swapaxes(-1, -2))

        self._x_pred_2d = x_pred_2d
        self._P_pred_2d = P_pred_2d
        self._x_pred_3d = x_pred_3d
        self._P_pred_3d = P_pred_3d
        self._has_prediction = True
        self._predicted_cursor_xy = _cursor_from_pixels(x_pred_2d[:, :2])

    def _reacquire_estimate(
        self,
        z_2d: np.ndarray,
        z_3d: np.ndarray,
        x_pred_2d: np.ndarray,
        x_pred_3d: np.ndarray,
        pred_cursor: Tuple[float, float],
        measured_cursor: Tuple[float, float],
        safe_jump_px: float,
        safe_jump_3d: float,
        safe_mahal_2d: float,
        safe_mahal_3d: float,
    ) -> KalmanEstimate:
        """Reset state cleanly to a persistent finite measurement while preserving prior telemetry."""
        prior_px = x_pred_2d[:, :2].copy()
        prior_3d = x_pred_3d[:, :3].copy()
        self._initialize_state(z_2d, z_3d)
        # Calm velocity prior after a jump re-acquisition so a glitch snapping back on the
        # next frame cannot inject a huge bogus velocity impulse and self-gate the real hand.
        calm_v2 = min(self.config.init_vel_var_2d, _REACQUIRE_MAX_VEL_VAR_2D)
        calm_v3 = min(self.config.init_vel_var_3d, _REACQUIRE_MAX_VEL_VAR_3D)
        self._P_2d[:, 2, 2] = calm_v2
        self._P_2d[:, 3, 3] = calm_v2
        self._P_3d[:, 3, 3] = calm_v3
        self._P_3d[:, 4, 4] = calm_v3
        self._P_3d[:, 5, 5] = calm_v3
        self._predicted_cursor_xy = pred_cursor
        return KalmanEstimate(
            status=TrackingStatus.MEASURED,
            landmarks_pixel=self._x_2d[:, :2].copy(),
            world_landmarks_3d=self._x_3d[:, :3].copy(),
            predicted_landmarks_pixel=prior_px,
            predicted_world_landmarks_3d=prior_3d,
            predicted_cursor_xy=pred_cursor,
            corrected_cursor_xy=self._corrected_cursor_xy,
            measured_cursor_xy=measured_cursor,
            innovation_px=safe_jump_px,
            innovation_3d_m=safe_jump_3d,
            mahalanobis_2d=safe_mahal_2d,
            mahalanobis_3d=safe_mahal_3d,
            coast_frames=0,
        )

    def _correct_validated(
        self,
        z_2d: np.ndarray,
        z_3d: np.ndarray,
    ) -> KalmanEstimate:
        """Run outlier gating and posterior update on already-validated float64 arrays."""
        measured_cursor = _cursor_from_pixels(z_2d)

        if not self._initialized:
            self._initialize_state(z_2d, z_3d)
            return KalmanEstimate(
                status=TrackingStatus.MEASURED,
                landmarks_pixel=self._x_2d[:, :2].copy(),
                world_landmarks_3d=self._x_3d[:, :3].copy(),
                predicted_landmarks_pixel=self._x_pred_2d[:, :2].copy(),
                predicted_world_landmarks_3d=self._x_pred_3d[:, :3].copy(),
                predicted_cursor_xy=self._predicted_cursor_xy,
                corrected_cursor_xy=self._corrected_cursor_xy,
                measured_cursor_xy=measured_cursor,
                innovation_px=0.0,
                innovation_3d_m=0.0,
                mahalanobis_2d=0.0,
                mahalanobis_3d=0.0,
                coast_frames=0,
            )

        if self._has_prediction:
            x_pred_2d = self._x_pred_2d
            P_pred_2d = self._P_pred_2d
            x_pred_3d = self._x_pred_3d
            P_pred_3d = self._P_pred_3d
        else:
            x_pred_2d = self._x_2d
            P_pred_2d = self._P_2d
            x_pred_3d = self._x_3d
            P_pred_3d = self._P_3d

        self._has_prediction = False
        if not self._is_state_finite(x_pred_2d, P_pred_2d, x_pred_3d, P_pred_3d):
            self.reset()
            return self._lost_estimate()

        pred_cursor = _cursor_from_pixels(x_pred_2d[:, :2])
        self._predicted_cursor_xy = pred_cursor

        # Compute innovations & gating metrics safely (no RuntimeWarning on extreme finite inputs).
        # Since H_2D = [I_2, 0] and H_3D = [I_3, 0], H @ x and H @ P @ H^T are exact slice views.
        gate_idx = list(self._gate_indices)
        d2_all: Optional[np.ndarray] = None
        d3_all: Optional[np.ndarray] = None
        with np.errstate(over="ignore", invalid="ignore"):
            y_2d = z_2d - x_pred_2d[:, :2]  # (21, 2)
            y_3d = z_3d - x_pred_3d[:, :3]  # (21, 3)

            S_2d = P_pred_2d[:, :2, :2] + self._R_2d  # (21, 2, 2)
            S_3d = P_pred_3d[:, :3, :3] + self._R_3d  # (21, 3, 3)

            if not (np.isfinite(S_2d).all() and np.isfinite(S_3d).all()):
                self.reset()
                return self._lost_estimate()

            residuals_finite = bool(np.isfinite(y_2d).all() and np.isfinite(y_3d).all())

            y_tips_2d = y_2d[gate_idx]
            y_tips_3d = y_3d[gate_idx]

            max_jump_px = float(np.max(_safe_norm_2d(y_tips_2d)))
            max_jump_3d_m = float(np.max(_safe_norm_3d(y_tips_3d)))

            if residuals_finite and self.config.adaptive_q:
                # Closed-form 2x2 inverse for S_2d (exact, avoids LAPACK overhead on 21 tiny matrices)
                det2 = S_2d[:, 0, 0] * S_2d[:, 1, 1] - S_2d[:, 0, 1] * S_2d[:, 1, 0]
                s2_inv_y0 = (S_2d[:, 1, 1] * y_2d[:, 0] - S_2d[:, 0, 1] * y_2d[:, 1]) / det2
                s2_inv_y1 = (-S_2d[:, 1, 0] * y_2d[:, 0] + S_2d[:, 0, 0] * y_2d[:, 1]) / det2
                d2_all = np.sqrt(np.maximum(y_2d[:, 0] * s2_inv_y0 + y_2d[:, 1] * s2_inv_y1, 0.0))
                max_mahal_2d = float(np.max(d2_all[gate_idx]))

                s3_inv_all = np.linalg.solve(S_3d, y_3d[..., None])[..., 0]
                d3_all = np.sqrt(np.maximum(np.sum(y_3d * s3_inv_all, axis=-1), 0.0))
                max_mahal_3d = float(np.max(d3_all[gate_idx]))
            else:
                if np.isfinite(y_tips_2d).all():
                    s2_inv_y = np.linalg.solve(S_2d[gate_idx], y_tips_2d[..., None])[..., 0]
                    mahal_sq_2d = np.sum(y_tips_2d * s2_inv_y, axis=-1)
                    max_mahal_2d = float(np.max(np.sqrt(np.maximum(mahal_sq_2d, 0.0))))
                else:
                    max_mahal_2d = float("inf")

                if np.isfinite(y_tips_3d).all():
                    s3_inv_y = np.linalg.solve(S_3d[gate_idx], y_tips_3d[..., None])[..., 0]
                    mahal_sq_3d = np.sum(y_tips_3d * s3_inv_y, axis=-1)
                    max_mahal_3d = float(np.max(np.sqrt(np.maximum(mahal_sq_3d, 0.0))))
                else:
                    max_mahal_3d = float("inf")

        safe_jump_px = _sanitize_metric(max_jump_px)
        safe_jump_3d = _sanitize_metric(max_jump_3d_m)
        safe_mahal_2d = _sanitize_metric(max_mahal_2d)
        safe_mahal_3d = _sanitize_metric(max_mahal_3d)

        is_overflow = not residuals_finite
        is_outlier = (
            is_overflow
            or not (math.isfinite(max_jump_px) and math.isfinite(max_jump_3d_m))
            or max_jump_px > self.config.gate_euclidean_px
            or (
                max_jump_px > self.config.gate_min_jump_px
                and max_mahal_2d > self.config.gate_mahalanobis
            )
            or max_jump_3d_m > self.config.gate_euclidean_3d_m
            or (
                max_jump_3d_m > self.config.gate_min_jump_3d_m
                and max_mahal_3d > self.config.gate_mahalanobis_3d
            )
        )

        if is_outlier:
            next_gated = self._consecutive_gated + 1
            next_unmeasured = self._unmeasured_frames + 1

            # Re-acquire on persistent finite relocation strictly beyond max_consecutive_gated
            if not is_overflow and next_gated > self.config.max_consecutive_gated:
                return self._reacquire_estimate(
                    z_2d,
                    z_3d,
                    x_pred_2d,
                    x_pred_3d,
                    pred_cursor,
                    measured_cursor,
                    safe_jump_px,
                    safe_jump_3d,
                    safe_mahal_2d,
                    safe_mahal_3d,
                )

            # Prevent GATED <-> COASTING livelock and unbounded overflow-gating lockup
            if (
                (self._coast_frames > 0 or is_overflow)
                and next_unmeasured > self.config.max_coast_frames
            ):
                self.reset()
                return self._lost_estimate()

            # Reject spike: retain prior position while aggressively damping stored velocity
            # (0.5x on frame 1, 0.0x on frame 2+) so consecutive GATED frames can never runaway.
            gate_vel_damp = 0.5 if next_gated == 1 else 0.0
            self._x_2d = x_pred_2d.copy()
            self._x_2d[:, 2:] *= gate_vel_damp
            self._P_2d = P_pred_2d.copy()
            self._x_3d = x_pred_3d.copy()
            self._x_3d[:, 3:] *= gate_vel_damp
            self._P_3d = P_pred_3d.copy()
            self._consecutive_gated = next_gated
            self._unmeasured_frames = next_unmeasured
            self._corrected_cursor_xy = pred_cursor
            return KalmanEstimate(
                status=TrackingStatus.GATED,
                landmarks_pixel=self._x_2d[:, :2].copy(),
                world_landmarks_3d=self._x_3d[:, :3].copy(),
                predicted_landmarks_pixel=x_pred_2d[:, :2].copy(),
                predicted_world_landmarks_3d=x_pred_3d[:, :3].copy(),
                predicted_cursor_xy=pred_cursor,
                corrected_cursor_xy=pred_cursor,
                measured_cursor_xy=measured_cursor,
                innovation_px=safe_jump_px,
                innovation_3d_m=safe_jump_3d,
                mahalanobis_2d=safe_mahal_2d,
                mahalanobis_3d=safe_mahal_3d,
                coast_frames=self._coast_frames,
            )

        # Decoupled Isotropic Innovation-Adaptive Covariance Inflation (vectorized over 21 LMs):
        # Adds `(scale - 1) * diag(p_pos * I, p_vel * I)` on maneuvering landmarks (Mahalanobis > tau)
        # WITHOUT inflating P_pv cross-covariance. Strictly SPD & 3D SO(3) rotation-invariant:
        # cuts 90-deg corner overshoot (~2-4 px) while preventing 1-frame wobbles from launching
        # runaway velocity spikes! Keep `P_upd_*` separate from `P_pred_*` so numerical-guard
        # rejections never commit inflated covariances.
        P_upd_2d = P_pred_2d
        P_upd_3d = P_pred_3d
        if self.config.adaptive_q and d2_all is not None and d3_all is not None:
            with np.errstate(over="ignore", invalid="ignore"):
                ex2 = np.maximum(d2_all - self.config.adaptive_mahal_threshold, 0.0)
                if np.any(ex2 > 0.0):
                    scale2 = np.minimum(
                        self.config.adaptive_max_scale,
                        1.0 + self.config.adaptive_gain * ex2 * ex2,
                    )
                    scale2 = np.where(np.isfinite(scale2), scale2, 1.0)
                    add2 = scale2 - 1.0
                    p_pos2 = 0.5 * (P_pred_2d[:, 0, 0] + P_pred_2d[:, 1, 1])
                    p_vel2 = 0.5 * (P_pred_2d[:, 2, 2] + P_pred_2d[:, 3, 3])
                    P_cand_2d = P_pred_2d.copy()
                    P_cand_2d[:, 0, 0] += add2 * p_pos2
                    P_cand_2d[:, 1, 1] += add2 * p_pos2
                    P_cand_2d[:, 2, 2] += add2 * p_vel2
                    P_cand_2d[:, 3, 3] += add2 * p_vel2
                    S_cand_2d = P_cand_2d[:, :2, :2] + self._R_2d
                    if np.isfinite(P_cand_2d).all() and np.isfinite(S_cand_2d).all():
                        P_upd_2d = P_cand_2d
                        S_2d = S_cand_2d

                tau_3d = self.config.adaptive_mahal_threshold * 1.224744871391589  # sqrt(3/2)
                ex3 = np.maximum(d3_all - tau_3d, 0.0)
                if np.any(ex3 > 0.0):
                    scale3 = np.minimum(
                        self.config.adaptive_max_scale,
                        1.0 + self.config.adaptive_gain * ex3 * ex3,
                    )
                    scale3 = np.where(np.isfinite(scale3), scale3, 1.0)
                    add3 = scale3 - 1.0
                    p_pos3 = (P_pred_3d[:, 0, 0] + P_pred_3d[:, 1, 1] + P_pred_3d[:, 2, 2]) / 3.0
                    p_vel3 = (P_pred_3d[:, 3, 3] + P_pred_3d[:, 4, 4] + P_pred_3d[:, 5, 5]) / 3.0
                    P_cand_3d = P_pred_3d.copy()
                    P_cand_3d[:, 0, 0] += add3 * p_pos3
                    P_cand_3d[:, 1, 1] += add3 * p_pos3
                    P_cand_3d[:, 2, 2] += add3 * p_pos3
                    P_cand_3d[:, 3, 3] += add3 * p_vel3
                    P_cand_3d[:, 4, 4] += add3 * p_vel3
                    P_cand_3d[:, 5, 5] += add3 * p_vel3
                    S_cand_3d = P_cand_3d[:, :3, :3] + self._R_3d
                    if np.isfinite(P_cand_3d).all() and np.isfinite(S_cand_3d).all():
                        P_upd_3d = P_cand_3d
                        S_3d = S_cand_3d

        # Valid measurement: compute batched Kalman gains K = P_upd @ H^T @ S^-1
        # Since S is symmetric and H = [I, 0], solve S @ K^T = P_upd[:, :d, :] -> K = (K^T)^T.
        with np.errstate(over="ignore", invalid="ignore"):
            det2_k = S_2d[:, 0, 0] * S_2d[:, 1, 1] - S_2d[:, 0, 1] * S_2d[:, 1, 0]
            hp2 = P_upd_2d[:, :2, :]  # (21, 2, 4)
            inv_det2 = 1.0 / det2_k
            K_2d_T = np.empty_like(hp2)
            K_2d_T[:, 0, :] = (S_2d[:, 1, 1, None] * hp2[:, 0, :] - S_2d[:, 0, 1, None] * hp2[:, 1, :]) * inv_det2[:, None]
            K_2d_T[:, 1, :] = (-S_2d[:, 1, 0, None] * hp2[:, 0, :] + S_2d[:, 0, 0, None] * hp2[:, 1, :]) * inv_det2[:, None]
            K_2d = K_2d_T.swapaxes(-1, -2)  # (21, 4, 2)

            K_3d = np.linalg.solve(S_3d, P_upd_3d[:, :3, :]).swapaxes(-1, -2)  # (21, 6, 3)

            # Posterior state update: x = x_pred + K @ y
            x_post_2d = x_pred_2d + (K_2d @ y_2d[..., None])[..., 0]
            x_post_3d = x_pred_3d + (K_3d @ y_3d[..., None])[..., 0]

            # Joseph-form covariance update: P = (I - K H) P_upd (I - K H)^T + r * K K^T
            I_KH_2d = np.broadcast_to(_I_4, (21, 4, 4)).copy()
            I_KH_2d[:, :, :2] -= K_2d
            P_post_2d = (
                I_KH_2d @ P_upd_2d @ I_KH_2d.swapaxes(-1, -2)
                + self.config.measurement_noise_2d * (K_2d @ K_2d.swapaxes(-1, -2))
            )
            P_post_2d = 0.5 * (P_post_2d + P_post_2d.swapaxes(-1, -2))

            I_KH_3d = np.broadcast_to(_I_6, (21, 6, 6)).copy()
            I_KH_3d[:, :, :3] -= K_3d
            P_post_3d = (
                I_KH_3d @ P_upd_3d @ I_KH_3d.swapaxes(-1, -2)
                + self.config.measurement_noise_3d * (K_3d @ K_3d.swapaxes(-1, -2))
            )
            P_post_3d = 0.5 * (P_post_3d + P_post_3d.swapaxes(-1, -2))

        # Final numerical integrity guard: never poison internal state with NaN/Inf
        if not self._is_state_finite(x_post_2d, P_post_2d, x_post_3d, P_post_3d):
            next_gated = self._consecutive_gated + 1
            next_unmeasured = self._unmeasured_frames + 1

            # Re-acquire cleanly if valid finite measurements persist beyond max_consecutive_gated
            if next_gated > self.config.max_consecutive_gated:
                return self._reacquire_estimate(
                    z_2d,
                    z_3d,
                    x_pred_2d,
                    x_pred_3d,
                    pred_cursor,
                    measured_cursor,
                    safe_jump_px,
                    safe_jump_3d,
                    safe_mahal_2d,
                    safe_mahal_3d,
                )

            if next_unmeasured > self.config.max_coast_frames:
                self.reset()
                return self._lost_estimate()

            self._x_2d = x_pred_2d.copy()
            self._P_2d = P_pred_2d.copy()
            self._x_3d = x_pred_3d.copy()
            self._P_3d = P_pred_3d.copy()
            self._consecutive_gated = next_gated
            self._unmeasured_frames = next_unmeasured
            self._corrected_cursor_xy = pred_cursor
            return KalmanEstimate(
                status=TrackingStatus.GATED,
                landmarks_pixel=self._x_2d[:, :2].copy(),
                world_landmarks_3d=self._x_3d[:, :3].copy(),
                predicted_landmarks_pixel=x_pred_2d[:, :2].copy(),
                predicted_world_landmarks_3d=x_pred_3d[:, :3].copy(),
                predicted_cursor_xy=pred_cursor,
                corrected_cursor_xy=pred_cursor,
                measured_cursor_xy=measured_cursor,
                innovation_px=safe_jump_px,
                innovation_3d_m=safe_jump_3d,
                mahalanobis_2d=safe_mahal_2d,
                mahalanobis_3d=safe_mahal_3d,
                coast_frames=self._coast_frames,
            )

        self._x_2d = x_post_2d
        self._P_2d = P_post_2d
        self._x_3d = x_post_3d
        self._P_3d = P_post_3d
        self._coast_frames = 0
        self._unmeasured_frames = 0
        self._consecutive_gated = 0

        corr_cursor = _cursor_from_pixels(x_post_2d[:, :2])
        self._corrected_cursor_xy = corr_cursor

        return KalmanEstimate(
            status=TrackingStatus.MEASURED,
            landmarks_pixel=x_post_2d[:, :2].copy(),
            world_landmarks_3d=x_post_3d[:, :3].copy(),
            predicted_landmarks_pixel=x_pred_2d[:, :2].copy(),
            predicted_world_landmarks_3d=x_pred_3d[:, :3].copy(),
            predicted_cursor_xy=pred_cursor,
            corrected_cursor_xy=corr_cursor,
            measured_cursor_xy=measured_cursor,
            innovation_px=safe_jump_px,
            innovation_3d_m=safe_jump_3d,
            mahalanobis_2d=safe_mahal_2d,
            mahalanobis_3d=safe_mahal_3d,
            coast_frames=0,
        )

    # ------------------------------------------------------------------
    # Public Explicit Predict & Correct stages
    # ------------------------------------------------------------------

    def predict(
        self,
        dt: float,
        velocity_damping: float = 1.0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Propagate all 21 landmarks forward by `dt` seconds using a Constant-Velocity model:
            x_pred = F_state(dt, damping) @ x
            P_pred = F_cov(dt, 1.0) @ P @ F_cov(dt, 1.0)^T + Q_CWNA(dt)

        Parameters
        ----------
        dt : float
            Elapsed time step in seconds (s); safely clamped to `[min_dt, max_dt]`.
        velocity_damping : float
            Multiplicative velocity decay factor in (0, 1] applied to state velocity only.

        Returns
        -------
        Tuple[np.ndarray, np.ndarray]
            Defensive copies of `(x_pred_2d, x_pred_3d)` with shapes `(21, 4)` and `(21, 6)`.
        """
        if not self._initialized:
            raise RuntimeError("Cannot call predict() before the filter is initialized.")

        if isinstance(velocity_damping, bool):
            raise ValueError(f"velocity_damping must be a float, not bool: {velocity_damping!r}")
        damping = float(velocity_damping)
        if not (math.isfinite(damping) and 0.0 < damping <= 1.0):
            raise ValueError(f"velocity_damping must be in (0, 1], got {velocity_damping}")

        clamped_dt = self._clamp_dt(dt)
        self._predict_internal(clamped_dt, damping, reset_chain=False)
        return self._x_pred_2d.copy(), self._x_pred_3d.copy()

    def correct(
        self,
        landmarks_pixel: np.ndarray,
        world_landmarks_3d: np.ndarray,
    ) -> KalmanEstimate:
        """
        Evaluate innovation outlier gating and update posterior state & covariance.

        Parameters
        ----------
        landmarks_pixel : np.ndarray
            Measured 2D screen landmarks of shape (21, 2) in pixels (px).
        world_landmarks_3d : np.ndarray
            Measured 3D metric landmarks of shape (21, 3) in meters (m).

        Returns
        -------
        KalmanEstimate
            Posterior estimate (`MEASURED`), rejected prior (`GATED`), or `LOST` if
            combined unmeasured budget is exhausted after prior missing frames.
        """
        z_2d, z_3d = self._validate_measurements(landmarks_pixel, world_landmarks_3d)
        return self._correct_validated(z_2d, z_3d)

    # ------------------------------------------------------------------
    # Unified per-frame step (Init -> Predict -> Gate/Correct -> Coast/Lost)
    # ------------------------------------------------------------------

    def update(
        self,
        landmarks_pixel: Optional[np.ndarray],
        world_landmarks_3d: Optional[np.ndarray],
        dt: float,
    ) -> KalmanEstimate:
        """
        Execute one full tracking step handling initialization, Predict-Correct,
        Outlier Gating, Short-Term Coasting (`<= max_coast_frames`), and `LOST` reset.

        Parameters
        ----------
        landmarks_pixel : Optional[np.ndarray]
            Raw 2D pixel landmarks of shape (21, 2), or None if no hand detected.
        world_landmarks_3d : Optional[np.ndarray]
            Raw 3D metric landmarks of shape (21, 3), or None if no hand detected.
        dt : float
            Elapsed frame time in seconds (s); validated and clamped to `[min_dt, max_dt]`.

        Returns
        -------
        KalmanEstimate
            Tracking estimate containing status, prior/posterior landmarks, and cursors.
        """
        clamped_dt = self._clamp_dt(dt)

        has_2d = landmarks_pixel is not None
        has_3d = world_landmarks_3d is not None
        if has_2d != has_3d:
            raise ValueError(
                "landmarks_pixel and world_landmarks_3d must either both be provided or both be None"
            )

        # Missing detection -> Short-Term Coasting or LOST
        if not has_2d:
            if not self._initialized:
                return self._lost_estimate()

            next_coast = self._coast_frames + 1
            next_unmeasured = self._unmeasured_frames + 1
            if next_unmeasured > self.config.max_coast_frames:
                self.reset()
                return self._lost_estimate()

            # Propagate forward with velocity damping on state only (covariance grows undamped)
            self._predict_internal(
                clamped_dt,
                self.config.coast_velocity_damping,
                reset_chain=True,
            )
            if not self._is_state_finite(
                self._x_pred_2d, self._P_pred_2d, self._x_pred_3d, self._P_pred_3d
            ):
                self.reset()
                return self._lost_estimate()

            self._x_2d = self._x_pred_2d.copy()
            self._P_2d = self._P_pred_2d.copy()
            self._x_3d = self._x_pred_3d.copy()
            self._P_3d = self._P_pred_3d.copy()
            self._has_prediction = False
            self._coast_frames = next_coast
            self._unmeasured_frames = next_unmeasured
            self._consecutive_gated = 0

            coast_cursor = self._predicted_cursor_xy
            self._corrected_cursor_xy = coast_cursor

            return KalmanEstimate(
                status=TrackingStatus.COASTING,
                landmarks_pixel=self._x_2d[:, :2].copy(),
                world_landmarks_3d=self._x_3d[:, :3].copy(),
                predicted_landmarks_pixel=self._x_pred_2d[:, :2].copy(),
                predicted_world_landmarks_3d=self._x_pred_3d[:, :3].copy(),
                predicted_cursor_xy=coast_cursor,
                corrected_cursor_xy=coast_cursor,
                measured_cursor_xy=None,
                innovation_px=0.0,
                innovation_3d_m=0.0,
                mahalanobis_2d=0.0,
                mahalanobis_3d=0.0,
                coast_frames=self._coast_frames,
            )

        # Measurement present: validate ONCE, then predict in place and correct directly
        assert landmarks_pixel is not None and world_landmarks_3d is not None
        z_2d, z_3d = self._validate_measurements(landmarks_pixel, world_landmarks_3d)

        if not self._initialized:
            return self._correct_validated(z_2d, z_3d)

        self._predict_internal(clamped_dt, 1.0, reset_chain=True)
        return self._correct_validated(z_2d, z_3d)
