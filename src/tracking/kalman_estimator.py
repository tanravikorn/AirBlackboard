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

    Default values are calibrated for 30-60 FPS webcam tracking (1280x720 px)
    with CWNA process noise and high initial velocity uncertainty so fast hand
    entry (1500 px/s) and sharp 180-degree corners (1000 px/s) track cleanly
    without false gating. Fine-tuned empirically on live hardware in `[T06]`.
    """

    # 2D pixel-space CWNA noise & initial covariance (px, px/s, px^2/s^3)
    process_noise_2d: float = 2.0e5
    measurement_noise_2d: float = 16.0
    init_pos_var_2d: float = 16.0
    init_vel_var_2d: float = 1.0e6  # sigma_v0 = 1000 px/s (fast hand entry)

    # 3D metric-space CWNA noise & initial covariance (m, m/s, m^2/s^3)
    process_noise_3d: float = 0.10
    measurement_noise_3d: float = 1.6e-5
    init_pos_var_3d: float = 1.6e-5
    init_vel_var_3d: float = 2.0  # sigma_v0 ~= 1.41 m/s

    # Safe dt clamping bounds (seconds)
    min_dt: float = 1e-3
    max_dt: float = 0.1

    # Short-term occlusion coasting
    max_coast_frames: int = 5
    coast_velocity_damping: float = 0.85

    # Innovation outlier gating thresholds (checked on THUMB_TIP, INDEX_TIP, MIDDLE_TIP)
    gate_landmark_indices: Tuple[int, ...] = (THUMB_TIP, INDEX_TIP, MIDDLE_TIP)
    gate_euclidean_px: float = 160.0
    gate_min_jump_px: float = 70.0
    gate_mahalanobis: float = 10.0
    gate_euclidean_3d_m: float = 0.12
    gate_min_jump_3d_m: float = 0.045
    gate_mahalanobis_3d: float = 10.0
    max_consecutive_gated: int = 2

    def __post_init__(self) -> None:
        float_fields = (
            ("process_noise_2d", self.process_noise_2d),
            ("measurement_noise_2d", self.measurement_noise_2d),
            ("init_pos_var_2d", self.init_pos_var_2d),
            ("init_vel_var_2d", self.init_vel_var_2d),
            ("process_noise_3d", self.process_noise_3d),
            ("measurement_noise_3d", self.measurement_noise_3d),
            ("init_pos_var_3d", self.init_pos_var_3d),
            ("init_vel_var_3d", self.init_vel_var_3d),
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

        # Compute innovations & gating metrics safely (no RuntimeWarning on extreme finite inputs)
        gate_idx = list(self._gate_indices)
        with np.errstate(over="ignore", invalid="ignore"):
            y_2d = z_2d - (x_pred_2d @ _H_2D.T)  # (21, 2)
            y_3d = z_3d - (x_pred_3d @ _H_3D.T)  # (21, 3)

            S_2d = _H_2D @ P_pred_2d @ _H_2D.T + self._R_2d  # (21, 2, 2)
            S_3d = _H_3D @ P_pred_3d @ _H_3D.T + self._R_3d  # (21, 3, 3)

            if not (np.isfinite(S_2d).all() and np.isfinite(S_3d).all()):
                self.reset()
                return self._lost_estimate()

            residuals_finite = bool(np.isfinite(y_2d).all() and np.isfinite(y_3d).all())

            y_tips_2d = y_2d[gate_idx]
            S_tips_2d = S_2d[gate_idx]
            y_tips_3d = y_3d[gate_idx]
            S_tips_3d = S_3d[gate_idx]

            max_jump_px = float(np.max(_safe_norm_2d(y_tips_2d)))
            max_jump_3d_m = float(np.max(_safe_norm_3d(y_tips_3d)))

            if np.isfinite(y_tips_2d).all():
                s2_inv_y = np.linalg.solve(S_tips_2d, y_tips_2d[..., None])[..., 0]
                mahal_sq_2d = np.sum(y_tips_2d * s2_inv_y, axis=-1)
                max_mahal_2d = float(np.max(np.sqrt(np.maximum(mahal_sq_2d, 0.0))))
            else:
                max_mahal_2d = float("inf")

            if np.isfinite(y_tips_3d).all():
                s3_inv_y = np.linalg.solve(S_tips_3d, y_tips_3d[..., None])[..., 0]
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

            # Reject spike: retain prior prediction without resetting coast/unmeasured counters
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

        # Valid measurement: compute batched Kalman gains K = P_pred @ H^T @ S^-1
        # Since S is symmetric, solve S @ K^T = H @ P_pred -> K = (K^T)^T.
        with np.errstate(over="ignore", invalid="ignore"):
            HP_2d = _H_2D @ P_pred_2d  # (21, 2, 4)
            K_2d = np.linalg.solve(S_2d, HP_2d).swapaxes(-1, -2)  # (21, 4, 2)

            HP_3d = _H_3D @ P_pred_3d  # (21, 3, 6)
            K_3d = np.linalg.solve(S_3d, HP_3d).swapaxes(-1, -2)  # (21, 6, 3)

            # Posterior state update: x = x_pred + K @ y
            x_post_2d = x_pred_2d + (K_2d @ y_2d[..., None])[..., 0]
            x_post_3d = x_pred_3d + (K_3d @ y_3d[..., None])[..., 0]

            # Joseph-form covariance update: P = (I - K H) P_pred (I - K H)^T + K R K^T
            I_KH_2d = _I_4 - (K_2d @ _H_2D)  # (21, 4, 4)
            P_post_2d = (
                I_KH_2d @ P_pred_2d @ I_KH_2d.swapaxes(-1, -2)
                + K_2d @ self._R_2d @ K_2d.swapaxes(-1, -2)
            )
            P_post_2d = 0.5 * (P_post_2d + P_post_2d.swapaxes(-1, -2))

            I_KH_3d = _I_6 - (K_3d @ _H_3D)  # (21, 6, 6)
            P_post_3d = (
                I_KH_3d @ P_pred_3d @ I_KH_3d.swapaxes(-1, -2)
                + K_3d @ self._R_3d @ K_3d.swapaxes(-1, -2)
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
