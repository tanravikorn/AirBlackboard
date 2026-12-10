"""
demo.py - Dev 1 Live Webcam Kalman Tuner & Offline Quantitative Benchmark Sandbox.

Provides two modes strictly isolated inside `src/tracking/` (zero legacy imports,
zero cross-module imports from Dev 2/3/4, lazy `cv2`/`MediaPipe` loading):

1. Live Webcam Tuning Sandbox (`uv run python -m src.tracking.demo`):
   - Opens the local webcam (macOS AVFoundation / cross-platform CAP_ANY).
   - Reuses a single `RawHandDetector` instance injected into `TrackingPipeline`
     so live `Q`/`R`/gating adjustments rebuild the filter in < 1 ms without
     reloading `hand_landmarker.task` or breaking MediaPipe timestamps.
   - Renders Raw vs. Filtered simulated ink trails, Predict-vs-Measured cursor
     markers, Hold-to-Snap dwell ring, and real-time 2D + 3D telemetry.
   - Separates MediaPipe `detect_ms` from Kalman/Pipeline `filter_ms` and prints
     a structured Tuning Report with unbiased single-landmark stationary noise
     variance estimates (`R_2d` in px^2 and `R_3d` in m^2) and 2D vs. 3D gating.

2. Offline Headless Benchmark (`uv run python -m src.tracking.demo --benchmark`):
   - Runs deterministic, camera-free comparative benchmarks across `KALMAN`,
     `ONE_EURO`, and `RAW` at both steady 60 FPS and variable 30 FPS (`25-35 ms`):
     stationary Hold-to-Snap jitter, rapid straight stroke lag, 90-deg corner
     overshoot, curved circle RMSE, +300 px outlier spike rejection, occlusion
     coasting recovery, and per-frame CPU latency.
"""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass, field, replace
import math
import sys
import time
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np

from src.contracts import (
    HAND_CONNECTIONS,
    HandTrackingFrame,
    INDEX_DIP,
    INDEX_MCP,
    INDEX_PIP,
    INDEX_TIP,
    MIDDLE_DIP,
    MIDDLE_MCP,
    MIDDLE_PIP,
    MIDDLE_TIP,
    PINKY_MCP,
    PinchState,
    THUMB_TIP,
    TrackerMode,
    TrackingStatus,
    WRIST,
)

from .kalman_estimator import KalmanConfig, KalmanEstimate
from .pipeline import GestureMode, TrackingPipeline, TrackingPipelineConfig

_DWELL_SNAP_TARGET_SEC: float = 0.55
_STATIONARY_WINDOW_FRAMES: int = 10
_STATIONARY_HALF_DRIFT_2D_PX: float = 10.0
_STATIONARY_MAX_RADIUS_2D_PX: float = 24.0
_STATIONARY_HALF_DRIFT_3D_M: float = 0.012
_STATIONARY_MAX_RADIUS_3D_M: float = 0.025
_MAX_STATS_SAMPLES: int = 2000
_MAX_CONSECUTIVE_READ_FAILURES: int = 60


# ---------------------------------------------------------------------------
# Quantitative 2D + 3D Telemetry & Empirical Noise Variance Recorder
# ---------------------------------------------------------------------------

@dataclass
class TuningStats:
    """
    Accumulates live 2D/3D tracking, gating, dwell, timing, and unbiased
    single-landmark stationary noise variance metrics with bounded memory.
    """

    total_frames: int = 0
    measured_frames: int = 0
    gated_frames: int = 0
    gated_2d_frames: int = 0
    gated_3d_frames: int = 0
    coasting_frames: int = 0
    lost_frames: int = 0
    pinch_toggles: int = 0
    eraser_frames: int = 0
    max_dwell_sec: float = 0.0
    max_innovation_px: float = 0.0
    max_innovation_3d_m: float = 0.0
    max_mahal_2d: float = 0.0
    max_mahal_3d: float = 0.0

    _wall_timestamps: Deque[float] = field(default_factory=lambda: deque(maxlen=120))
    _detect_ms_samples: Deque[float] = field(default_factory=lambda: deque(maxlen=_MAX_STATS_SAMPLES))
    _filter_ms_samples: Deque[float] = field(default_factory=lambda: deque(maxlen=_MAX_STATS_SAMPLES))
    _pred_meas_err_px: Deque[float] = field(default_factory=lambda: deque(maxlen=_MAX_STATS_SAMPLES))

    # Bounded sliding window of consecutive MEASURED single-landmark samples (INDEX_TIP)
    # used to detect genuinely stationary pauses (rejecting continuous strokes).
    _win_raw_2d: Deque[np.ndarray] = field(
        default_factory=lambda: deque(maxlen=_STATIONARY_WINDOW_FRAMES)
    )
    _win_filt_2d: Deque[np.ndarray] = field(
        default_factory=lambda: deque(maxlen=_STATIONARY_WINDOW_FRAMES)
    )
    _win_raw_3d: Deque[np.ndarray] = field(
        default_factory=lambda: deque(maxlen=_STATIONARY_WINDOW_FRAMES)
    )
    _win_filt_3d: Deque[np.ndarray] = field(
        default_factory=lambda: deque(maxlen=_STATIONARY_WINDOW_FRAMES)
    )
    _win_gap_mm: Deque[float] = field(
        default_factory=lambda: deque(maxlen=_STATIONARY_WINDOW_FRAMES)
    )

    # Per-window stationary variance samples (unbiased even for autocorrelated filtered outputs)
    _raw_2d_diff_sq: Deque[float] = field(default_factory=lambda: deque(maxlen=_MAX_STATS_SAMPLES))
    _raw_3d_diff_sq: Deque[float] = field(default_factory=lambda: deque(maxlen=_MAX_STATS_SAMPLES))
    _raw_2d_win_vars: Deque[float] = field(default_factory=lambda: deque(maxlen=_MAX_STATS_SAMPLES))
    _filt_2d_win_vars: Deque[float] = field(default_factory=lambda: deque(maxlen=_MAX_STATS_SAMPLES))
    _raw_3d_win_vars: Deque[float] = field(default_factory=lambda: deque(maxlen=_MAX_STATS_SAMPLES))
    _filt_3d_win_vars: Deque[float] = field(default_factory=lambda: deque(maxlen=_MAX_STATS_SAMPLES))
    _gap_win_vars_mm2: Deque[float] = field(default_factory=lambda: deque(maxlen=_MAX_STATS_SAMPLES))

    def _clear_stationary_window(self) -> None:
        self._win_raw_2d.clear()
        self._win_filt_2d.clear()
        self._win_raw_3d.clear()
        self._win_filt_3d.clear()
        self._win_gap_mm.clear()

    def reset(self) -> None:
        """Clear all recorded statistics and sliding buffers."""
        self.total_frames = 0
        self.measured_frames = 0
        self.gated_frames = 0
        self.gated_2d_frames = 0
        self.gated_3d_frames = 0
        self.coasting_frames = 0
        self.lost_frames = 0
        self.pinch_toggles = 0
        self.eraser_frames = 0
        self.max_dwell_sec = 0.0
        self.max_innovation_px = 0.0
        self.max_innovation_3d_m = 0.0
        self.max_mahal_2d = 0.0
        self.max_mahal_3d = 0.0
        self._wall_timestamps.clear()
        self._detect_ms_samples.clear()
        self._filter_ms_samples.clear()
        self._pred_meas_err_px.clear()
        self._clear_stationary_window()
        self._raw_2d_diff_sq.clear()
        self._raw_3d_diff_sq.clear()
        self._raw_2d_win_vars.clear()
        self._filt_2d_win_vars.clear()
        self._raw_3d_win_vars.clear()
        self._filt_3d_win_vars.clear()
        self._gap_win_vars_mm2.clear()

    def record(
        self,
        frame: HandTrackingFrame,
        raw_detection: Optional[Any],
        kalman_estimate: Optional[KalmanEstimate],
        kalman_cfg: KalmanConfig,
        filter_ms: float,
        wall_time: float,
        detect_ms: float = 0.0,
    ) -> None:
        """Update counters, split detect/filter latency, and stationary noise estimators."""
        self.total_frames += 1
        self._wall_timestamps.append(wall_time)
        self._detect_ms_samples.append(float(detect_ms))
        self._filter_ms_samples.append(float(filter_ms))

        if frame.tracking_status == TrackingStatus.MEASURED:
            self.measured_frames += 1
        elif frame.tracking_status == TrackingStatus.GATED:
            self.gated_frames += 1
            self._clear_stationary_window()
            if kalman_estimate is not None:
                trig_2d = (
                    kalman_estimate.innovation_px > kalman_cfg.gate_euclidean_px
                    or (
                        kalman_estimate.innovation_px > kalman_cfg.gate_min_jump_px
                        and kalman_estimate.mahalanobis_2d > kalman_cfg.gate_mahalanobis
                    )
                )
                trig_3d = (
                    kalman_estimate.innovation_3d_m > kalman_cfg.gate_euclidean_3d_m
                    or (
                        kalman_estimate.innovation_3d_m > kalman_cfg.gate_min_jump_3d_m
                        and kalman_estimate.mahalanobis_3d > kalman_cfg.gate_mahalanobis_3d
                    )
                )
                if trig_2d:
                    self.gated_2d_frames += 1
                if trig_3d:
                    self.gated_3d_frames += 1
        elif frame.tracking_status == TrackingStatus.COASTING:
            self.coasting_frames += 1
            self._clear_stationary_window()
        else:
            self.lost_frames += 1
            self._clear_stationary_window()

        if kalman_estimate is not None and frame.tracking_status in (
            TrackingStatus.MEASURED,
            TrackingStatus.GATED,
        ):
            self.max_innovation_px = max(self.max_innovation_px, kalman_estimate.innovation_px)
            self.max_innovation_3d_m = max(
                self.max_innovation_3d_m, kalman_estimate.innovation_3d_m
            )
            self.max_mahal_2d = max(self.max_mahal_2d, kalman_estimate.mahalanobis_2d)
            self.max_mahal_3d = max(self.max_mahal_3d, kalman_estimate.mahalanobis_3d)

        if frame.pinch_state in (PinchState.PINCH_START, PinchState.PINCH_STOP):
            self.pinch_toggles += 1
        if frame.is_eraser_gesture:
            self.eraser_frames += 1
        self.max_dwell_sec = max(self.max_dwell_sec, frame.dwell_duration_sec)

        if (
            frame.tracking_status == TrackingStatus.MEASURED
            and frame.predicted_cursor_xy is not None
            and frame.measured_cursor_xy is not None
        ):
            err = math.hypot(
                frame.predicted_cursor_xy[0] - frame.measured_cursor_xy[0],
                frame.predicted_cursor_xy[1] - frame.measured_cursor_xy[1],
            )
            self._pred_meas_err_px.append(err)

        # Single-landmark stationary noise analysis (INDEX_TIP for both 2D and 3D so R_2d matches
        # KalmanConfig.measurement_noise_2d per landmark, avoiding the 0.5x midpoint bias).
        if (
            frame.tracking_status == TrackingStatus.MEASURED
            and frame.pose is not None
            and raw_detection is not None
        ):
            raw_2d_tip = np.asarray(raw_detection.landmarks_pixel[INDEX_TIP], dtype=np.float64)
            filt_2d_tip = np.asarray(frame.pose.landmarks_pixel[INDEX_TIP], dtype=np.float64)
            raw_3d_tip = np.asarray(raw_detection.world_landmarks_3d[INDEX_TIP], dtype=np.float64)
            filt_3d_tip = np.asarray(frame.pose.world_landmarks_3d[INDEX_TIP], dtype=np.float64)
            gap_mm = frame.pinch_dist_3d_m * 1000.0

            self._win_raw_2d.append(raw_2d_tip)
            self._win_filt_2d.append(filt_2d_tip)
            self._win_raw_3d.append(raw_3d_tip)
            self._win_filt_3d.append(filt_3d_tip)
            self._win_gap_mm.append(gap_mm)

            if len(self._win_raw_2d) == _STATIONARY_WINDOW_FRAMES:
                w_raw2 = np.vstack(self._win_raw_2d)
                w_raw3 = np.vstack(self._win_raw_3d)
                half = _STATIONARY_WINDOW_FRAMES // 2
                mean_r2 = np.mean(w_raw2, axis=0)
                mean_r3 = np.mean(w_raw3, axis=0)
                half_drift_2d = float(
                    np.linalg.norm(np.mean(w_raw2[half:], axis=0) - np.mean(w_raw2[:half], axis=0))
                )
                half_drift_3d = float(
                    np.linalg.norm(np.mean(w_raw3[half:], axis=0) - np.mean(w_raw3[:half], axis=0))
                )
                rad_2d = float(np.max(np.linalg.norm(w_raw2 - mean_r2, axis=-1)))
                rad_3d = float(np.max(np.linalg.norm(w_raw3 - mean_r3, axis=-1)))

                # Half-window drift cleanly rejects continuous strokes (e.g., 450 px/s -> 37.5 px)
                # without truncating the tail of stationary white Gaussian noise (sigma=4 px).
                if (
                    half_drift_2d <= _STATIONARY_HALF_DRIFT_2D_PX
                    and rad_2d <= _STATIONARY_MAX_RADIUS_2D_PX
                    and half_drift_3d <= _STATIONARY_HALF_DRIFT_3D_M
                    and rad_3d <= _STATIONARY_MAX_RADIUS_3D_M
                ):
                    w_filt2 = np.vstack(self._win_filt_2d)
                    w_filt3 = np.vstack(self._win_filt_3d)
                    w_gap = np.asarray(self._win_gap_mm, dtype=np.float64)

                    # Unbiased white-noise variance R = 0.5 * E[(x_t - x_{t-1})^2] on single landmark
                    d2 = w_raw2[-1] - w_raw2[-2]
                    d3 = w_raw3[-1] - w_raw3[-2]
                    self._raw_2d_diff_sq.append(0.5 * float(np.mean(d2 * d2)))
                    self._raw_3d_diff_sq.append(0.5 * float(np.mean(d3 * d3)))

                    # Unbiased within-window position variance (ddof=1) accurately measures
                    # stationary jitter for autocorrelated Kalman/OneEuro outputs as well as raw.
                    self._raw_2d_win_vars.append(float(np.mean(np.var(w_raw2, axis=0, ddof=1))))
                    self._filt_2d_win_vars.append(float(np.mean(np.var(w_filt2, axis=0, ddof=1))))
                    self._raw_3d_win_vars.append(float(np.mean(np.var(w_raw3, axis=0, ddof=1))))
                    self._filt_3d_win_vars.append(float(np.mean(np.var(w_filt3, axis=0, ddof=1))))
                    self._gap_win_vars_mm2.append(float(np.var(w_gap, ddof=1)))

    @property
    def live_fps(self) -> float:
        """Sliding-window actual wall-clock FPS."""
        if len(self._wall_timestamps) < 2:
            return 0.0
        span = self._wall_timestamps[-1] - self._wall_timestamps[0]
        if span <= 1e-6:
            return 0.0
        return (len(self._wall_timestamps) - 1) / span

    @property
    def mean_detect_ms(self) -> float:
        """Mean MediaPipe inference time in ms/frame."""
        if not self._detect_ms_samples:
            return 0.0
        return float(np.mean(self._detect_ms_samples))

    @property
    def mean_filter_ms(self) -> float:
        """Mean TrackingPipeline (Kalman/1-Euro + Kinematics + Pinch + Dwell) time in ms/frame."""
        if not self._filter_ms_samples:
            return 0.0
        return float(np.mean(self._filter_ms_samples))

    def empirical_noise_summary(self) -> Dict[str, float]:
        """
        Estimate single-landmark stationary measurement variance (`R_2d` in px^2,
        `R_3d` in m^2) via unbiased first-difference variance, plus true within-window
        stationary position jitter std for both raw and filtered outputs.
        """
        out = {
            "samples": float(len(self._raw_2d_diff_sq)),
            "raw_r_2d_px2": 0.0,
            "raw_std_2d_px": 0.0,
            "filt_std_2d_px": 0.0,
            "raw_r_3d_m2": 0.0,
            "raw_std_3d_mm": 0.0,
            "filt_std_3d_mm": 0.0,
            "pinch_gap_jitter_mm": 0.0,
        }
        if not self._raw_2d_diff_sq:
            return out

        raw_r_2d = float(np.mean(self._raw_2d_diff_sq))
        raw_r_3d = float(np.mean(self._raw_3d_diff_sq))
        raw_pos_var_2d = float(np.mean(self._raw_2d_win_vars))
        filt_pos_var_2d = float(np.mean(self._filt_2d_win_vars))
        raw_pos_var_3d = float(np.mean(self._raw_3d_win_vars))
        filt_pos_var_3d = float(np.mean(self._filt_3d_win_vars))
        gap_var_mm2 = float(np.mean(self._gap_win_vars_mm2))

        out["raw_r_2d_px2"] = raw_r_2d
        out["raw_std_2d_px"] = math.sqrt(max(0.0, raw_pos_var_2d))
        out["filt_std_2d_px"] = math.sqrt(max(0.0, filt_pos_var_2d))
        out["raw_r_3d_m2"] = raw_r_3d
        out["raw_std_3d_mm"] = math.sqrt(max(0.0, raw_pos_var_3d)) * 1000.0
        out["filt_std_3d_mm"] = math.sqrt(max(0.0, filt_pos_var_3d)) * 1000.0
        out["pinch_gap_jitter_mm"] = math.sqrt(max(0.0, gap_var_mm2))
        return out

    def format_report(self, mode: TrackerMode, cfg: KalmanConfig) -> str:
        """Build a clean, copy-paste-ready Tuning Report for Terminal output."""
        noise = self.empirical_noise_summary()
        active_det = self.measured_frames + self.gated_frames
        gated_pct = (100.0 * self.gated_frames / active_det) if active_det > 0 else 0.0
        mean_pm = float(np.mean(self._pred_meas_err_px)) if self._pred_meas_err_px else 0.0
        p95_pm = (
            float(np.percentile(list(self._pred_meas_err_px), 95))
            if self._pred_meas_err_px
            else 0.0
        )

        lines = [
            "",
            "=" * 78,
            f" AirBlackboard [T06] Live Tuning Report | Mode: {mode.value}",
            "=" * 78,
            f" Frames       : total={self.total_frames} | MEASURED={self.measured_frames} "
            f"| GATED={self.gated_frames} ({gated_pct:.1f}%) "
            f"[2D={self.gated_2d_frames}, 3D={self.gated_3d_frames}] "
            f"| COASTING={self.coasting_frames} | LOST={self.lost_frames}",
            f" Performance  : live_fps={self.live_fps:.1f} FPS | "
            f"detect_ms={self.mean_detect_ms:.2f} ms (MediaPipe) | "
            f"filter_ms={self.mean_filter_ms:.3f} ms (Kalman+Pinch)",
            f" Active Params: Q_2d={cfg.process_noise_2d:.2e}, R_2d={cfg.measurement_noise_2d:.2f} px^2 | "
            f"Q_3d={cfg.process_noise_3d:.3g}, R_3d={cfg.measurement_noise_3d:.2e} m^2",
            f" Gating/Coast : gate_min_px={cfg.gate_min_jump_px:.0f}, gate_eucl_px={cfg.gate_euclidean_px:.0f}, "
            f"mahal_2d={cfg.gate_mahalanobis:.1f} | gate_min_3d={cfg.gate_min_jump_3d_m*1000:.0f}mm, "
            f"mahal_3d={cfg.gate_mahalanobis_3d:.1f} | max_coast={cfg.max_coast_frames}",
            f" Innovations  : max_2d={self.max_innovation_px:.1f} px (mahal={self.max_mahal_2d:.1f}) | "
            f"max_3d={self.max_innovation_3d_m*1000:.1f} mm (mahal={self.max_mahal_3d:.1f}) | "
            f"pred-meas mean={mean_pm:.2f} px, p95={p95_pm:.2f} px",
            f" Stationary 2D: windows={int(noise['samples'])} (INDEX_TIP) | "
            f"pos_std raw={noise['raw_std_2d_px']:.2f} px -> filt={noise['filt_std_2d_px']:.2f} px "
            f"| empirical R_2d={noise['raw_r_2d_px2']:.2f} px^2",
            f" Stationary 3D: pos_std raw={noise['raw_std_3d_mm']:.2f} mm -> filt={noise['filt_std_3d_mm']:.2f} mm "
            f"| empirical R_3d={noise['raw_r_3d_m2']:.2e} m^2 | pinch_gap_jitter={noise['pinch_gap_jitter_mm']:.2f} mm",
            f" Pinch/Dwell  : pinch_toggles={self.pinch_toggles} | eraser_frames={self.eraser_frames} | "
            f"max_dwell={self.max_dwell_sec:.2f} s (target >= {_DWELL_SNAP_TARGET_SEC:.2f} s)",
            "=" * 78,
            "",
        ]
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Offline Headless Comparative Benchmark (Pure NumPy, Zero Camera Required)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class _SyntheticDetection:
    """Pure-NumPy detection record matching `RawHandDetection` for offline benchmarks."""

    handedness: str
    confidence: float
    landmarks_2d: np.ndarray
    landmarks_pixel: np.ndarray
    world_landmarks_3d: np.ndarray
    timestamp_ms: int = 1


def _make_synthetic_detection(
    cx: float,
    cy: float,
    is_drawing: bool = True,
    noise_2d_px: Optional[np.ndarray] = None,
    noise_3d_m: Optional[np.ndarray] = None,
    width: int = 1280,
    height: int = 720,
) -> _SyntheticDetection:
    """Create a 21-landmark 1F/2F detection with `INDEX_TIP` centered at `(cx, cy)`."""
    palm = 0.090
    world = np.zeros((21, 3), dtype=np.float64)
    world[WRIST] = [0.0, 0.0, 0.0]
    world[MIDDLE_MCP] = [0.0, palm, 0.0]
    world[INDEX_MCP] = [-0.40 * palm, 0.88 * palm, 0.0]
    world[PINKY_MCP] = [0.40 * palm, 0.78 * palm, 0.0]
    world[THUMB_TIP] = [-0.055, palm + 0.020, 0.0]

    # Straight index finger chain (straightness = 1.0 >= 0.78)
    idx_x = -0.40 * palm
    idx_y = 0.88 * palm
    world[INDEX_PIP] = [idx_x, idx_y + 0.034, 0.0]
    world[INDEX_DIP] = [idx_x, idx_y + 0.060, 0.0]
    world[INDEX_TIP] = [idx_x, idx_y + 0.084, 0.0]

    # Middle finger: curled when drawing (1F, straightness ~ 0.35), straight when hovering (2F, 1.0)
    if is_drawing:
        world[MIDDLE_PIP] = [0.0, palm + 0.038, 0.015]
        world[MIDDLE_DIP] = [0.0, palm + 0.022, 0.036]
        world[MIDDLE_TIP] = [0.0, palm + 0.008, 0.022]
    else:
        world[MIDDLE_PIP] = [0.0, palm + 0.038, 0.0]
        world[MIDDLE_DIP] = [0.0, palm + 0.066, 0.0]
        world[MIDDLE_TIP] = [0.0, palm + 0.092, 0.0]

    if noise_3d_m is not None:
        world = world + noise_3d_m

    px = np.tile([cx, cy + 80.0], (21, 1)).astype(np.float64)
    px[THUMB_TIP] = [cx - 32.0, cy + 36.0]
    px[INDEX_TIP] = [cx, cy]
    px[MIDDLE_TIP] = [cx + 36.0, cy + (42.0 if is_drawing else -6.0)]
    if noise_2d_px is not None:
        px = px + noise_2d_px

    norm_2d = np.zeros((21, 3), dtype=np.float64)
    norm_2d[:, 0] = px[:, 0] / float(width)
    norm_2d[:, 1] = px[:, 1] / float(height)
    norm_2d[:, 2] = -0.02
    return _SyntheticDetection(
        handedness="Right",
        confidence=0.96,
        landmarks_2d=norm_2d,
        landmarks_pixel=px,
        world_landmarks_3d=world,
    )


def _generate_dts(n_frames: int, fps_profile: str, rng: np.random.Generator) -> np.ndarray:
    """Return per-frame `dt` array for steady 60 FPS or jittery 30 FPS (`25-35 ms`)."""
    if fps_profile == "60fps":
        return np.full(n_frames, 1.0 / 60.0, dtype=np.float64)
    return rng.uniform(0.025, 0.035, size=n_frames)


def run_offline_benchmark(
    kalman_config: Optional[KalmanConfig] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Run deterministic, camera-free comparative benchmarks across `KALMAN`,
    `ONE_EURO`, and `RAW` at both `60fps` and `30fps_jittery` (`25-35 ms` dt).
    """
    results: Dict[str, Any] = {}
    width, height = 1280, 720
    frame_shape = (height, width)

    for profile in ("60fps", "30fps_jittery"):
        profile_res: Dict[str, Dict[str, Any]] = {}
        for mode in (TrackerMode.KALMAN, TrackerMode.ONE_EURO, TrackerMode.RAW):
            rng = np.random.default_rng(seed)
            pipe_cfg = TrackingPipelineConfig(
                tracker_mode=mode,
                kalman_config=kalman_config,
            )
            pipe = TrackingPipeline(config=pipe_cfg, mode=mode, detector=object())

            # 1. Stationary Hold-to-Snap (1.0 s, 2D sigma=2.5 px, 3D sigma=3.0 mm)
            n_stat = 60 if profile == "60fps" else 34
            dts_stat = _generate_dts(n_stat, profile, rng)
            t = 0.0
            stat_xs: List[float] = []
            stat_gaps_mm: List[float] = []
            max_dwell = 0.0
            for k in range(n_stat):
                n2 = rng.normal(0.0, 2.5, size=(21, 2))
                n3 = rng.normal(0.0, 0.003, size=(21, 3))
                out = pipe.process_detection(
                    _make_synthetic_detection(640.0, 360.0, True, n2, n3, width, height),
                    frame_shape,
                    t,
                )
                if k >= 6 and out.cursor_xy is not None:
                    stat_xs.append(out.cursor_xy[0])
                    stat_gaps_mm.append(out.pinch_dist_3d_m * 1000.0)
                max_dwell = max(max_dwell, out.dwell_duration_sec)
                t += float(dts_stat[k])

            # 2. Rapid Straight Stroke (1000 px/s, ~0.5 s)
            pipe.reset()
            n_stroke = 30 if profile == "60fps" else 18
            dts_stroke = _generate_dts(n_stroke, profile, rng)
            t = 0.0
            stroke_lags: List[float] = []
            stroke_gated = 0
            for k in range(n_stroke):
                tx = 150.0 + 1000.0 * t
                n2 = rng.normal(0.0, 2.5, size=(21, 2))
                n3 = rng.normal(0.0, 0.002, size=(21, 3))
                out = pipe.process_detection(
                    _make_synthetic_detection(tx, 360.0, True, n2, n3, width, height),
                    frame_shape,
                    t,
                )
                if out.tracking_status == TrackingStatus.GATED:
                    stroke_gated += 1
                if k >= 6 and out.cursor_xy is not None:
                    stroke_lags.append(tx - out.cursor_xy[0])
                t += float(dts_stroke[k])

            # 3. Sharp 90-deg Corner (800 px/s) -> measure overshoot (px)
            pipe.reset()
            n_leg = 20 if profile == "60fps" else 12
            dts_c = _generate_dts(2 * n_leg, profile, rng)
            t = 0.0
            corner_x = 0.0
            peak_after_x = 0.0
            corner_gated = 0
            cur_x, cur_y = 200.0, 200.0
            for k in range(2 * n_leg):
                if k == n_leg:
                    corner_x = cur_x
                out = pipe.process_detection(
                    _make_synthetic_detection(cur_x, cur_y, True, None, None, width, height),
                    frame_shape,
                    t,
                )
                if out.tracking_status == TrackingStatus.GATED:
                    corner_gated += 1
                if k >= n_leg and out.cursor_xy is not None:
                    peak_after_x = max(peak_after_x, out.cursor_xy[0] - corner_x)
                dt_k = float(dts_c[k])
                t += dt_k
                if k < n_leg:
                    cur_x += 800.0 * dt_k
                else:
                    cur_y += 800.0 * dt_k

            # 4. Curved Circle Trajectory (R = 140 px, 1.0 rev/s, ~1.0 s, 2D noise 2.0 px)
            pipe.reset()
            n_circ = 60 if profile == "60fps" else 34
            dts_circ = _generate_dts(n_circ, profile, rng)
            t = 0.0
            circ_errs: List[float] = []
            circ_gated = 0
            cx0, cy0, radius = 640.0, 360.0, 140.0
            for k in range(n_circ):
                theta = 2.0 * math.pi * t
                tx = cx0 + radius * math.cos(theta)
                ty = cy0 + radius * math.sin(theta)
                n2 = rng.normal(0.0, 2.0, size=(21, 2))
                out = pipe.process_detection(
                    _make_synthetic_detection(tx, ty, True, n2, None, width, height),
                    frame_shape,
                    t,
                )
                if out.tracking_status == TrackingStatus.GATED:
                    circ_gated += 1
                if k >= 6 and out.cursor_xy is not None:
                    circ_errs.append(math.hypot(out.cursor_xy[0] - tx, out.cursor_xy[1] - ty))
                t += float(dts_circ[k])

            # 5. +300 px Single-Frame Outlier Spike
            pipe.reset()
            dt_nom = 1.0 / (60.0 if profile == "60fps" else 30.0)
            for k in range(10):
                pipe.process_detection(
                    _make_synthetic_detection(500.0, 360.0, True, None, None, width, height),
                    frame_shape,
                    k * dt_nom,
                )
            spike_out = pipe.process_detection(
                _make_synthetic_detection(800.0, 360.0, True, None, None, width, height),
                frame_shape,
                10 * dt_nom,
            )
            spike_jump = abs(spike_out.cursor_xy[0] - 500.0) if spike_out.cursor_xy else 0.0

            # 6. Occlusion: 3-frame recovery + 6-frame LOST -> PINCH_STOP
            pipe.reset()
            for k in range(5):
                pipe.process_detection(
                    _make_synthetic_detection(500.0 + k * 4.0, 360.0, True, None, None, width, height),
                    frame_shape,
                    k * dt_nom,
                )
            c3 = [
                pipe.process_detection(None, frame_shape, (5 + j) * dt_nom)
                for j in range(3)
            ]
            rec_out = pipe.process_detection(
                _make_synthetic_detection(532.0, 360.0, True, None, None, width, height),
                frame_shape,
                8 * dt_nom,
            )
            # Confirm re-entry (2nd frame) for non-coasting modes (ONE_EURO/RAW) before testing LOST -> PINCH_STOP
            pipe.process_detection(
                _make_synthetic_detection(536.0, 360.0, True, None, None, width, height),
                frame_shape,
                9 * dt_nom,
            )
            c6 = [
                pipe.process_detection(None, frame_shape, (10 + j) * dt_nom)
                for j in range(6)
            ]

            # 7. Pipeline CPU Latency (400 warm iterations)
            pipe.reset()
            det_bench = _make_synthetic_detection(500.0, 360.0, True, None, None, width, height)
            for k in range(20):
                pipe.process_detection(det_bench, frame_shape, k * dt_nom)
            t0 = time.perf_counter()
            n_lat = 400
            for k in range(20, 20 + n_lat):
                pipe.process_detection(det_bench, frame_shape, k * dt_nom)
            cpu_ms = (time.perf_counter() - t0) * 1000.0 / n_lat

            profile_res[mode.value] = {
                "stat_jitter_px": float(np.std(stat_xs)) if stat_xs else 0.0,
                "pinch_gap_jitter_mm": float(np.std(stat_gaps_mm)) if stat_gaps_mm else 0.0,
                "max_dwell_sec": max_dwell,
                "hold_to_snap_pass": max_dwell >= _DWELL_SNAP_TARGET_SEC,
                "stroke_lag_px": float(np.mean(stroke_lags)) if stroke_lags else 0.0,
                "stroke_rmse_px": float(np.sqrt(np.mean(np.square(stroke_lags)))) if stroke_lags else 0.0,
                "stroke_gated": stroke_gated,
                "corner_overshoot_px": peak_after_x,
                "corner_gated": corner_gated,
                "circle_rmse_px": float(np.sqrt(np.mean(np.square(circ_errs)))) if circ_errs else 0.0,
                "circle_gated": circ_gated,
                "false_gated_total": stroke_gated + corner_gated + circ_gated,
                "spike_gated": spike_out.tracking_status == TrackingStatus.GATED,
                "spike_jump_px": spike_jump,
                "coast_3f_recovered": (
                    all(f.tracking_status == TrackingStatus.COASTING for f in c3)
                    and rec_out.tracking_status == TrackingStatus.MEASURED
                    and rec_out.pinch_state == PinchState.PINCHING
                ),
                "lost_emits_pinch_stop": (
                    c6[-1].tracking_status == TrackingStatus.LOST
                    and any(f.pinch_state == PinchState.PINCH_STOP for f in c6)
                ),
                "cpu_ms": cpu_ms,
            }
        results[profile] = profile_res

    return results


def format_benchmark_table(results: Dict[str, Any]) -> str:
    """Format `run_offline_benchmark()` results as a complete CLI comparison table."""
    width_line = 132
    lines = [
        "",
        "=" * width_line,
        " AirBlackboard [T06] Offline Comparative Benchmark (KALMAN vs ONE_EURO vs RAW)",
        "=" * width_line,
    ]
    for profile, modes in results.items():
        lines.append(f"\nProfile: {profile}")
        lines.append(
            f" {'Mode':8s} | {'Stat2D':>7s} | {'Gap3D':>6s} | {'Dwell':>6s} | "
            f"{'Lag1000':>8s} | {'StkRMSE':>7s} | {'90°Ovr':>7s} | {'CirRMSE':>7s} | "
            f"{'FGate':>5s} | {'+300px':>7s} | {'Coast3F':>7s} | {'LostStop':>8s} | {'FilterCPU':>9s}"
        )
        lines.append("-" * width_line)
        for mode_name, m in modes.items():
            spike_str = "GATED" if m["spike_gated"] else f"+{m['spike_jump_px']:.0f}px"
            coast_str = "PASS" if m["coast_3f_recovered"] else "N/A"
            lost_str = "PASS" if m["lost_emits_pinch_stop"] else "FAIL"
            lines.append(
                f" {mode_name:8s} | {m['stat_jitter_px']:5.2f}px | {m['pinch_gap_jitter_mm']:4.2f}mm | "
                f"{m['max_dwell_sec']:5.2f}s | {m['stroke_lag_px']:+6.2f}px | "
                f"{m['stroke_rmse_px']:5.2f}px | {m['corner_overshoot_px']:5.1f}px | "
                f"{m['circle_rmse_px']:5.2f}px | {m['false_gated_total']:5d} | "
                f"{spike_str:>7s} | {coast_str:>7s} | {lost_str:>8s} | {m['cpu_ms']:7.3f}ms"
            )
    lines.append("=" * width_line)
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Live Webcam Interactive Tuning Sandbox (Lazy cv2 + Shared RawHandDetector)
# ---------------------------------------------------------------------------

def _draw_trail(
    canvas: np.ndarray,
    points: Deque[Optional[Tuple[float, float]]],
    color_bgr: Tuple[int, int, int],
    thickness: int,
    cv2_mod: Any,
) -> None:
    """Draw a segmented polyline trail (`None` breaks strokes cleanly)."""
    prev: Optional[Tuple[int, int]] = None
    for pt in points:
        if pt is None:
            prev = None
            continue
        cur = (int(round(pt[0])), int(round(pt[1])))
        if prev is not None:
            cv2_mod.line(canvas, prev, cur, color_bgr, thickness, cv2_mod.LINE_AA)
        prev = cur


def _draw_tuner_overlay(
    frame_bgr: np.ndarray,
    tracking: HandTrackingFrame,
    raw_trail: Deque[Optional[Tuple[float, float]]],
    filt_trail: Deque[Optional[Tuple[float, float]]],
    stats: TuningStats,
    cfg: KalmanConfig,
    pipe_cfg: TrackingPipelineConfig,
    idx_straightness: float,
    mid_straightness: float,
    cv2_mod: Any,
) -> None:
    """Render skeleton, Raw vs Filtered trails, Predict-vs-Measured HUD, and Dwell Ring."""
    # 1. Hand skeleton (subtle gray)
    if tracking.pose is not None:
        pts = tracking.pose.landmarks_pixel
        for a, b in HAND_CONNECTIONS:
            p1 = (int(round(pts[a, 0])), int(round(pts[a, 1])))
            p2 = (int(round(pts[b, 0])), int(round(pts[b, 1])))
            cv2_mod.line(frame_bgr, p1, p2, (110, 110, 110), 1, cv2_mod.LINE_AA)

    # 2. Simulated ink trails: Raw (red-orange) underneath, Filtered (cyan) on top
    _draw_trail(frame_bgr, raw_trail, (60, 80, 235), 2, cv2_mod)
    _draw_trail(frame_bgr, filt_trail, (255, 230, 0), 3, cv2_mod)

    # 3. Predict-vs-Measured dots & error vector
    if tracking.measured_cursor_xy is not None:
        mp_pt = (int(round(tracking.measured_cursor_xy[0])), int(round(tracking.measured_cursor_xy[1])))
        cv2_mod.circle(frame_bgr, mp_pt, 5, (40, 40, 240), -1, cv2_mod.LINE_AA)  # Red = Raw
    if tracking.predicted_cursor_xy is not None:
        pr_pt = (int(round(tracking.predicted_cursor_xy[0])), int(round(tracking.predicted_cursor_xy[1])))
        cv2_mod.circle(frame_bgr, pr_pt, 6, (60, 230, 90), 2, cv2_mod.LINE_AA)  # Green = Predicted
    if tracking.measured_cursor_xy is not None and tracking.predicted_cursor_xy is not None:
        cv2_mod.line(
            frame_bgr,
            (int(round(tracking.predicted_cursor_xy[0])), int(round(tracking.predicted_cursor_xy[1]))),
            (int(round(tracking.measured_cursor_xy[0])), int(round(tracking.measured_cursor_xy[1]))),
            (0, 220, 255),
            1,
            cv2_mod.LINE_AA,
        )

    # 4. Active cursor & Hold-to-Snap Dwell Ring
    if tracking.cursor_xy is not None:
        cx, cy = int(round(tracking.cursor_xy[0])), int(round(tracking.cursor_xy[1]))
        cursor_col = (220, 40, 255) if tracking.is_eraser_gesture else (255, 230, 0)
        radius = 8 if tracking.pinch_state in (PinchState.PINCH_START, PinchState.PINCHING) else 6
        cv2_mod.circle(frame_bgr, (cx, cy), radius, cursor_col, 2, cv2_mod.LINE_AA)

        if tracking.dwell_duration_sec > 0.05:
            frac = min(1.0, tracking.dwell_duration_sec / _DWELL_SNAP_TARGET_SEC)
            ring_col = (60, 240, 90) if frac >= 1.0 else (0, 215, 255)
            cv2_mod.ellipse(
                frame_bgr,
                (cx, cy),
                (22, 22),
                -90.0,
                0.0,
                360.0 * frac,
                ring_col,
                3,
                cv2_mod.LINE_AA,
            )
            if frac >= 1.0:
                cv2_mod.putText(
                    frame_bgr,
                    "SNAP READY",
                    (cx + 26, cy + 5),
                    cv2_mod.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (60, 240, 90),
                    2,
                    cv2_mod.LINE_AA,
                )

    # 5. Adaptive Translucent Telemetry HUD Panel (fits 640p through 1080p cleanly)
    panel_w = min(frame_bgr.shape[1] - 20, 880)
    panel_h = 198
    overlay = frame_bgr.copy()
    cv2_mod.rectangle(overlay, (10, 10), (10 + panel_w, 10 + panel_h), (20, 22, 28), -1)
    cv2_mod.addWeighted(overlay, 0.72, frame_bgr, 0.28, 0.0, frame_bgr)

    status_colors = {
        TrackingStatus.MEASURED: (60, 230, 90),
        TrackingStatus.COASTING: (0, 200, 255),
        TrackingStatus.GATED: (40, 80, 255),
        TrackingStatus.LOST: (150, 150, 150),
    }
    noise = stats.empirical_noise_summary()
    font = cv2_mod.FONT_HERSHEY_SIMPLEX
    st_col = status_colors[tracking.tracking_status]

    is_pinch_mode = pipe_cfg.gesture_mode == GestureMode.PINCH_3D
    if is_pinch_mode:
        state_label = (
            f"PINCH: {tracking.pinch_state.value}{' (ERASER)' if tracking.is_eraser_gesture else ''}"
        )
    else:
        draw_label = (
            "1F DRAW"
            if tracking.pinch_state in (PinchState.PINCH_START, PinchState.PINCHING)
            else "2F HOVER"
        )
        state_label = f"1F/2F: {draw_label} ({tracking.pinch_state.value})"
    cv2_mod.putText(
        frame_bgr,
        f"Mode: {tracking.tracker_mode.value} | Status: {tracking.tracking_status.value} "
        f"| {state_label} "
        f"| {stats.live_fps:.1f} FPS (det {stats.mean_detect_ms:.1f}ms / flt {stats.mean_filter_ms:.2f}ms)",
        (22, 36),
        font,
        0.48,
        st_col,
        2,
        cv2_mod.LINE_AA,
    )
    cv2_mod.putText(
        frame_bgr,
        f"Q_2d={cfg.process_noise_2d:.1e}  R_2d={cfg.measurement_noise_2d:.1f} px^2  "
        f"Q_3d={cfg.process_noise_3d:.2g}  R_3d={cfg.measurement_noise_3d:.1e} m^2  "
        f"Gate={cfg.gate_min_jump_px:.0f}px  Coast={cfg.max_coast_frames}",
        (22, 64),
        font,
        0.46,
        (235, 235, 235),
        1,
        cv2_mod.LINE_AA,
    )
    if is_pinch_mode:
        gap_extra = ""
        if tracking.pose is not None:
            w3 = tracking.pose.world_landmarks_3d
            palm_s = max(0.04, float(tracking.pose.ref_scale))
            idx_pct = (float(np.linalg.norm(w3[THUMB_TIP] - w3[INDEX_TIP])) / palm_s) * 100.0
            mid_pct = (float(np.linalg.norm(w3[THUMB_TIP] - w3[MIDDLE_TIP])) / palm_s) * 100.0
            gap_extra = f" [Idx={idx_pct:.0f}% Mid={mid_pct:.0f}%]"
        line3_text = (
            f"3D Pinch: {tracking.pinch_ratio * 100.0:.0f}% ({tracking.pinch_dist_3d_m * 100.0:.2f}cm){gap_extra} "
            f"[In<={pipe_cfg.pinch_enter_ratio * 100.0:.0f}% Out>={pipe_cfg.pinch_exit_ratio * 100.0:.0f}%] "
            f"| Dwell: {tracking.dwell_duration_sec:.2f}s "
            f"| Gated: {stats.gated_frames} (2D={stats.gated_2d_frames},3D={stats.gated_3d_frames})"
        )
        keys2_text = "Keys 2: [G]Gesture  1/2 In(-/+1%)  3/4 Out(-/+1%)  ,/. Gate  [K]Coast  [P]Report  [R]Reset  [Q]Quit"
    else:
        line3_text = (
            f"1F/2F 3D: IdxStr={idx_straightness:.2f} (In>={pipe_cfg.index_enter_straightness:.2f}) "
            f"MidStr={mid_straightness:.2f} [Draw<={pipe_cfg.middle_curl_enter:.2f} Hover>={pipe_cfg.middle_extend_exit:.2f}] "
            f"| Dwell: {tracking.dwell_duration_sec:.2f}s "
            f"| Gated: {stats.gated_frames} (2D={stats.gated_2d_frames},3D={stats.gated_3d_frames})"
        )
        keys2_text = "Keys 2: [G]Gesture  1/2 MidIn(-/+0.02)  3/4 MidOut(-/+0.02)  ,/. Gate  [K]Coast  [P]Report  [R]Reset  [Q]Quit"
    cv2_mod.putText(
        frame_bgr,
        line3_text,
        (22, 92),
        font,
        0.42,
        (200, 225, 255),
        1,
        cv2_mod.LINE_AA,
    )
    cv2_mod.putText(
        frame_bgr,
        f"Stationary (n={int(noise['samples'])}) -> 2D: {noise['raw_std_2d_px']:.2f}->{noise['filt_std_2d_px']:.2f}px "
        f"(R2d={noise['raw_r_2d_px2']:.1f}) | 3D: {noise['raw_std_3d_mm']:.2f}->{noise['filt_std_3d_mm']:.2f}mm "
        f"| 3DGap: {noise['pinch_gap_jitter_mm']:.2f}mm",
        (22, 120),
        font,
        0.45,
        (160, 255, 180),
        1,
        cv2_mod.LINE_AA,
    )
    cv2_mod.putText(
        frame_bgr,
        "Keys 1: [M] Mode   [ / ] Q_2d   - / = R_2d   { / } Q_3d   _ / + R_3d",
        (22, 148),
        font,
        0.44,
        (185, 190, 200),
        1,
        cv2_mod.LINE_AA,
    )
    cv2_mod.putText(
        frame_bgr,
        keys2_text,
        (22, 172),
        font,
        0.41,
        (185, 190, 200),
        1,
        cv2_mod.LINE_AA,
    )
    cv2_mod.putText(
        frame_bgr,
        "Legend: Red=Raw  Green=Predicted  Cyan=Filtered  Yellow=Pred-Meas Error",
        (22, 196),
        font,
        0.42,
        (170, 195, 210),
        1,
        cv2_mod.LINE_AA,
    )


def run_webcam_tuner(
    camera_index: int = 0,
    width: int = 1280,
    height: int = 720,
    model_path: str = "models/hand_landmarker.task",
) -> None:
    """Launch the interactive real-webcam Kalman tuning sandbox."""
    import cv2

    from .detector import RawHandDetector

    backend = cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_ANY
    cap = cv2.VideoCapture(camera_index, backend)
    if not cap.isOpened():
        cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open webcam index {camera_index}. "
            "Check camera permissions or run `--benchmark` for offline mode."
        )

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, 60)

    # Single shared RawHandDetector reused across all live KalmanConfig/Pinch rebuilds
    shared_detector = RawHandDetector(model_path=model_path, num_hands=1)
    kalman_cfg = KalmanConfig()
    pipe_cfg = TrackingPipelineConfig(tracker_mode=TrackerMode.KALMAN, kalman_config=kalman_cfg)
    mode_cycle = [TrackerMode.KALMAN, TrackerMode.ONE_EURO, TrackerMode.RAW]
    mode_idx = 0

    def _build_pipeline(p_cfg: TrackingPipelineConfig, mode: TrackerMode) -> TrackingPipeline:
        return TrackingPipeline(
            config=replace(p_cfg, tracker_mode=mode),
            mode=mode,
            detector=shared_detector,
        )

    pipeline = _build_pipeline(pipe_cfg, mode_cycle[mode_idx])
    stats = TuningStats()
    raw_trail: Deque[Optional[Tuple[float, float]]] = deque(maxlen=120)
    filt_trail: Deque[Optional[Tuple[float, float]]] = deque(maxlen=120)
    window_name = "AirBlackboard [T06] Dev 1 Kalman Webcam Tuner (1F/2F)"
    consecutive_read_failures = 0

    print("Started Dev 1 Live Webcam Tuner (1F/2F <-> 3D Pinch A/B Comparison).")
    print("Suggested test routine (30s): hold still >= 1s (Hold-to-Snap), draw fast circles & 90-deg corners, briefly hide hand.")
    print("Press [G] to toggle 1F/2F <-> 3D_PINCH, 1/2/3/4 to tune active gesture, [M] tracker mode, [P] report, [Q]/[ESC] quit.")

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                consecutive_read_failures += 1
                if consecutive_read_failures >= _MAX_CONSECUTIVE_READ_FAILURES:
                    print(
                        "[Warning] Webcam stopped delivering frames "
                        "(check macOS Camera permissions or cable connection). Exiting..."
                    )
                    print(stats.format_report(pipeline.mode, kalman_cfg))
                    break
                time.sleep(0.005)
                fail_key = cv2.waitKey(1) & 0xFF
                if fail_key in (ord("q"), ord("Q"), 27):
                    print(stats.format_report(pipeline.mode, kalman_cfg))
                    break
                continue
            consecutive_read_failures = 0

            frame = cv2.flip(frame, 1)
            now = time.perf_counter()

            # Measure MediaPipe detection and Kalman/Pipeline filtering separately
            t_det0 = time.perf_counter()
            raw_det = shared_detector.detect_primary(frame, timestamp=now)
            t_flt0 = time.perf_counter()
            tracking = pipeline.process_detection(
                raw_det, (frame.shape[0], frame.shape[1]), now
            )
            t_end = time.perf_counter()

            detect_ms = (t_flt0 - t_det0) * 1000.0
            filter_ms = (t_end - t_flt0) * 1000.0

            stats.record(
                frame=tracking,
                raw_detection=raw_det,
                kalman_estimate=pipeline.last_kalman_estimate,
                kalman_cfg=kalman_cfg,
                filter_ms=filter_ms,
                detect_ms=detect_ms,
                wall_time=now,
            )

            # Record simulated ink trails during active draw gesture (skip eraser)
            if (
                tracking.pinch_state in (PinchState.PINCH_START, PinchState.PINCHING)
                and not tracking.is_eraser_gesture
                and tracking.cursor_xy is not None
            ):
                if tracking.pinch_state == PinchState.PINCH_START:
                    raw_trail.append(None)
                    filt_trail.append(None)
                raw_trail.append(tracking.measured_cursor_xy)
                filt_trail.append(tracking.cursor_xy)
            elif tracking.pinch_state == PinchState.PINCH_STOP:
                raw_trail.append(None)
                filt_trail.append(None)

            _draw_tuner_overlay(
                frame,
                tracking,
                raw_trail,
                filt_trail,
                stats,
                kalman_cfg,
                pipe_cfg,
                pipeline.last_index_straightness,
                pipeline.last_middle_straightness,
                cv2,
            )
            cv2.imshow(window_name, frame)

            key = cv2.waitKey(1) & 0xFF
            try:
                if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                    print(stats.format_report(pipeline.mode, kalman_cfg))
                    break
            except Exception:
                pass
            if key in (ord("q"), ord("Q"), 27):
                print(stats.format_report(pipeline.mode, kalman_cfg))
                break
            elif key in (ord("p"), ord("P")):
                print(stats.format_report(pipeline.mode, kalman_cfg))
            elif key in (ord("r"), ord("R")):
                stats.reset()
                raw_trail.clear()
                filt_trail.clear()
                pipeline.reset()
                print("[Reset] Cleared stats, trails, and filter state.")
            elif key in (ord("g"), ord("G")):
                next_g = (
                    GestureMode.PINCH_3D
                    if pipeline.gesture_mode == GestureMode.ONE_FINGER
                    else GestureMode.ONE_FINGER
                )
                pipe_cfg = replace(pipe_cfg, gesture_mode=next_g)
                pipeline.set_gesture_mode(next_g)
                raw_trail.clear()
                filt_trail.clear()
                print(f"[Gesture] Switched live to {next_g.value}")
            elif key in (ord("m"), ord("M")):
                print(stats.format_report(pipeline.mode, kalman_cfg))
                mode_idx = (mode_idx + 1) % len(mode_cycle)
                pipeline.set_mode(mode_cycle[mode_idx])
                stats.reset()
                raw_trail.clear()
                filt_trail.clear()
                print(f"[Mode] Switched to {pipeline.mode.value} (stats reset for clean comparison).")
            elif key in (ord("1"), ord("2"), ord("3"), ord("4")):
                if pipe_cfg.gesture_mode == GestureMode.PINCH_3D:
                    ent_r = pipe_cfg.pinch_enter_ratio
                    ext_r = pipe_cfg.pinch_exit_ratio
                    if key == ord("1"):
                        ent_r = max(0.14, round(ent_r - 0.01, 3))
                    elif key == ord("2"):
                        ent_r = min(round(ext_r - 0.05, 3), round(ent_r + 0.01, 3))
                    elif key == ord("3"):
                        ext_r = max(round(ent_r + 0.05, 3), round(ext_r - 0.01, 3))
                    elif key == ord("4"):
                        ext_r = min(0.60, round(ext_r + 0.01, 3))
                    pipe_cfg = replace(
                        pipe_cfg,
                        pinch_enter_ratio=ent_r,
                        pinch_exit_ratio=ext_r,
                        pinch_enter_distance_m=max(0.030, round(ent_r * 0.13, 4)),
                        pinch_exit_distance_m=max(0.044, round(ext_r * 0.13, 4)),
                    )
                    print(
                        f"[3D Pinch Tuned] enter={ent_r * 100.0:.0f}% (cap {pipe_cfg.pinch_enter_distance_m * 100.0:.1f} cm), "
                        f"exit={ext_r * 100.0:.0f}% (cap {pipe_cfg.pinch_exit_distance_m * 100.0:.1f} cm)"
                    )
                else:
                    mid_in = pipe_cfg.middle_curl_enter
                    mid_out = pipe_cfg.middle_extend_exit
                    if key == ord("1"):
                        mid_in = max(0.40, round(mid_in - 0.02, 2))
                    elif key == ord("2"):
                        mid_in = min(round(mid_out - 0.04, 2), round(mid_in + 0.02, 2))
                    elif key == ord("3"):
                        mid_out = max(round(mid_in + 0.04, 2), round(mid_out - 0.02, 2))
                    elif key == ord("4"):
                        mid_out = min(0.96, round(mid_out + 0.02, 2))
                    pipe_cfg = replace(
                        pipe_cfg,
                        middle_curl_enter=mid_in,
                        middle_extend_exit=mid_out,
                    )
                    print(
                        f"[1F/2F Tuned] middle_curl_enter={mid_in:.2f}, "
                        f"middle_extend_exit={mid_out:.2f}"
                    )
                pipeline = _build_pipeline(pipe_cfg, pipeline.mode)
                raw_trail.append(None)
                filt_trail.append(None)
            elif key in (
                ord("["), ord("]"), ord("-"), ord("="),
                ord("{"), ord("}"), ord("_"), ord("+"),
                ord(","), ord("."), ord("k"), ord("K"),
            ):
                new_cfg = kalman_cfg
                if key == ord("["):
                    new_cfg = replace(kalman_cfg, process_noise_2d=max(1e3, kalman_cfg.process_noise_2d * 0.5))
                elif key == ord("]"):
                    new_cfg = replace(kalman_cfg, process_noise_2d=min(1e7, kalman_cfg.process_noise_2d * 2.0))
                elif key == ord("-"):
                    new_cfg = replace(kalman_cfg, measurement_noise_2d=max(1.0, kalman_cfg.measurement_noise_2d * 0.5))
                elif key == ord("="):
                    new_cfg = replace(kalman_cfg, measurement_noise_2d=min(256.0, kalman_cfg.measurement_noise_2d * 2.0))
                elif key == ord("{"):
                    new_cfg = replace(kalman_cfg, process_noise_3d=max(1e-3, kalman_cfg.process_noise_3d * 0.5))
                elif key == ord("}"):
                    new_cfg = replace(kalman_cfg, process_noise_3d=min(10.0, kalman_cfg.process_noise_3d * 2.0))
                elif key == ord("_"):
                    new_cfg = replace(kalman_cfg, measurement_noise_3d=max(1e-7, kalman_cfg.measurement_noise_3d * 0.5))
                elif key == ord("+"):
                    new_cfg = replace(kalman_cfg, measurement_noise_3d=min(1e-3, kalman_cfg.measurement_noise_3d * 2.0))
                elif key == ord(","):
                    new_cfg = replace(kalman_cfg, gate_min_jump_px=max(30.0, kalman_cfg.gate_min_jump_px - 10.0))
                elif key == ord("."):
                    new_cfg = replace(
                        kalman_cfg,
                        gate_min_jump_px=min(kalman_cfg.gate_euclidean_px, kalman_cfg.gate_min_jump_px + 10.0),
                    )
                elif key in (ord("k"), ord("K")):
                    new_cfg = replace(kalman_cfg, max_coast_frames=(kalman_cfg.max_coast_frames + 1) % 9)

                kalman_cfg = new_cfg
                pipe_cfg = replace(pipe_cfg, kalman_config=kalman_cfg)
                pipeline = _build_pipeline(pipe_cfg, pipeline.mode)
                stats.reset()
                raw_trail.append(None)
                filt_trail.append(None)
                print(
                    f"[Tuned] Q_2d={kalman_cfg.process_noise_2d:.2e}, R_2d={kalman_cfg.measurement_noise_2d:.1f}, "
                    f"Q_3d={kalman_cfg.process_noise_3d:.3g}, R_3d={kalman_cfg.measurement_noise_3d:.2e}, "
                    f"gate_min_px={kalman_cfg.gate_min_jump_px:.0f}, max_coast={kalman_cfg.max_coast_frames}"
                )
    finally:
        pipeline.close()
        shared_detector.close()
        cap.release()
        cv2.destroyAllWindows()


def main(argv: Optional[List[str]] = None) -> int:
    """CLI entry point for `python -m src.tracking.demo`."""
    parser = argparse.ArgumentParser(
        description="AirBlackboard [T06] Dev 1 Kalman Webcam Tuner & Offline Benchmark"
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Run deterministic headless benchmark comparing KALMAN, ONE_EURO, and RAW.",
    )
    parser.add_argument("--camera", type=int, default=0, help="Webcam device index (default: 0).")
    parser.add_argument("--width", type=int, default=1280, help="Capture width in px (default: 1280).")
    parser.add_argument("--height", type=int, default=720, help="Capture height in px (default: 720).")
    parser.add_argument(
        "--model",
        type=str,
        default="models/hand_landmarker.task",
        help="Path to MediaPipe hand_landmarker.task model.",
    )
    args = parser.parse_args(argv)

    if args.benchmark:
        res = run_offline_benchmark()
        print(format_benchmark_table(res))
        return 0

    run_webcam_tuner(
        camera_index=args.camera,
        width=args.width,
        height=args.height,
        model_path=args.model,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
