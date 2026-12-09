"""
test_tracking.py - Unit & Regression Tests for Dev 1 (`src/tracking/`).

Covers Tickets [T03], [T04] & [T05]:
- `Hand3DPose` compliance with `HandPoseProtocol`, defensive copying, NaN/Inf/collinear/overflow guards
- Orthonormal 3D basis (`basis_x`, `basis_y`, `basis_z`) & gimbal-lock-safe Euler angles
- Simulated pose generator (`generate_simulated_hand_pose`)
- `RawHandDetector` zero smoothing, monotonic timestamps (explicit & perf_counter), input validation,
  None-safe Category handling, owned vs. injected `close()`, and `RawHandDetection -> Hand3DPose` flow
- `KalmanLandmarkEstimator` vectorized 21-landmark Predict/Correct, RMSE reduction, outlier gating,
  short-term coasting (1-5 -> LOST on 6), PSD covariance symmetry, defensive copies, and < 0.5 ms latency
- `TrackingPipeline` compliance with `TrackingPipelineProtocol`, live `KALMAN`/`ONE_EURO`/`RAW`
  switching, 3D rotation-invariant Schmitt hysteresis (draw + thumb/middle eraser + gesture lock),
  `LOST -> PINCH_STOP`, GoodNotes stillness dwell timer, and overflow/timing guards
- True runtime lazy-import decoupling (no MediaPipe/CV2/Matplotlib when importing pure-NumPy modules)
- Python 3.9+ `typing.get_type_hints()` compatibility and zero `src.legacy_*` imports
"""

from __future__ import annotations

import ast
import math
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace
from typing import Any, List, Optional, Tuple, get_type_hints

import numpy as np
import pytest

from src.contracts import (
    HAND_CONNECTIONS,
    HandPoseProtocol,
    HandTrackingFrame,
    INDEX_MCP,
    INDEX_TIP,
    MIDDLE_MCP,
    MIDDLE_TIP,
    PINKY_MCP,
    PinchState,
    RING_DIP,
    RING_MCP,
    RING_PIP,
    THUMB_TIP,
    TrackerMode,
    TrackingPipelineProtocol,
    TrackingStatus,
    WRIST,
)
from src.tracking import (
    Hand3DPose,
    KalmanConfig,
    KalmanEstimate,
    KalmanLandmarkEstimator,
    RawHandDetection,
    RawHandDetector,
    TrackingPipeline,
    TrackingPipelineConfig,
    generate_simulated_hand_pose,
)
from src.tracking.kinematics import _rotation_matrix_xyz


def _make_synthetic_pose(
    handedness: str = "Right",
    rotation_matrix: Optional[np.ndarray] = None,
) -> Hand3DPose:
    """Create a synthetic 3D hand pose with known palm dimensions."""
    world_3d = np.zeros((21, 3), dtype=np.float64)
    world_3d[WRIST] = [0.0, 0.0, 0.0]
    world_3d[INDEX_MCP] = [-0.04, 0.08, 0.0]
    world_3d[MIDDLE_MCP] = [0.0, 0.09, 0.0]
    world_3d[PINKY_MCP] = [0.04, 0.07, 0.0]
    world_3d[THUMB_TIP] = [-0.02, 0.12, 0.0]
    world_3d[INDEX_TIP] = [-0.02, 0.14, 0.0]

    if rotation_matrix is not None:
        world_3d = world_3d @ rotation_matrix.T

    pixel_2d = np.zeros((21, 2), dtype=np.float64)
    pixel_2d[THUMB_TIP] = [300.0, 280.0]
    pixel_2d[INDEX_TIP] = [310.0, 275.0]

    norm_2d = np.zeros((21, 3), dtype=np.float64)
    norm_2d[:, 0] = pixel_2d[:, 0] / 640.0
    norm_2d[:, 1] = pixel_2d[:, 1] / 480.0

    return Hand3DPose(
        handedness=handedness,
        confidence=0.95,
        landmarks_2d=norm_2d,
        landmarks_pixel=pixel_2d,
        world_landmarks_3d=world_3d,
    )


def _pose_from_rotation(rot: np.ndarray) -> Hand3DPose:
    """Build a Right-hand pose whose exact orthonormal local frame equals `rot`."""
    # Canonical frame where Y = [0, 1, 0], X = [1, 0, 0], Z = [0, 0, 1]
    # For Right hand: v1 = index - wrist, v2 = pinky - wrist -> v1 x v2 = +Z
    base = np.zeros((21, 3), dtype=np.float64)
    base[WRIST] = [0.0, 0.0, 0.0]
    base[MIDDLE_MCP] = [0.0, 0.09, 0.0]
    base[INDEX_MCP] = [0.04, 0.0, 0.0]
    base[PINKY_MCP] = [0.0, 0.04, 0.0]
    world_3d = base @ rot.T
    return Hand3DPose(
        handedness="Right",
        confidence=0.99,
        landmarks_2d=np.zeros((21, 3), dtype=np.float64),
        landmarks_pixel=np.zeros((21, 2), dtype=np.float64),
        world_landmarks_3d=world_3d,
    )


def _make_fake_mp_result(
    norm_xyz: np.ndarray,
    world_xyz: np.ndarray,
    handedness: Optional[str] = "Right",
    score: Optional[float] = 0.97,
) -> SimpleNamespace:
    """Build a minimal MediaPipe-like detection result object for unit testing."""
    lm_2d = [SimpleNamespace(x=float(p[0]), y=float(p[1]), z=float(p[2])) for p in norm_xyz]
    lm_3d = [SimpleNamespace(x=float(p[0]), y=float(p[1]), z=float(p[2])) for p in world_xyz]
    cat = SimpleNamespace(category_name=handedness, score=score)
    return SimpleNamespace(
        hand_landmarks=[lm_2d],
        hand_world_landmarks=[lm_3d],
        handedness=[[cat]],
    )


class _RecordingFakeLandmarker:
    """Mock MediaPipe HandLandmarker that records timestamps and replays queued results."""

    def __init__(self, results: List[Any], raise_on_detect: Optional[Exception] = None) -> None:
        self._results = list(results)
        self._raise_on_detect = raise_on_detect
        self.recorded_timestamps_ms: List[int] = []
        self.closed: bool = False

    def detect_for_video(self, mp_image: Any, timestamp_ms: int) -> Any:
        self.recorded_timestamps_ms.append(timestamp_ms)
        if self._raise_on_detect is not None:
            raise self._raise_on_detect
        if self._results:
            return self._results.pop(0)
        return SimpleNamespace(hand_landmarks=[], hand_world_landmarks=[], handedness=[])

    def close(self) -> None:
        self.closed = True


# ---------------------------------------------------------------------------
# Kinematics Tests (`src/tracking/kinematics.py`)
# ---------------------------------------------------------------------------

def test_hand3d_pose_satisfies_contract_protocol() -> None:
    """Hand3DPose must satisfy HandPoseProtocol and compute metric palm geometry."""
    pose = _make_synthetic_pose()

    assert isinstance(pose, HandPoseProtocol)
    assert np.isclose(pose.palm_length, 0.09, atol=1e-6)
    assert np.isclose(pose.palm_width, math.hypot(0.08, 0.01), atol=1e-6)
    assert np.isclose(pose.ref_scale, 0.09, atol=1e-6)
    expected_center = np.array([0.0, 0.06, 0.0], dtype=np.float64)
    assert np.allclose(pose.palm_center, expected_center, atol=1e-6)
    assert pose.palm_center_2d.shape == (2,)
    assert len(HAND_CONNECTIONS) == 21


@pytest.mark.parametrize("handedness", ["Right", "Left"])
def test_hand3d_pose_orthonormal_basis_under_3d_rotation(handedness: str) -> None:
    """Local basis (basis_x, basis_y, basis_z) must be machine-precision orthonormal."""
    rot = _rotation_matrix_xyz(0.7, 1.1, 1.5)
    pose = _make_synthetic_pose(handedness=handedness, rotation_matrix=rot)
    bx, by, bz = pose.basis_x, pose.basis_y, pose.basis_z

    # Strict unit length (no +_EPS bias on basis_z)
    assert np.isclose(np.linalg.norm(bx), 1.0, atol=1e-12)
    assert np.isclose(np.linalg.norm(by), 1.0, atol=1e-12)
    assert np.isclose(np.linalg.norm(bz), 1.0, atol=1e-12)
    assert np.isclose(np.dot(bx, by), 0.0, atol=1e-12)
    assert np.isclose(np.dot(by, bz), 0.0, atol=1e-12)
    assert np.isclose(np.dot(bx, bz), 0.0, atol=1e-12)
    assert np.isclose(np.linalg.det(np.column_stack((bx, by, bz))), 1.0, atol=1e-12)
    assert isinstance(pose.pitch_deg, float)
    assert isinstance(pose.yaw_deg, float)
    assert isinstance(pose.roll_deg, float)


def test_hand3d_pose_left_vs_right_flips_palm_normal() -> None:
    """Identical 3D points labeled Left vs Right must produce opposite palm normals."""
    right_pose = _make_synthetic_pose(handedness="Right")
    left_pose = _make_synthetic_pose(handedness="Left")
    assert np.allclose(right_pose.basis_z, -left_pose.basis_z, atol=1e-12)


def test_hand3d_pose_defensive_copy_prevents_aliasing() -> None:
    """In-place mutation of caller arrays must not corrupt stored Hand3DPose state."""
    norm_2d = np.zeros((21, 3), dtype=np.float64)
    pixel_2d = np.full((21, 2), 100.0, dtype=np.float64)
    world_3d = np.zeros((21, 3), dtype=np.float64)
    world_3d[MIDDLE_MCP] = [0.0, 0.09, 0.0]
    world_3d[INDEX_MCP] = [-0.04, 0.08, 0.0]
    world_3d[PINKY_MCP] = [0.04, 0.07, 0.0]
    world_3d[THUMB_TIP] = [-0.01, 0.12, 0.0]

    pose = Hand3DPose("Right", 0.95, norm_2d, pixel_2d, world_3d)
    orig_thumb_3d = pose.thumb_tip_3d.copy()
    orig_thumb_2d = pose.thumb_tip_2d.copy()

    # Mutate caller buffers in-place (simulating Kalman state buffer reuse)
    norm_2d[:] = 999.0
    pixel_2d[:] = 999.0
    world_3d[:] = 999.0

    assert np.allclose(pose.thumb_tip_3d, orig_thumb_3d, atol=0.0)
    assert np.allclose(pose.thumb_tip_2d, orig_thumb_2d, atol=0.0)
    assert np.allclose(pose.landmarks_2d, 0.0, atol=0.0)


def test_hand3d_pose_rejects_nan_inf_and_invalid_shapes() -> None:
    """Non-finite values (NaN/Inf) or invalid shapes must fail fast with ValueError."""
    valid_2d = np.zeros((21, 3), dtype=np.float64)
    valid_px = np.zeros((21, 2), dtype=np.float64)
    valid_3d = np.zeros((21, 3), dtype=np.float64)

    nan_3d = valid_3d.copy()
    nan_3d[MIDDLE_MCP, 1] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        Hand3DPose("Right", 0.9, valid_2d, valid_px, nan_3d)

    inf_px = valid_px.copy()
    inf_px[0, 0] = float("inf")
    with pytest.raises(ValueError, match="finite"):
        Hand3DPose("Right", 0.9, valid_2d, inf_px, valid_3d)

    with pytest.raises(ValueError, match="confidence"):
        Hand3DPose("Right", float("nan"), valid_2d, valid_px, valid_3d)

    with pytest.raises(ValueError, match="landmarks_pixel"):
        Hand3DPose("Right", 0.9, valid_2d, np.zeros((20, 2)), valid_3d)


def test_hand3d_pose_degenerate_collinear_and_overflow_fallback() -> None:
    """Zero, collinear (norm_fwd > 0, norm_n == 0), and overflowed landmarks fall back cleanly."""
    # 1. All-zero landmarks
    zero_pose = Hand3DPose("Right", 0.5, np.zeros((21, 3)), np.zeros((21, 2)), np.zeros((21, 3)))
    assert isinstance(zero_pose, HandPoseProtocol)
    assert np.isclose(zero_pose.ref_scale, 0.04, atol=1e-12)
    assert np.allclose(zero_pose.basis_x, [1.0, 0.0, 0.0])

    # 2. Collinear palm points: norm_fwd > 0, but v1 and v2 are parallel -> norm_n == 0
    collinear_3d = np.zeros((21, 3), dtype=np.float64)
    collinear_3d[WRIST] = [0.0, 0.0, 0.0]
    collinear_3d[INDEX_MCP] = [0.0, 0.04, 0.0]
    collinear_3d[MIDDLE_MCP] = [0.0, 0.09, 0.0]
    collinear_3d[PINKY_MCP] = [0.0, 0.07, 0.0]
    col_pose = Hand3DPose("Right", 0.8, np.zeros((21, 3)), np.zeros((21, 2)), collinear_3d)
    assert np.isclose(col_pose.palm_length, 0.09, atol=1e-12)
    assert np.allclose(col_pose.basis_z, [0.0, 0.0, 1.0])

    # 3. Finite extreme values whose norm/cross overflows float64 to Inf
    huge_3d = np.zeros((21, 3), dtype=np.float64)
    huge_3d[MIDDLE_MCP] = [1e200, 1e200, 0.0]
    huge_3d[INDEX_MCP] = [-1e200, 1e200, 0.0]
    huge_3d[PINKY_MCP] = [1e200, -1e200, 0.0]
    huge_pose = Hand3DPose("Right", 0.8, np.zeros((21, 3)), np.zeros((21, 2)), huge_3d)
    assert math.isfinite(huge_pose.ref_scale) and huge_pose.ref_scale >= 0.04
    assert np.isfinite(huge_pose.basis_x).all()
    assert math.isfinite(huge_pose.pitch_deg) and math.isfinite(huge_pose.yaw_deg)


@pytest.mark.parametrize("yaw_deg", [90.0, -90.0, 89.999, 90.001])
def test_hand3d_pose_gimbal_lock_smoothness(yaw_deg: float) -> None:
    """Near yaw = +/-90 deg (side profile), Euler extraction avoids 180-deg flips and stays valid."""
    target_roll_deg = 30.0
    rot = _rotation_matrix_xyz(0.0, math.radians(yaw_deg), math.radians(target_roll_deg))
    pose = _pose_from_rotation(rot)

    assert math.isfinite(pose.pitch_deg)
    assert math.isfinite(pose.yaw_deg)
    assert math.isfinite(pose.roll_deg)
    assert pose.pitch_deg == 0.0
    assert np.isclose(abs(pose.yaw_deg), 90.0, atol=0.01)
    assert np.isclose(pose.roll_deg, target_roll_deg, atol=0.05)

    # Reconstructed rotation matrix must match the local basis
    rebuilt = _rotation_matrix_xyz(
        math.radians(pose.pitch_deg),
        math.radians(pose.yaw_deg),
        math.radians(pose.roll_deg),
    )
    actual = np.column_stack((pose.basis_x, pose.basis_y, pose.basis_z))
    assert np.allclose(rebuilt, actual, atol=1e-4)


def test_hand3d_pose_facing_descriptions_including_down() -> None:
    """Verify qualitative facing_desc covers camera, away, edge, up, and down normals."""
    # basis_z = [0, 0, +1] -> Palm Facing Away
    assert _pose_from_rotation(np.eye(3)).facing_desc == "Palm Facing Away"
    # Rotate 180 deg around X -> basis_z = [0, 0, -1] -> Palm Facing Camera
    assert _pose_from_rotation(_rotation_matrix_xyz(math.pi, 0.0, 0.0)).facing_desc == "Palm Facing Camera"
    # Rotate +90 deg around Y -> basis_z = [+1, 0, 0] -> Side Profile (Edge)
    assert _pose_from_rotation(_rotation_matrix_xyz(0.0, math.pi / 2, 0.0)).facing_desc == "Side Profile (Edge)"
    # Rotate +90 deg around X -> basis_z = [0, -1, 0] -> Palm Facing Up
    assert _pose_from_rotation(_rotation_matrix_xyz(math.pi / 2, 0.0, 0.0)).facing_desc == "Palm Facing Up"
    # Rotate -90 deg around X -> basis_z = [0, +1, 0] -> Palm Facing Down
    assert _pose_from_rotation(_rotation_matrix_xyz(-math.pi / 2, 0.0, 0.0)).facing_desc == "Palm Facing Down"


def test_simulated_hand_pose_cycles_pinch_and_populates_ring_finger() -> None:
    """generate_simulated_hand_pose alternates pinched/open states and populates all 21 joints."""
    pinched = generate_simulated_hand_pose(t=1.0, width=1280, height=720)
    opened = generate_simulated_hand_pose(t=4.2, width=1280, height=720)

    assert isinstance(pinched, HandPoseProtocol)
    assert isinstance(opened, HandPoseProtocol)

    gap_pinched = float(np.linalg.norm(pinched.thumb_tip_3d - pinched.index_tip_3d))
    gap_opened = float(np.linalg.norm(opened.thumb_tip_3d - opened.index_tip_3d))
    assert np.isclose(gap_pinched, 0.018, atol=1e-5)
    assert np.isclose(gap_opened, 0.058, atol=1e-5)

    for joint_idx in (RING_MCP, RING_PIP, RING_DIP):
        assert np.linalg.norm(pinched.world_landmarks_3d[joint_idx]) > 0.05


# ---------------------------------------------------------------------------
# Raw MediaPipe Detector Tests (`src/tracking/detector.py`)
# ---------------------------------------------------------------------------

def test_raw_detector_zero_internal_smoothing() -> None:
    """RawHandDetector must pass through sudden landmark jumps with zero smoothing/lag."""
    norm_1 = np.full((21, 3), 0.1, dtype=np.float64)
    world_1 = np.full((21, 3), 0.01, dtype=np.float64)
    norm_2 = np.full((21, 3), 0.9, dtype=np.float64)
    world_2 = np.full((21, 3), 0.12, dtype=np.float64)

    fake_lm = _RecordingFakeLandmarker(
        [
            _make_fake_mp_result(norm_1, world_1, handedness="Right", score=0.91),
            _make_fake_mp_result(norm_2, world_2, handedness="Left", score=0.88),
        ]
    )
    detector = RawHandDetector(landmarker=fake_lm)
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    det1 = detector.detect_primary(frame, timestamp=0.0)
    det2 = detector.detect_primary(frame, timestamp=0.016)

    assert isinstance(det1, RawHandDetection)
    assert isinstance(det2, RawHandDetection)
    assert np.allclose(det1.landmarks_2d, norm_1, atol=0.0)
    assert np.allclose(det2.landmarks_2d, norm_2, atol=0.0)
    assert np.allclose(det2.landmarks_pixel[:, 0], 0.9 * 640.0, atol=0.0)
    assert np.allclose(det2.landmarks_pixel[:, 1], 0.9 * 480.0, atol=0.0)
    assert np.allclose(det2.world_landmarks_3d, world_2, atol=0.0)
    assert det2.handedness == "Left"
    assert np.isclose(det2.confidence, 0.88)


def test_raw_detector_enforces_strictly_monotonic_timestamps_explicit_and_perf_counter() -> None:
    """Both explicit timestamps and timestamp=None (perf_counter) stay strictly monotonic."""
    fake_lm = _RecordingFakeLandmarker([])
    detector = RawHandDetector(landmarker=fake_lm)
    frame = np.zeros((100, 100, 3), dtype=np.uint8)

    detector.detect(frame, timestamp=1.000)   # -> 1000 ms
    detector.detect(frame, timestamp=1.000)   # duplicate -> 1001 ms
    detector.detect(frame, timestamp=0.500)   # backwards -> 1002 ms
    detector.detect(frame, timestamp=2.000)   # jump forward -> 2000 ms
    assert fake_lm.recorded_timestamps_ms == [1000, 1001, 1002, 2000]

    # timestamp=None uses perf_counter() and stays strictly increasing even back-to-back
    fake_lm_auto = _RecordingFakeLandmarker([])
    det_auto = RawHandDetector(landmarker=fake_lm_auto)
    for _ in range(5):
        det_auto.detect(frame, timestamp=None)
    ts = fake_lm_auto.recorded_timestamps_ms
    assert len(ts) == 5
    assert all(ts[i] < ts[i + 1] for i in range(len(ts) - 1))


def test_raw_detector_validates_dtype_timestamp_and_inference_error() -> None:
    """Invalid frame dtype, non-finite timestamps, and inference failures must not corrupt state."""
    fake_lm = _RecordingFakeLandmarker([])
    detector = RawHandDetector(landmarker=fake_lm)
    valid_frame = np.zeros((64, 64, 3), dtype=np.uint8)

    # Reject non-uint8 frame
    with pytest.raises(ValueError, match="uint8"):
        detector.detect(np.zeros((64, 64, 3), dtype=np.float32), timestamp=0.0)

    # Reject non-finite timestamps without advancing _last_timestamp_ms
    detector.detect(valid_frame, timestamp=0.5)
    assert detector._last_timestamp_ms == 500
    for bad_ts in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="finite"):
            detector.detect(valid_frame, timestamp=bad_ts)
    assert detector._last_timestamp_ms == 500

    # If MediaPipe inference raises, _last_timestamp_ms must NOT advance
    failing_lm = _RecordingFakeLandmarker([], raise_on_detect=RuntimeError("boom"))
    failing_det = RawHandDetector(landmarker=failing_lm)
    with pytest.raises(RuntimeError, match="boom"):
        failing_det.detect(valid_frame, timestamp=1.0)
    assert failing_det._last_timestamp_ms == -1


def test_raw_detector_handles_partial_results_and_none_category_fields() -> None:
    """Handle missing world_landmarks, truncated landmarks, empty handedness, and None Category fields."""
    norm = np.full((21, 3), 0.5, dtype=np.float64)
    world = np.full((21, 3), 0.05, dtype=np.float64)

    res_none_cat = _make_fake_mp_result(norm, world, handedness=None, score=None)
    res_empty_handedness = SimpleNamespace(
        hand_landmarks=res_none_cat.hand_landmarks,
        hand_world_landmarks=res_none_cat.hand_world_landmarks,
        handedness=[],
    )
    res_missing_world = SimpleNamespace(
        hand_landmarks=res_none_cat.hand_landmarks,
        hand_world_landmarks=[],
        handedness=res_none_cat.handedness,
    )
    res_short_landmarks = SimpleNamespace(
        hand_landmarks=[res_none_cat.hand_landmarks[0][:10]],
        hand_world_landmarks=res_none_cat.hand_world_landmarks,
        handedness=res_none_cat.handedness,
    )

    fake_lm = _RecordingFakeLandmarker(
        [res_none_cat, res_empty_handedness, res_missing_world, res_short_landmarks]
    )
    detector = RawHandDetector(landmarker=fake_lm)
    frame = np.zeros((100, 100, 3), dtype=np.uint8)

    d1 = detector.detect_primary(frame, timestamp=0.1)
    assert d1 is not None
    assert d1.handedness == "Right"
    assert d1.confidence == 0.0

    d2 = detector.detect_primary(frame, timestamp=0.2)
    assert d2 is not None
    assert d2.handedness == "Right"
    assert d2.confidence == 0.0

    assert detector.detect(frame, timestamp=0.3) == []
    assert detector.detect(frame, timestamp=0.4) == []


def test_raw_detector_close_owned_vs_injected_and_context_manager(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """close() closes owned landmarkers, leaves injected ones alone, and blocks further detect()."""
    frame = np.zeros((64, 64, 3), dtype=np.uint8)

    # 1. Injected landmarker -> caller retains ownership
    injected_lm = _RecordingFakeLandmarker([])
    with RawHandDetector(landmarker=injected_lm) as det_injected:
        assert det_injected.detect(frame, timestamp=0.0) == []
    assert injected_lm.closed is False
    det_injected.close()  # idempotent
    with pytest.raises(RuntimeError, match="close"):
        det_injected.detect(frame, timestamp=0.1)

    # 2. Owned landmarker -> RawHandDetector.close() must call landmarker.close()
    import src.tracking.detector as detector_mod

    owned_lm = _RecordingFakeLandmarker([])
    monkeypatch.setattr(
        detector_mod.mp_vision.HandLandmarker,
        "create_from_options",
        lambda _opts: owned_lm,
    )
    with RawHandDetector() as det_owned:
        assert det_owned.detect(frame, timestamp=0.0) == []
    assert owned_lm.closed is True


def test_raw_detector_to_hand3d_pose_integration() -> None:
    """RawHandDetection fields plug directly into Hand3DPose in identical order."""
    sim = generate_simulated_hand_pose(t=1.0, width=640, height=480)
    fake_lm = _RecordingFakeLandmarker(
        [_make_fake_mp_result(sim.landmarks_2d, sim.world_landmarks_3d, handedness="Right", score=0.96)]
    )
    detector = RawHandDetector(landmarker=fake_lm)
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    det = detector.detect_primary(frame, timestamp=1.0)
    assert det is not None

    pose = Hand3DPose(
        det.handedness,
        det.confidence,
        det.landmarks_2d,
        det.landmarks_pixel,
        det.world_landmarks_3d,
    )
    assert isinstance(pose, HandPoseProtocol)
    assert np.allclose(pose.world_landmarks_3d, sim.world_landmarks_3d, atol=1e-12)
    assert np.allclose(pose.basis_z, sim.basis_z, atol=1e-12)


def test_raw_detector_real_model_smoke() -> None:
    """Smoke test loading models/hand_landmarker.task via model_asset_buffer."""
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    with RawHandDetector() as detector:
        detections = detector.detect(frame, timestamp=0.0)
        assert detections == []


# ---------------------------------------------------------------------------
# Vectorized 21-Landmark Kalman Filter Tests (`src/tracking/kalman_estimator.py`)
# ---------------------------------------------------------------------------

def test_kalman_config_validation() -> None:
    """KalmanConfig must reject non-finite, negative, bool/float-for-int, or contradictory params."""
    cfg = KalmanConfig()
    assert cfg.max_coast_frames == 5
    assert cfg.max_consecutive_gated == 2

    with pytest.raises(ValueError, match="finite"):
        KalmanConfig(process_noise_2d=float("nan"))
    with pytest.raises(ValueError, match="finite"):
        KalmanConfig(process_noise_2d=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="measurement_noise"):
        KalmanConfig(measurement_noise_2d=0.0)
    with pytest.raises(ValueError, match="measurement_noise"):
        KalmanConfig(measurement_noise_3d=-1e-5)
    with pytest.raises(ValueError, match="process_noise"):
        KalmanConfig(process_noise_2d=-1.0)
    with pytest.raises(ValueError, match="min_dt"):
        KalmanConfig(min_dt=0.2, max_dt=0.1)
    with pytest.raises(ValueError, match="coast_velocity_damping"):
        KalmanConfig(coast_velocity_damping=1.5)
    with pytest.raises(ValueError, match="max_coast_frames"):
        KalmanConfig(max_coast_frames=-1)
    with pytest.raises(ValueError, match="gate_min_jump_px"):
        KalmanConfig(gate_min_jump_px=200.0, gate_euclidean_px=160.0)
    with pytest.raises(ValueError, match="gate_min_jump_3d_m"):
        KalmanConfig(gate_min_jump_3d_m=0.20, gate_euclidean_3d_m=0.12)
    with pytest.raises(ValueError, match="max_consecutive_gated"):
        KalmanConfig(max_consecutive_gated=0)

    # Reject NaN / float / bool in integer fields (Bug #5 regression)
    for bad_int in (float("nan"), 2.5, True, False):
        with pytest.raises(ValueError, match="max_coast_frames"):
            KalmanConfig(max_coast_frames=bad_int)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="max_consecutive_gated"):
            KalmanConfig(max_consecutive_gated=bad_int)  # type: ignore[arg-type]

    # Reject empty or out-of-range gate_landmark_indices
    with pytest.raises(ValueError, match="gate_landmark_indices"):
        KalmanConfig(gate_landmark_indices=())
    with pytest.raises(ValueError, match="gate_landmark_indices"):
        KalmanConfig(gate_landmark_indices=(0, 21))


def test_kalman_batched_matches_21_independent_scalar_filters() -> None:
    """Verify batched (21, 4) & (21, 6) math matches 21 independent per-landmark filters to 1e-10."""
    cfg = KalmanConfig()
    est = KalmanLandmarkEstimator(cfg)
    rng = np.random.default_rng(2026)
    dt = 1.0 / 60.0

    # Distinct initial positions & distinct velocities for every single landmark 0..20
    p0_2d = rng.uniform(100.0, 900.0, size=(21, 2))
    v_2d = rng.uniform(-250.0, 250.0, size=(21, 2))
    p0_3d = rng.uniform(-0.15, 0.15, size=(21, 3))
    v_3d = rng.uniform(-0.2, 0.2, size=(21, 3))

    # Build independent reference states & covariances
    ref_x2 = [np.array([p0_2d[i, 0], p0_2d[i, 1], 0.0, 0.0]) for i in range(21)]
    ref_P2 = [np.diag([cfg.init_pos_var_2d, cfg.init_pos_var_2d, cfg.init_vel_var_2d, cfg.init_vel_var_2d]) for _ in range(21)]
    ref_x3 = [np.array([p0_3d[i, 0], p0_3d[i, 1], p0_3d[i, 2], 0.0, 0.0, 0.0]) for i in range(21)]
    ref_P3 = [np.diag([cfg.init_pos_var_3d] * 3 + [cfg.init_vel_var_3d] * 3) for _ in range(21)]

    H2 = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=np.float64)
    H3 = np.hstack([np.eye(3), np.zeros((3, 3))])
    R2 = np.eye(2) * cfg.measurement_noise_2d
    R3 = np.eye(3) * cfg.measurement_noise_3d
    F2 = np.array([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.float64)
    F3 = np.block([[np.eye(3), dt * np.eye(3)], [np.zeros((3, 3)), np.eye(3)]])
    q_pp2, q_pv2, q_vv2 = (dt**3 / 3) * cfg.process_noise_2d, (0.5 * dt**2) * cfg.process_noise_2d, dt * cfg.process_noise_2d
    Q2 = np.array([[q_pp2, 0, q_pv2, 0], [0, q_pp2, 0, q_pv2], [q_pv2, 0, q_vv2, 0], [0, q_pv2, 0, q_vv2]])
    q_pp3, q_pv3, q_vv3 = (dt**3 / 3) * cfg.process_noise_3d, (0.5 * dt**2) * cfg.process_noise_3d, dt * cfg.process_noise_3d
    Q3 = np.block([[q_pp3 * np.eye(3), q_pv3 * np.eye(3)], [q_pv3 * np.eye(3), q_vv3 * np.eye(3)]])

    est.update(p0_2d, p0_3d, dt)

    for k in range(1, 20):
        t = k * dt
        z2 = p0_2d + v_2d * t + rng.normal(0.0, 2.0, size=(21, 2))
        z3 = p0_3d + v_3d * t + rng.normal(0.0, 0.002, size=(21, 3))
        out = est.update(z2, z3, dt)
        assert out.status == TrackingStatus.MEASURED

        for i in range(21):
            xp2 = F2 @ ref_x2[i]
            Pp2 = F2 @ ref_P2[i] @ F2.T + Q2
            S2 = H2 @ Pp2 @ H2.T + R2
            K2 = Pp2 @ H2.T @ np.linalg.inv(S2)
            ref_x2[i] = xp2 + K2 @ (z2[i] - H2 @ xp2)
            IKH2 = np.eye(4) - K2 @ H2
            ref_P2[i] = IKH2 @ Pp2 @ IKH2.T + K2 @ R2 @ K2.T

            xp3 = F3 @ ref_x3[i]
            Pp3 = F3 @ ref_P3[i] @ F3.T + Q3
            S3 = H3 @ Pp3 @ H3.T + R3
            K3 = Pp3 @ H3.T @ np.linalg.inv(S3)
            ref_x3[i] = xp3 + K3 @ (z3[i] - H3 @ xp3)
            IKH3 = np.eye(6) - K3 @ H3
            ref_P3[i] = IKH3 @ Pp3 @ IKH3.T + K3 @ R3 @ K3.T

    assert np.allclose(est.state_2d, np.stack(ref_x2), atol=1e-10)
    assert np.allclose(est.covariance_2d, np.stack(ref_P2), atol=1e-10)
    assert np.allclose(est.state_3d, np.stack(ref_x3), atol=1e-10)
    assert np.allclose(est.covariance_3d, np.stack(ref_P3), atol=1e-10)


def test_kalman_constant_velocity_rmse_reduction_2d_and_3d() -> None:
    """Kalman filter must lower 2D & 3D RMSE vs raw noisy measurements and learn true velocity."""
    est = KalmanLandmarkEstimator()
    rng = np.random.default_rng(123)
    dt = 1.0 / 60.0
    vx_true, vy_true = 300.0, -180.0
    vx3_true, vy3_true, vz3_true = 0.24, -0.12, 0.06

    raw_err_2d, kal_err_2d = [], []
    raw_err_3d, kal_err_3d = [], []
    learned_vels_2d = []

    for k in range(120):
        t = k * dt
        true_2d = np.tile([200.0 + vx_true * t, 400.0 + vy_true * t], (21, 1))
        true_3d = np.tile([0.0 + vx3_true * t, 0.1 + vy3_true * t, -0.05 + vz3_true * t], (21, 1))

        noisy_2d = true_2d + rng.normal(0.0, 4.0, size=(21, 2))
        noisy_3d = true_3d + rng.normal(0.0, 0.004, size=(21, 3))

        out = est.update(noisy_2d, noisy_3d, dt)
        assert isinstance(out, KalmanEstimate)
        assert out.status == TrackingStatus.MEASURED
        assert out.landmarks_pixel is not None
        assert out.world_landmarks_3d is not None

        if k >= 20:
            raw_err_2d.append(np.linalg.norm(noisy_2d[INDEX_TIP] - true_2d[INDEX_TIP]))
            kal_err_2d.append(np.linalg.norm(out.landmarks_pixel[INDEX_TIP] - true_2d[INDEX_TIP]))
            raw_err_3d.append(np.linalg.norm(noisy_3d[INDEX_TIP] - true_3d[INDEX_TIP]))
            kal_err_3d.append(np.linalg.norm(out.world_landmarks_3d[INDEX_TIP] - true_3d[INDEX_TIP]))
            learned_vels_2d.append(est.state_2d[INDEX_TIP, 2:])

    rmse_raw_2d = float(np.sqrt(np.mean(np.square(raw_err_2d))))
    rmse_kal_2d = float(np.sqrt(np.mean(np.square(kal_err_2d))))
    rmse_raw_3d = float(np.sqrt(np.mean(np.square(raw_err_3d))))
    rmse_kal_3d = float(np.sqrt(np.mean(np.square(kal_err_3d))))

    assert rmse_kal_2d < rmse_raw_2d * 0.75
    assert rmse_kal_3d < rmse_raw_3d * 0.75

    # Mean learned 2D velocity on noisy trajectory must be unbiased
    mean_vel_2d = np.mean(learned_vels_2d, axis=0)
    assert np.isclose(mean_vel_2d[0], vx_true, atol=15.0)
    assert np.isclose(mean_vel_2d[1], vy_true, atol=15.0)

    # Zero-noise constant velocity must converge almost identically to true velocity
    est_clean = KalmanLandmarkEstimator()
    for k in range(60):
        t = k * dt
        z2 = np.tile([200.0 + vx_true * t, 400.0 + vy_true * t], (21, 1))
        z3 = np.tile([vx3_true * t, 0.1 + vy3_true * t, -0.05 + vz3_true * t], (21, 1))
        est_clean.update(z2, z3, dt)
    assert np.allclose(est_clean.state_2d[INDEX_TIP, 2:], [vx_true, vy_true], atol=1.0)


def test_kalman_explicit_predict_and_correct_stages_and_dt_clamping() -> None:
    """Explicit predict() -> correct() exposes distinct prior/posterior cursors and clamps dt."""
    est = KalmanLandmarkEstimator()
    dt = 1.0 / 60.0

    # Seed & establish steady velocity along +X (600 px/s -> 10 px/frame)
    for k in range(30):
        z2 = np.tile([100.0 + 10.0 * k, 200.0], (21, 1))
        z3 = np.tile([0.005 * k, 0.05, 0.0], (21, 1))
        est.update(z2, z3, dt)

    pos_before = est.state_2d[INDEX_TIP, :2].copy()
    vel_before = est.state_2d[INDEX_TIP, 2:].copy()

    # Chained explicit predict() calls advance state linearly by dt each call
    pred1_2d, _ = est.predict(dt)
    assert pred1_2d.shape == (21, 4)
    assert np.allclose(pred1_2d[INDEX_TIP, :2], pos_before + vel_before * dt, atol=1e-9)

    pred2_2d, _ = est.predict(dt)
    assert np.allclose(pred2_2d[INDEX_TIP, :2], pos_before + 2.0 * vel_before * dt, atol=1e-9)
    assert est.predicted_cursor_xy is not None

    # Correct with slightly offset measurement -> posterior lies between prior and measurement
    z_next_2d = pred2_2d[:, :2] + np.array([12.0, -8.0])
    z_next_3d = est.state_3d[:, :3] + np.array([0.005, 0.0, 0.0])
    out = est.correct(z_next_2d, z_next_3d)
    assert out.status == TrackingStatus.MEASURED
    assert out.predicted_cursor_xy is not None
    assert out.corrected_cursor_xy is not None
    assert out.measured_cursor_xy is not None
    assert out.predicted_cursor_xy[0] < out.corrected_cursor_xy[0] < out.measured_cursor_xy[0]

    # Huge dt (5.0 s) is safely clamped to config.max_dt (0.1 s)
    pos_now = est.state_2d[INDEX_TIP, :2].copy()
    vel_now = est.state_2d[INDEX_TIP, 2:].copy()
    clamped_pred, _ = est.predict(5.0)
    assert np.allclose(clamped_pred[INDEX_TIP, :2], pos_now + vel_now * est.config.max_dt, atol=1e-9)


def test_kalman_single_frame_spike_triggers_gated_without_cursor_jump() -> None:
    """Single-frame 2D Euclidean, 2D Mahalanobis, and 3D spikes trigger GATED without jumping."""
    est = KalmanLandmarkEstimator()
    dt = 1.0 / 60.0
    base_2d = np.tile([400.0, 300.0], (21, 1))
    base_3d = np.tile([0.05, 0.08, -0.02], (21, 1))

    # Converge covariance on stationary hand
    for _ in range(30):
        out = est.update(base_2d, base_3d, dt)
        assert out.status == TrackingStatus.MEASURED

    steady_cursor = out.corrected_cursor_xy
    assert steady_cursor is not None

    # 1. Massive 2D Euclidean spike on INDEX_TIP
    spike_euclid = base_2d.copy()
    spike_euclid[INDEX_TIP] += [280.0, -220.0]
    res_euclid = est.update(spike_euclid, base_3d, dt)
    assert res_euclid.status == TrackingStatus.GATED
    assert res_euclid.corrected_cursor_xy == res_euclid.predicted_cursor_xy
    assert np.hypot(
        res_euclid.corrected_cursor_xy[0] - steady_cursor[0],
        res_euclid.corrected_cursor_xy[1] - steady_cursor[1],
    ) < 1.0

    # Recovery on next normal frame
    rec1 = est.update(base_2d, base_3d, dt)
    assert rec1.status == TrackingStatus.MEASURED

    # 2. Medium 2D spike (80 px < 160 px Euclidean, > 70 px floor & Mahalanobis > 10)
    spike_mahal = base_2d.copy()
    spike_mahal[THUMB_TIP] += [80.0, 0.0]
    res_mahal = est.update(spike_mahal, base_3d, dt)
    assert res_mahal.status == TrackingStatus.GATED
    assert res_mahal.mahalanobis_2d > est.config.gate_mahalanobis
    assert est.update(base_2d, base_3d, dt).status == TrackingStatus.MEASURED

    # 3. MIDDLE_TIP (Instant Eraser finger) spike must also trigger GATED
    spike_mid = base_2d.copy()
    spike_mid[MIDDLE_TIP] += [200.0, 0.0]
    res_mid = est.update(spike_mid, base_3d, dt)
    assert res_mid.status == TrackingStatus.GATED
    assert est.update(base_2d, base_3d, dt).status == TrackingStatus.MEASURED

    # 4. Medium 3D Mahalanobis spike (0.07 m < 0.12 m Euclidean, > 0.045 m floor & Mahalanobis > 10)
    spike_3d_mahal = base_3d.copy()
    spike_3d_mahal[INDEX_TIP] += [0.0, 0.0, 0.07]
    res_3d_mahal = est.update(base_2d, spike_3d_mahal, dt)
    assert res_3d_mahal.status == TrackingStatus.GATED
    assert res_3d_mahal.mahalanobis_3d > est.config.gate_mahalanobis_3d
    assert est.update(base_2d, base_3d, dt).status == TrackingStatus.MEASURED

    # 5. Hard 3D Euclidean spike (+0.25 m on INDEX_TIP while 2D is unchanged)
    spike_3d = base_3d.copy()
    spike_3d[INDEX_TIP] += [0.0, 0.0, 0.25]
    res_3d = est.update(base_2d, spike_3d, dt)
    assert res_3d.status == TrackingStatus.GATED
    assert res_3d.innovation_3d_m > est.config.gate_euclidean_3d_m


def test_kalman_fast_entry_and_sharp_180_corner_no_sawtooth_lockup() -> None:
    """Bug #1 regression: fast 1500 px/s entry (30 FPS) & 180-deg corners (30/60 FPS) never lock up."""
    # 1. Fast hand entry at 30 FPS (1500 px/s = 50 px/frame)
    est_fast = KalmanLandmarkEstimator()
    dt30 = 1.0 / 30.0
    statuses_fast = []
    for k in range(25):
        z2 = np.tile([100.0 + 1500.0 * k * dt30, 300.0], (21, 1))
        z3 = np.tile([0.0 + 0.5 * k * dt30, 0.05, 0.0], (21, 1))
        statuses_fast.append(est_fast.update(z2, z3, dt30).status)
    assert all(s == TrackingStatus.MEASURED for s in statuses_fast)
    assert np.isclose(est_fast.state_2d[INDEX_TIP, 2], 1500.0, atol=15.0)

    # 2. Sharp 180-deg zigzag reversal at 1000 px/s on both 60 FPS and 30 FPS
    for fps in (60.0, 30.0):
        est_corner = KalmanLandmarkEstimator()
        dt = 1.0 / fps
        n_leg = 25
        xs = [100.0 + 1000.0 * k * dt for k in range(n_leg)]
        peak_x = xs[-1]
        xs += [peak_x - 1000.0 * (k + 1) * dt for k in range(n_leg)]
        z3 = np.tile([0.05, 0.05, 0.0], (21, 1))

        statuses = []
        after_corner_xs = []
        for idx, x in enumerate(xs):
            out = est_corner.update(np.tile([x, 300.0], (21, 1)), z3, dt)
            statuses.append(out.status)
            if idx >= n_leg and out.landmarks_pixel is not None:
                after_corner_xs.append(float(out.landmarks_pixel[INDEX_TIP, 0]))

        assert all(s == TrackingStatus.MEASURED for s in statuses), f"False GATED at {fps} FPS"
        assert max(after_corner_xs) - peak_x < 10.0


def test_kalman_no_gated_coasting_mutual_reset_livelock() -> None:
    """Bug #2 regression: alternating [spike, None, ...] and [None x 5, spike] must transition to LOST."""
    dt = 1.0 / 60.0
    base_2d = np.tile([400.0, 300.0], (21, 1))
    base_3d = np.tile([0.05, 0.05, 0.0], (21, 1))
    spike_2d = base_2d.copy()
    spike_2d[INDEX_TIP] += [300.0, -250.0]

    # Case A: alternating [spike, None, spike, None, spike, None] must reach LOST on frame 6
    est_alt = KalmanLandmarkEstimator()
    for _ in range(15):
        est_alt.update(base_2d, base_3d, dt)

    seq_statuses = []
    for k in range(6):
        if k % 2 == 0:
            seq_statuses.append(est_alt.update(spike_2d, base_3d, dt).status)
        else:
            seq_statuses.append(est_alt.update(None, None, dt).status)
    assert seq_statuses == [
        TrackingStatus.GATED,
        TrackingStatus.COASTING,
        TrackingStatus.GATED,
        TrackingStatus.COASTING,
        TrackingStatus.GATED,
        TrackingStatus.LOST,
    ]
    assert not est_alt.is_initialized

    # Case B: alternating [None, spike, None, spike, None, spike] must also reach LOST on frame 6
    est_alt2 = KalmanLandmarkEstimator()
    for _ in range(15):
        est_alt2.update(base_2d, base_3d, dt)

    seq_statuses_2 = []
    for k in range(6):
        if k % 2 == 0:
            seq_statuses_2.append(est_alt2.update(None, None, dt).status)
        else:
            seq_statuses_2.append(est_alt2.update(spike_2d, base_3d, dt).status)
    assert seq_statuses_2 == [
        TrackingStatus.COASTING,
        TrackingStatus.GATED,
        TrackingStatus.COASTING,
        TrackingStatus.GATED,
        TrackingStatus.COASTING,
        TrackingStatus.LOST,
    ]
    assert not est_alt2.is_initialized

    # Case C: 5 missing frames + 1 ghost spike must NOT reset coasting budget
    est_ghost = KalmanLandmarkEstimator()
    for _ in range(15):
        est_ghost.update(base_2d, base_3d, dt)
    for _ in range(5):
        assert est_ghost.update(None, None, dt).status == TrackingStatus.COASTING
    assert est_ghost.update(spike_2d, base_3d, dt).status == TrackingStatus.LOST
    assert not est_ghost.is_initialized


def test_kalman_non_tip_overflow_never_poisons_state_with_nan() -> None:
    """Bug #4 regression: extreme finite coordinates on non-tip or tip landmarks never inject NaN/inf."""
    dt = 1.0 / 60.0
    est = KalmanLandmarkEstimator()
    z2_init = np.tile([400.0, 300.0], (21, 1))
    z3_init = np.tile([0.05, 0.05, 0.0], (21, 1))
    z2_init[WRIST] = [1e308, 0.0]
    est.update(z2_init, z3_init, dt)

    # Opposite extreme on WRIST causes y_2d[WRIST] = -1e308 - 1e308 -> -inf
    z2_flip = z2_init.copy()
    z2_flip[WRIST] = [-1e308, 0.0]
    out_wrist = est.update(z2_flip, z3_init, dt)
    assert out_wrist.status == TrackingStatus.GATED
    assert np.isfinite(est.state_2d).all()
    assert np.isfinite(est.state_3d).all()
    assert math.isfinite(out_wrist.innovation_px)
    assert math.isfinite(out_wrist.mahalanobis_2d)

    # 1e200 spike on tip landmark produces finite telemetry without RuntimeWarning
    est_tip = KalmanLandmarkEstimator()
    est_tip.update(np.tile([400.0, 300.0], (21, 1)), z3_init, dt)
    z2_huge = np.tile([400.0, 300.0], (21, 1))
    z2_huge[INDEX_TIP] = [1e200, 1e200]
    out_huge = est_tip.update(z2_huge, z3_init, dt)
    assert out_huge.status == TrackingStatus.GATED
    assert np.isfinite(est_tip.state_2d).all()
    assert math.isfinite(out_huge.innovation_px)
    assert math.isfinite(out_huge.mahalanobis_2d)


def test_kalman_extreme_float_overflow_guards() -> None:
    """Extreme 1e308 regressions: _safe_norm_3d(inf), x_pred/P_pred overflow, no eternal GATED."""
    from src.tracking.kalman_estimator import _safe_norm_3d

    # 1. _safe_norm_3d returns +inf (not NaN) for inf inputs with zero RuntimeWarning
    norms = _safe_norm_3d(
        np.array(
            [
                [np.inf, 0.0, 0.0],
                [1e200, 1e200, 1e200],
                [0.0, 0.0, 0.0],
            ],
            dtype=np.float64,
        )
    )
    assert np.isinf(norms[0]) and norms[0] > 0.0
    assert np.isclose(norms[1], math.sqrt(3.0) * 1e200)
    assert norms[2] == 0.0

    z3_ok = np.tile([0.05, 0.05, 0.0], (21, 1))
    z2_norm = np.tile([400.0, 300.0], (21, 1))

    # 2a. x_pred overflow in _predict_internal resets to LOST instead of committing inf
    est_xpred = KalmanLandmarkEstimator()
    z2_a = z2_norm.copy()
    z2_a[WRIST] = [1.75e308, 0.0]
    z2_b = z2_norm.copy()
    z2_b[WRIST] = [1.78e308, 0.0]
    assert est_xpred.update(z2_a, z3_ok, 0.1).status == TrackingStatus.MEASURED
    assert est_xpred.update(z2_b, z3_ok, 0.1).status == TrackingStatus.MEASURED
    out_ov = est_xpred.update(z2_b, z3_ok, 0.1)
    assert out_ov.status == TrackingStatus.LOST
    assert not est_xpred.is_initialized
    assert np.isfinite(est_xpred.state_2d).all()
    assert np.isfinite(est_xpred.covariance_2d).all()

    # 2b. P_pred overflow from extreme init_pos_var_2d resets cleanly on update & coast
    est_ppred = KalmanLandmarkEstimator(KalmanConfig(init_pos_var_2d=1e308))
    assert est_ppred.update(z2_norm, z3_ok, 1.0 / 60.0).status == TrackingStatus.MEASURED
    assert est_ppred.update(z2_norm, z3_ok, 1.0 / 60.0).status == TrackingStatus.LOST
    assert not est_ppred.is_initialized
    assert np.isfinite(est_ppred.covariance_2d).all()

    est_ppred_coast = KalmanLandmarkEstimator(KalmanConfig(init_pos_var_2d=1e308))
    assert est_ppred_coast.update(z2_norm, z3_ok, 1.0 / 60.0).status == TrackingStatus.MEASURED
    assert est_ppred_coast.update(None, None, 1.0 / 60.0).status == TrackingStatus.LOST
    assert not est_ppred_coast.is_initialized
    assert np.isfinite(est_ppred_coast.covariance_2d).all()

    # 3a. Final numerical guard recovers cleanly (re-acquires) when normal frames follow 1e308 state
    dt = 1.0 / 60.0
    est_recover = KalmanLandmarkEstimator()
    z2_huge_wrist = z2_norm.copy()
    z2_huge_wrist[WRIST] = [1e308, 0.0]
    assert est_recover.update(z2_huge_wrist, z3_ok, dt).status == TrackingStatus.MEASURED
    statuses_recover = [est_recover.update(z2_norm, z3_ok, dt).status for _ in range(4)]
    assert statuses_recover == [
        TrackingStatus.GATED,
        TrackingStatus.GATED,
        TrackingStatus.MEASURED,
        TrackingStatus.MEASURED,
    ]
    assert np.allclose(est_recover.state_2d[WRIST, :2], [400.0, 300.0])

    # 3b. Repeated residual overflow with _coast_frames == 0 transitions to LOST on frame 6
    est_rep_ov = KalmanLandmarkEstimator()
    z2_neg_wrist = z2_norm.copy()
    z2_neg_wrist[WRIST] = [-1e308, 0.0]
    assert est_rep_ov.update(z2_huge_wrist, z3_ok, dt).status == TrackingStatus.MEASURED
    statuses_ov = [est_rep_ov.update(z2_neg_wrist, z3_ok, dt).status for _ in range(6)]
    assert statuses_ov == [
        TrackingStatus.GATED,
        TrackingStatus.GATED,
        TrackingStatus.GATED,
        TrackingStatus.GATED,
        TrackingStatus.GATED,
        TrackingStatus.LOST,
    ]
    assert not est_rep_ov.is_initialized
    assert np.isfinite(est_rep_ov.state_2d).all()


def test_kalman_adversarial_edge_cases() -> None:
    """Adversarial checks: max_coast=0, Q=0, dt<=0, stale predict, direct correct, invalid damping."""
    dt = 1.0 / 60.0
    z2 = np.tile([300.0, 250.0], (21, 1))
    z3 = np.tile([0.05, 0.05, 0.0], (21, 1))

    # 1. max_coast_frames=0 transitions immediately to LOST on None, while still gating spikes
    est_zero_coast = KalmanLandmarkEstimator(KalmanConfig(max_coast_frames=0))
    assert est_zero_coast.update(z2, z3, dt).status == TrackingStatus.MEASURED
    spike = z2.copy()
    spike[INDEX_TIP] += [250.0, 0.0]
    assert est_zero_coast.update(spike, z3, dt).status == TrackingStatus.GATED
    assert est_zero_coast.update(None, None, dt).status == TrackingStatus.LOST
    assert not est_zero_coast.is_initialized

    # 2. Direct correct() on uninitialized estimator initializes cleanly
    est_direct = KalmanLandmarkEstimator()
    first_out = est_direct.correct(z2, z3)
    assert first_out.status == TrackingStatus.MEASURED
    assert est_direct.is_initialized
    assert first_out.corrected_cursor_xy == (300.0, 250.0)

    # 3. predict() rejects out-of-range / NaN / bool velocity_damping
    for bad_damping in (0.0, -0.1, 1.5, float("nan"), True):
        with pytest.raises(ValueError, match="velocity_damping"):
            est_direct.predict(dt, velocity_damping=bad_damping)  # type: ignore[arg-type]

    # 4. Zero process noise (Q=0) remains numerically stable and PSD
    est_zero_q = KalmanLandmarkEstimator(KalmanConfig(process_noise_2d=0.0, process_noise_3d=0.0))
    for _ in range(50):
        assert est_zero_q.update(z2, z3, dt).status == TrackingStatus.MEASURED
    assert float(np.min(np.linalg.eigvalsh(est_zero_q.covariance_2d))) > 0.0
    assert float(np.min(np.linalg.eigvalsh(est_zero_q.covariance_3d))) > 0.0

    # 5. Zero/negative dt safely clamped to min_dt
    est_dt = KalmanLandmarkEstimator()
    for k in range(15):
        est_dt.update(np.tile([100.0 + 10.0 * k, 200.0], (21, 1)), z3, dt)
    p0 = est_dt.state_2d[INDEX_TIP, :2].copy()
    v0 = est_dt.state_2d[INDEX_TIP, 2:].copy()
    pred_zero_dt, _ = est_dt.predict(-0.5)
    assert np.allclose(pred_zero_dt[INDEX_TIP, :2], p0 + v0 * est_dt.config.min_dt, atol=1e-9)

    # 6. Stale explicit predict() before update(None, None, dt) must NOT double-predict
    est_mix = KalmanLandmarkEstimator()
    for k in range(20):
        est_mix.update(np.tile([100.0 + 10.0 * k, 200.0], (21, 1)), z3, dt)
    pos_committed = est_mix.state_2d[INDEX_TIP, :2].copy()
    vel_committed = est_mix.state_2d[INDEX_TIP, 2:].copy()
    est_mix.predict(dt)  # stale explicit predict
    coast_out = est_mix.update(None, None, dt)
    assert coast_out.status == TrackingStatus.COASTING
    assert coast_out.landmarks_pixel is not None
    assert np.allclose(coast_out.landmarks_pixel[INDEX_TIP], pos_committed + vel_committed * dt, atol=1e-9)


def test_kalman_consecutive_gated_reacquires_persistent_relocation() -> None:
    """Bug #3 regression: max_consecutive_gated=k gates exactly k frames, then frame k+1 re-acquires."""
    dt = 1.0 / 60.0
    old_2d = np.tile([200.0, 200.0], (21, 1))
    old_3d = np.tile([0.0, 0.05, 0.0], (21, 1))
    new_2d = np.tile([900.0, 500.0], (21, 1))
    new_3d = np.tile([0.10, 0.05, 0.0], (21, 1))

    # Case A: max_consecutive_gated=1 must gate frame 1 without jumping, re-acquire on frame 2
    est1 = KalmanLandmarkEstimator(config=KalmanConfig(max_consecutive_gated=1))
    for _ in range(15):
        est1.update(old_2d, old_3d, dt)
    g1 = est1.update(new_2d, new_3d, dt)
    assert g1.status == TrackingStatus.GATED
    assert g1.corrected_cursor_xy is not None and g1.corrected_cursor_xy[0] < 210.0
    r1 = est1.update(new_2d, new_3d, dt)
    assert r1.status == TrackingStatus.MEASURED
    assert r1.corrected_cursor_xy == (900.0, 500.0)

    # Case B: default max_consecutive_gated=2 gates frames 1 & 2, re-acquires on frame 3
    est2 = KalmanLandmarkEstimator()
    for _ in range(15):
        est2.update(old_2d, old_3d, dt)
    assert est2.update(new_2d, new_3d, dt).status == TrackingStatus.GATED
    assert est2.update(new_2d, new_3d, dt).status == TrackingStatus.GATED
    reacq = est2.update(new_2d, new_3d, dt)
    assert reacq.status == TrackingStatus.MEASURED
    assert reacq.corrected_cursor_xy == (900.0, 500.0)


def test_kalman_coasting_five_frames_and_lost_on_sixth() -> None:
    """Frames 1-5 without detections report COASTING with damped velocity; frame 6 resets to LOST."""
    est = KalmanLandmarkEstimator()
    dt = 1.0 / 60.0

    # Before first detection -> LOST immediately
    init_lost = est.update(None, None, dt)
    assert init_lost.status == TrackingStatus.LOST
    assert init_lost.landmarks_pixel is None
    assert not est.is_initialized

    # Establish motion along +X
    for k in range(25):
        z2 = np.tile([150.0 + 12.0 * k, 300.0], (21, 1))
        z3 = np.tile([0.004 * k, 0.05, 0.0], (21, 1))
        est.update(z2, z3, dt)

    prev_vx = abs(float(est.state_2d[INDEX_TIP, 2]))
    prev_x = float(est.state_2d[INDEX_TIP, 0])
    prev_pvv = float(est.covariance_2d[INDEX_TIP, 2, 2])
    assert prev_vx > 100.0

    # Missing frames 1..5 -> COASTING with damped velocity & strictly growing covariance (Bug #7)
    for expected_coast in range(1, 6):
        c = est.update(None, None, dt)
        assert c.status == TrackingStatus.COASTING
        assert c.coast_frames == expected_coast
        assert c.measured_cursor_xy is None
        assert c.predicted_cursor_xy is not None
        assert c.corrected_cursor_xy == c.predicted_cursor_xy
        curr_x = float(est.state_2d[INDEX_TIP, 0])
        curr_vx = abs(float(est.state_2d[INDEX_TIP, 2]))
        curr_pvv = float(est.covariance_2d[INDEX_TIP, 2, 2])
        assert curr_x > prev_x
        assert curr_vx < prev_vx
        assert curr_pvv > prev_pvv
        prev_x, prev_vx, prev_pvv = curr_x, curr_vx, curr_pvv

    # Missing frame 6 -> cleanly reset and report LOST
    lost = est.update(None, None, dt)
    assert lost.status == TrackingStatus.LOST
    assert lost.landmarks_pixel is None
    assert lost.world_landmarks_3d is None
    assert lost.predicted_cursor_xy is None
    assert lost.corrected_cursor_xy is None
    assert lost.coast_frames == 0
    assert not est.is_initialized

    # Short occlusion recovery (3 missing frames -> resumes MEASURED on frame 4)
    z2 = np.tile([400.0, 300.0], (21, 1))
    z3 = np.tile([0.05, 0.05, 0.0], (21, 1))
    est.update(z2, z3, dt)
    for _ in range(3):
        assert est.update(None, None, dt).status == TrackingStatus.COASTING
    resumed = est.update(z2, z3, dt)
    assert resumed.status == TrackingStatus.MEASURED
    assert resumed.coast_frames == 0


def test_kalman_covariance_symmetry_positive_definite_and_defensive_copies() -> None:
    """Covariance tensors stay symmetric positive-definite and isolated from caller mutation."""
    est = KalmanLandmarkEstimator()
    rng = np.random.default_rng(7)
    dt = 1.0 / 60.0

    for k in range(150):
        if k in (40, 41, 42):
            est.update(None, None, dt)  # COASTING
            continue
        z2 = np.tile([320.0 + 2.0 * k, 240.0 + 1.5 * k], (21, 1)) + rng.normal(0.0, 3.0, (21, 2))
        z3 = np.tile([0.001 * k, 0.05, 0.0], (21, 1)) + rng.normal(0.0, 0.003, (21, 3))
        if k == 80:
            z2[INDEX_TIP] += [300.0, 300.0]  # GATED
        out = est.update(z2, z3, dt)

        # Mutate returned and input arrays in-place to prove defensive copies
        z2[:] = -999.0
        z3[:] = -999.0
        if out.landmarks_pixel is not None:
            out.landmarks_pixel[:] = -999.0

    P2 = est.covariance_2d
    P3 = est.covariance_3d
    assert P2.shape == (21, 4, 4)
    assert P3.shape == (21, 6, 6)
    assert np.allclose(P2, P2.swapaxes(-1, -2), atol=1e-10)
    assert np.allclose(P3, P3.swapaxes(-1, -2), atol=1e-12)
    assert float(np.min(np.linalg.eigvalsh(P2))) > 0.0
    assert float(np.min(np.linalg.eigvalsh(P3))) > 0.0
    assert np.all(est.state_2d[:, :2] > 0.0)


def test_kalman_input_validation_and_error_atomicity() -> None:
    """Invalid inputs fail fast without mutating existing filter state."""
    est = KalmanLandmarkEstimator()
    z2 = np.full((21, 2), 300.0, dtype=np.float64)
    z3 = np.full((21, 3), 0.05, dtype=np.float64)

    with pytest.raises(RuntimeError, match="initialized"):
        est.predict(1.0 / 60.0)

    est.update(z2, z3, 1.0 / 60.0)
    saved_state = est.state_2d

    # Mismatched None
    with pytest.raises(ValueError, match="both"):
        est.update(z2, None, 1.0 / 60.0)

    # Non-finite dt
    with pytest.raises(ValueError, match="dt"):
        est.update(z2, z3, float("nan"))

    # NaN in measurement must not advance state via predict()
    bad_z2 = z2.copy()
    bad_z2[0, 0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        est.update(bad_z2, z3, 1.0 / 60.0)
    assert np.allclose(est.state_2d, saved_state, atol=0.0)

    # Invalid shape
    with pytest.raises(ValueError, match="shape"):
        est.update(np.zeros((20, 2)), z3, 1.0 / 60.0)
    assert np.allclose(est.state_2d, saved_state, atol=0.0)


def test_kalman_vectorized_latency_below_half_millisecond() -> None:
    """Vectorized 21-landmark 2D+3D update must run in < 0.5 ms/frame."""
    est = KalmanLandmarkEstimator()
    dt = 1.0 / 60.0
    z2 = np.full((21, 2), 400.0, dtype=np.float64)
    z3 = np.full((21, 3), 0.05, dtype=np.float64)

    # Warm-up
    for _ in range(20):
        est.update(z2, z3, dt)

    n_iters = 500
    t0 = time.perf_counter()
    for _ in range(n_iters):
        est.update(z2, z3, dt)
    avg_ms = (time.perf_counter() - t0) * 1000.0 / n_iters
    assert avg_ms < 0.5, f"Kalman update too slow: {avg_ms:.4f} ms/frame (budget < 0.5 ms)"


def test_raw_detector_kalman_kinematics_end_to_end() -> None:
    """End-to-end [T03] RawHandDetector -> [T04] KalmanLandmarkEstimator -> [T03] Hand3DPose."""
    width, height = 640, 480
    sim0 = generate_simulated_hand_pose(t=1.0, width=width, height=height)
    sim1 = generate_simulated_hand_pose(t=1.0 + 1.0 / 60.0, width=width, height=height)

    fake_lm = _RecordingFakeLandmarker(
        [
            _make_fake_mp_result(sim0.landmarks_2d, sim0.world_landmarks_3d, "Right", 0.96),
            _make_fake_mp_result(sim1.landmarks_2d, sim1.world_landmarks_3d, "Right", 0.97),
        ]
    )
    detector = RawHandDetector(landmarker=fake_lm)
    kalman = KalmanLandmarkEstimator()
    frame = np.zeros((height, width, 3), dtype=np.uint8)

    det0 = detector.detect_primary(frame, timestamp=1.0)
    assert det0 is not None
    est0 = kalman.update(det0.landmarks_pixel, det0.world_landmarks_3d, dt=1.0 / 60.0)
    assert est0.status == TrackingStatus.MEASURED

    det1 = detector.detect_primary(frame, timestamp=1.0 + 1.0 / 60.0)
    assert det1 is not None
    est1 = kalman.update(det1.landmarks_pixel, det1.world_landmarks_3d, dt=1.0 / 60.0)
    assert est1.status == TrackingStatus.MEASURED
    assert est1.landmarks_pixel is not None and est1.world_landmarks_3d is not None

    filtered_norm_2d = np.column_stack(
        (
            est1.landmarks_pixel[:, 0] / width,
            est1.landmarks_pixel[:, 1] / height,
            det1.landmarks_2d[:, 2],
        )
    )
    pose = Hand3DPose(
        det1.handedness,
        det1.confidence,
        filtered_norm_2d,
        est1.landmarks_pixel,
        est1.world_landmarks_3d,
    )
    assert isinstance(pose, HandPoseProtocol)


# ---------------------------------------------------------------------------
# [T05] TrackingPipeline, Live Mode Switcher, 3D Pinch Hysteresis & Dwell Tests
# ---------------------------------------------------------------------------

class _SequenceFakeDetector:
    """Lightweight test double returning queued detections without MediaPipe."""

    def __init__(self, detections: List[Optional[RawHandDetection]]) -> None:
        self._detections = list(detections)
        self.calls: int = 0
        self.closed: bool = False

    def detect_primary(
        self,
        frame_bgr: np.ndarray,
        timestamp: Optional[float] = None,
    ) -> Optional[RawHandDetection]:
        self.calls += 1
        if not self._detections:
            return None
        return self._detections.pop(0)

    def close(self) -> None:
        self.closed = True


def _make_detection(
    *,
    cursor_xy: Tuple[float, float] = (500.0, 350.0),
    index_dist_m: float = 0.060,
    middle_dist_m: float = 0.070,
    palm_scale_m: float = 0.090,
    rotation_matrix: Optional[np.ndarray] = None,
    width: int = 1280,
    height: int = 720,
    handedness: str = "Right",
    confidence: float = 0.95,
    middle_cursor_offset_px: Tuple[float, float] = (40.0, -30.0),
) -> RawHandDetection:
    """Build a realistic synthetic `RawHandDetection` with controllable 3D tip gaps."""
    world = np.zeros((21, 3), dtype=np.float64)
    world[WRIST] = [0.0, 0.0, 0.0]
    world[MIDDLE_MCP] = [0.0, palm_scale_m, 0.0]
    world[INDEX_MCP] = [-0.40 * palm_scale_m, 0.88 * palm_scale_m, 0.0]
    world[PINKY_MCP] = [0.40 * palm_scale_m, 0.78 * palm_scale_m, 0.0]

    # Place thumb tip at fixed anchor and position index/middle tips along orthogonal axes
    thumb_3d = np.array([-0.02, palm_scale_m + 0.03, 0.0], dtype=np.float64)
    world[THUMB_TIP] = thumb_3d
    world[INDEX_TIP] = thumb_3d + np.array([index_dist_m, 0.0, 0.0], dtype=np.float64)
    world[MIDDLE_TIP] = thumb_3d + np.array([0.0, middle_dist_m, 0.0], dtype=np.float64)

    if rotation_matrix is not None:
        world = world @ rotation_matrix.T

    cx, cy = cursor_xy
    px = np.tile([cx, cy + 80.0], (21, 1)).astype(np.float64)
    # Thumb & Index midpoint == (cx, cy)
    px[THUMB_TIP] = [cx - 4.0, cy]
    px[INDEX_TIP] = [cx + 4.0, cy]
    # Thumb & Middle midpoint == (cx + ox/2, cy + oy/2)
    px[MIDDLE_TIP] = [cx + 4.0 + middle_cursor_offset_px[0], cy + middle_cursor_offset_px[1]]

    norm_2d = np.zeros((21, 3), dtype=np.float64)
    norm_2d[:, 0] = px[:, 0] / float(width)
    norm_2d[:, 1] = px[:, 1] / float(height)
    norm_2d[:, 2] = -0.02

    return RawHandDetection(
        handedness=handedness,
        confidence=confidence,
        landmarks_2d=norm_2d,
        landmarks_pixel=px,
        world_landmarks_3d=world,
        timestamp_ms=1,
    )


def test_pipeline_conforms_to_protocol_and_config_validation() -> None:
    """`TrackingPipeline` must satisfy `TrackingPipelineProtocol` and validate configs strictly."""
    fake_det = _SequenceFakeDetector([])
    pipeline = TrackingPipeline(detector=fake_det)
    assert isinstance(pipeline, TrackingPipelineProtocol)
    assert pipeline.mode == TrackerMode.KALMAN

    # Context manager & close() must NOT close an externally injected detector
    with pipeline as ctx:
        assert ctx is pipeline
    assert fake_det.closed is False

    # Use-after-close raises RuntimeError
    blank = np.zeros((480, 640, 3), dtype=np.uint8)
    with pytest.raises(RuntimeError, match="close"):
        pipeline.process(blank, 1.0)
    with pytest.raises(RuntimeError, match="close"):
        pipeline.process_detection(None, (480, 640), 1.0)
    with pytest.raises(RuntimeError, match="close"):
        pipeline.set_mode(TrackerMode.RAW)

    # Config accepts Path for model_path (Union[str, Path])
    cfg_path = TrackingPipelineConfig(model_path=Path("models/hand_landmarker.task"))
    assert isinstance(cfg_path.model_path, Path)

    # Fallback detector exposing only detect() (no detect_primary())
    class _DetectOnlyMock:
        def __init__(self, det: RawHandDetection) -> None:
            self._det = det
            self.calls = 0

        def detect(
            self, frame_bgr: np.ndarray, timestamp: Optional[float] = None
        ) -> List[RawHandDetection]:
            self.calls += 1
            return [self._det]

    detect_only = _DetectOnlyMock(_make_detection(index_dist_m=0.020))
    pipe_do = TrackingPipeline(mode=TrackerMode.RAW, detector=detect_only)
    out_do = pipe_do.process(blank, 1.0)
    assert detect_only.calls == 1
    assert out_do.pinch_state == PinchState.PINCH_START

    # Default detector=None lazy-constructs RawHandDetector and close() closes owned detector
    model_file = Path(__file__).resolve().parent.parent / "models" / "hand_landmarker.task"
    if model_file.is_file():
        owned_pipe = TrackingPipeline(model_path=model_file)
        assert isinstance(owned_pipe, TrackingPipelineProtocol)
        inner_detector = owned_pipe._detector
        assert isinstance(inner_detector, RawHandDetector)
        assert inner_detector._closed is False
        out_real = owned_pipe.process(blank, 0.0)
        assert out_real.tracking_status == TrackingStatus.LOST
        owned_pipe.close()
        assert inner_detector._closed is True
        assert owned_pipe._detector is None

    # Config validation checks
    with pytest.raises(TypeError):
        TrackingPipelineConfig(tracker_mode="KALMAN")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        TrackingPipelineConfig(kalman_config="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        TrackingPipelineConfig(pinch_enter_distance_m=0.045, pinch_exit_distance_m=0.042)
    with pytest.raises(ValueError):
        TrackingPipelineConfig(pinch_enter_ratio=0.45, pinch_exit_ratio=0.42)
    with pytest.raises(ValueError):
        TrackingPipelineConfig(dwell_radius_px=0.0)
    with pytest.raises(ValueError):
        TrackingPipelineConfig(dwell_radius_px=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        TrackingPipelineConfig(one_euro_2d_beta=float("nan"))
    with pytest.raises(ValueError):
        TrackingPipelineConfig(min_detection_confidence=1.5)
    with pytest.raises(ValueError):
        TrackingPipelineConfig(model_path="   ")
    with pytest.raises(TypeError):
        TrackingPipeline(config="bad", detector=fake_det)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        TrackingPipeline(mode="RAW", detector=fake_det)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        TrackingPipeline(detector=fake_det).set_mode("RAW")  # type: ignore[arg-type]


def test_pipeline_live_mode_switching_kalman_one_euro_raw_no_spikes() -> None:
    """Live switching KALMAN <-> ONE_EURO <-> RAW must work cleanly with zero position spikes."""
    width, height = 1280, 720
    dt = 1.0 / 60.0
    frame_bgr = np.zeros((height, width, 3), dtype=np.uint8)

    # Build smooth trajectory with slight noise (30 frames)
    rng = np.random.default_rng(7)
    dets = []
    true_xs = []
    for k in range(36):
        x = 250.0 + 10.0 * k
        true_xs.append(x)
        noisy_x = x + float(rng.normal(0.0, 1.5))
        dets.append(_make_detection(cursor_xy=(noisy_x, 360.0), index_dist_m=0.020))

    fake_det = _SequenceFakeDetector(dets)
    pipeline = TrackingPipeline(detector=fake_det)

    # Phase 1: KALMAN (frames 0..11)
    kalman_frames = [pipeline.process(frame_bgr, k * dt) for k in range(12)]
    assert all(f.tracker_mode == TrackerMode.KALMAN for f in kalman_frames)
    assert all(f.tracking_status == TrackingStatus.MEASURED for f in kalman_frames)
    assert all(f.predicted_cursor_xy is not None for f in kalman_frames)
    assert all(f.measured_cursor_xy is not None for f in kalman_frames)
    assert kalman_frames[0].pinch_state == PinchState.PINCH_START
    assert kalman_frames[-1].pinch_state == PinchState.PINCHING
    # After motion builds up, Kalman prior differs from noisy raw measurement
    assert kalman_frames[-1].predicted_cursor_xy != kalman_frames[-1].measured_cursor_xy

    # Same-mode call is a no-op (does not disturb state)
    pipeline.set_mode(TrackerMode.KALMAN)
    assert pipeline.mode == TrackerMode.KALMAN

    # Phase 2: Switch live -> ONE_EURO (frames 12..23)
    pipeline.set_mode(TrackerMode.ONE_EURO)
    assert pipeline.mode == TrackerMode.ONE_EURO
    oe_frames = [pipeline.process(frame_bgr, k * dt) for k in range(12, 24)]
    assert all(f.tracker_mode == TrackerMode.ONE_EURO for f in oe_frames)
    assert all(f.measured_cursor_xy is not None for f in oe_frames)
    assert all(f.predicted_cursor_xy is None for f in oe_frames)
    # First frame after mode switch initializes cleanly at raw detection (zero jump/spike!)
    assert oe_frames[0].cursor_xy == oe_frames[0].measured_cursor_xy
    # Stroke stays continuous across live switch (no spurious PINCH_STOP/START)
    assert all(f.pinch_state == PinchState.PINCHING for f in oe_frames)

    # Phase 3: Switch live -> RAW (frames 24..31)
    pipeline.set_mode(TrackerMode.RAW)
    raw_frames = [pipeline.process(frame_bgr, k * dt) for k in range(24, 32)]
    assert all(f.tracker_mode == TrackerMode.RAW for f in raw_frames)
    assert all(f.cursor_xy == f.measured_cursor_xy for f in raw_frames)
    assert all(f.predicted_cursor_xy is None for f in raw_frames)
    assert all(f.pinch_state == PinchState.PINCHING for f in raw_frames)

    # Phase 4: Switch live -> KALMAN again (frames 32..35)
    pipeline.set_mode(TrackerMode.KALMAN)
    back_frames = [pipeline.process(frame_bgr, k * dt) for k in range(32, 36)]
    assert back_frames[0].cursor_xy == back_frames[0].measured_cursor_xy
    assert back_frames[-1].predicted_cursor_xy is not None
    assert all(f.pinch_state == PinchState.PINCHING for f in back_frames)

    # Verify ONE_EURO reduces stationary jitter compared to RAW (single-stage filter)
    pipe_oe = TrackingPipeline(mode=TrackerMode.ONE_EURO, detector=_SequenceFakeDetector([]))
    pipe_raw = TrackingPipeline(mode=TrackerMode.RAW, detector=_SequenceFakeDetector([]))
    oe_xs, raw_xs = [], []
    for k in range(40):
        jitter = 4.0 * (1.0 if k % 2 == 0 else -1.0)
        det = _make_detection(cursor_xy=(600.0 + jitter, 360.0), index_dist_m=0.060)
        f_oe = pipe_oe.process_detection(det, (height, width), k * dt)
        f_raw = pipe_raw.process_detection(det, (height, width), k * dt)
        if k >= 10:
            assert f_oe.cursor_xy is not None and f_raw.cursor_xy is not None
            oe_xs.append(f_oe.cursor_xy[0])
            raw_xs.append(f_raw.cursor_xy[0])
    assert float(np.std(oe_xs)) < float(np.std(raw_xs)) * 0.6

    # ONE_EURO resets cleanly on LOST so distant re-entry has zero lag tail
    pipe_oe.process_detection(None, (height, width), 10.0)
    re_det = _make_detection(cursor_xy=(100.0, 100.0), index_dist_m=0.060)
    f_re = pipe_oe.process_detection(re_det, (height, width), 10.1)
    assert f_re.cursor_xy == (100.0, 100.0)

    # Duplicate timestamp in ONE_EURO must not spike derivative / disable smoothing
    f_dup_oe = pipe_oe.process_detection(
        _make_detection(cursor_xy=(106.0, 100.0), index_dist_m=0.060), (height, width), 10.1
    )
    assert f_dup_oe.cursor_xy is not None
    assert 100.0 < f_dup_oe.cursor_xy[0] < 105.0

    # Switching from KALMAN COASTING (while pinched) to ONE_EURO with missing frame emits PINCH_STOP
    pipe_sw = TrackingPipeline(mode=TrackerMode.KALMAN, detector=_SequenceFakeDetector([]))
    assert (
        pipe_sw.process_detection(_make_detection(index_dist_m=0.018), (height, width), 0.0).pinch_state
        == PinchState.PINCH_START
    )
    assert (
        pipe_sw.process_detection(None, (height, width), dt).tracking_status
        == TrackingStatus.COASTING
    )
    pipe_sw.set_mode(TrackerMode.ONE_EURO)
    sw_lost = pipe_sw.process_detection(None, (height, width), 2 * dt)
    assert sw_lost.tracking_status == TrackingStatus.LOST
    assert sw_lost.pinch_state == PinchState.PINCH_STOP


def test_pipeline_3d_pinch_rotation_invariance_arbitrary_pitch_yaw_roll() -> None:
    """3D pinch distance, ratio, progress, and state must be 100% invariant under 3D rotations."""
    rotations = [
        np.eye(3, dtype=np.float64),
        _rotation_matrix_xyz(math.radians(45.0), math.radians(60.0), math.radians(90.0)),
        _rotation_matrix_xyz(0.0, math.radians(90.0), 0.0),       # True 90-deg edge-on sideways hand
        _rotation_matrix_xyz(math.radians(-70.0), math.radians(135.0), math.radians(-40.0)),
    ]

    # Single-frame invariance across all 3 modes
    for mode in (TrackerMode.KALMAN, TrackerMode.ONE_EURO, TrackerMode.RAW):
        base_metrics = None
        for R in rotations:
            pipe = TrackingPipeline(mode=mode, detector=_SequenceFakeDetector([]))
            det = _make_detection(
                index_dist_m=0.022,
                middle_dist_m=0.075,
                palm_scale_m=0.090,
                rotation_matrix=R,
            )
            out = pipe.process_detection(det, (720, 1280), 1.0)
            assert isinstance(out, HandTrackingFrame)
            assert out.pinch_state == PinchState.PINCH_START
            assert out.is_eraser_gesture is False
            assert np.isclose(out.pinch_dist_3d_m, 0.022, atol=1e-6)
            assert np.isclose(out.pinch_ratio, 0.022 / 0.090, atol=1e-6)
            assert np.isclose(out.pinch_progress, 1.0, atol=1e-6)

            if base_metrics is None:
                base_metrics = (out.pinch_dist_3d_m, out.pinch_ratio, out.pinch_progress)
            else:
                assert np.isclose(out.pinch_dist_3d_m, base_metrics[0], atol=1e-6)
                assert np.isclose(out.pinch_ratio, base_metrics[1], atol=1e-6)
                assert np.isclose(out.pinch_progress, base_metrics[2], atol=1e-6)

    # Multi-frame (10 frames) rotation invariance in KALMAN and RAW across closing/opening gesture
    dt = 1.0 / 60.0
    gap_trajectory = [0.065, 0.052, 0.038, 0.028, 0.020, 0.018, 0.024, 0.033, 0.044, 0.058]
    for mode in (TrackerMode.KALMAN, TrackerMode.RAW):
        base_seq = None
        for R in rotations:
            pipe = TrackingPipeline(mode=mode, detector=_SequenceFakeDetector([]))
            seq = []
            for k, d_m in enumerate(gap_trajectory):
                out = pipe.process_detection(
                    _make_detection(
                        cursor_xy=(400.0 + k * 8.0, 320.0),
                        index_dist_m=d_m,
                        middle_dist_m=0.080,
                        palm_scale_m=0.090,
                        rotation_matrix=R,
                    ),
                    (720, 1280),
                    k * dt,
                )
                seq.append((out.pinch_state, out.pinch_dist_3d_m, out.pinch_ratio, out.pinch_progress))
            if base_seq is None:
                base_seq = seq
            else:
                for (st_a, d_a, r_a, p_a), (st_b, d_b, r_b, p_b) in zip(base_seq, seq):
                    assert st_a == st_b
                    assert np.isclose(d_a, d_b, atol=1e-10)
                    assert np.isclose(r_a, r_b, atol=1e-10)
                    assert np.isclose(p_a, p_b, atol=1e-10)


def test_pipeline_schmitt_hysteresis_draw_eraser_and_gesture_lock() -> None:
    """Verify dual-threshold Schmitt hysteresis, small-hand anti-chatter, eraser & mid-stroke lock."""
    dt = 1.0 / 60.0
    pipe = TrackingPipeline(mode=TrackerMode.RAW, detector=_SequenceFakeDetector([]))

    # 1. Standard draw hysteresis cycle (palm_scale=0.09 m)
    seq = [
        (0.080, PinchState.HOVER),       # Wide open
        (0.029, PinchState.PINCH_START), # Enter via dist <= 0.030 m (ratio=0.322 > 0.30)
        (0.034, PinchState.PINCHING),    # Deadband hold (0.030 < 0.034 < 0.0378)
        (0.039, PinchState.PINCH_STOP),  # Exit via ratio >= 0.42 (0.039/0.09=0.433, dist < 0.042)
        (0.039, PinchState.HOVER),       # Stays HOVER
    ]
    for k, (dist_m, expected_state) in enumerate(seq):
        out = pipe.process_detection(_make_detection(index_dist_m=dist_m), (720, 1280), k * dt)
        assert out.pinch_state == expected_state
        assert out.is_eraser_gesture is False

    # 2. Large hand (palm_scale=0.12 m): Enter via ratio <= 0.30 (dist=0.035 m) & Exit via dist >= 0.042 m
    pipe.reset()
    f0 = pipe.process_detection(
        _make_detection(index_dist_m=0.035, palm_scale_m=0.120), (720, 1280), 1.0
    )
    assert f0.pinch_state == PinchState.PINCH_START
    f1 = pipe.process_detection(
        _make_detection(index_dist_m=0.040, palm_scale_m=0.120), (720, 1280), 1.0 + dt
    )
    assert f1.pinch_state == PinchState.PINCHING
    f2 = pipe.process_detection(
        _make_detection(index_dist_m=0.042, palm_scale_m=0.120), (720, 1280), 1.0 + 2 * dt
    )
    assert f2.pinch_state == PinchState.PINCH_STOP

    # 3. Small (5.0 cm, 7.0 cm) and huge (14.5 cm) hands must retain >= 6 mm deadband
    #    with zero chattering on 0.2 mm jitter around exit edge and continuous pinch_progress!
    extreme_hand_cases = [
        (0.050, 0.0209, 0.0211, 0.0145),  # 5.0 cm palm: eff_enter=15.0 mm, eff_exit=21.0 mm
        (0.070, 0.0293, 0.0295, 0.0230),  # 7.0 cm palm: eff_enter=23.4 mm, eff_exit=29.4 mm
        (0.145, 0.0419, 0.0421, 0.0355),  # 14.5 cm palm: eff_enter=36.0 mm, eff_exit=42.0 mm
    ]
    for palm_m, jitter_lo, jitter_hi, enter_m in extreme_hand_cases:
        pipe.reset()
        # Oscillating +/- 0.1 mm around the exit boundary must stay HOVER with smooth low progress
        jitter_outs = [
            pipe.process_detection(
                _make_detection(
                    index_dist_m=jitter_lo if k % 2 == 0 else jitter_hi,
                    palm_scale_m=palm_m,
                ),
                (720, 1280),
                2.0 + k * dt,
            )
            for k in range(6)
        ]
        assert all(o.pinch_state == PinchState.HOVER for o in jitter_outs)
        assert all(o.pinch_progress < 0.05 for o in jitter_outs)

        # Entering cleanly at enter_m then holding 2 mm wider stays PINCHING (true deadband!)
        e_in = pipe.process_detection(
            _make_detection(index_dist_m=enter_m, palm_scale_m=palm_m), (720, 1280), 3.0
        )
        assert e_in.pinch_state == PinchState.PINCH_START
        assert np.isclose(e_in.pinch_progress, 1.0)
        e_mid = pipe.process_detection(
            _make_detection(index_dist_m=enter_m + 0.003, palm_scale_m=palm_m),
            (720, 1280),
            3.0 + dt,
        )
        assert e_mid.pinch_state == PinchState.PINCHING
        assert 0.2 < e_mid.pinch_progress < 0.8
        e_out = pipe.process_detection(
            _make_detection(index_dist_m=jitter_hi, palm_scale_m=palm_m),
            (720, 1280),
            3.0 + 2 * dt,
        )
        assert e_out.pinch_state == PinchState.PINCH_STOP
        assert e_out.pinch_progress == 0.0

    # 4. Mid-stroke gesture lock: Draw pinch must NOT flip to Eraser when middle drifts closer
    pipe.reset()
    d_start = pipe.process_detection(
        _make_detection(cursor_xy=(400.0, 300.0), index_dist_m=0.020, middle_dist_m=0.060),
        (720, 1280),
        3.0,
    )
    assert d_start.pinch_state == PinchState.PINCH_START
    assert d_start.is_eraser_gesture is False
    assert d_start.cursor_xy == (400.0, 300.0)

    d_mid = pipe.process_detection(
        _make_detection(cursor_xy=(405.0, 300.0), index_dist_m=0.025, middle_dist_m=0.012),
        (720, 1280),
        3.0 + dt,
    )
    assert d_mid.pinch_state == PinchState.PINCHING
    assert d_mid.is_eraser_gesture is False
    assert d_mid.cursor_xy == (405.0, 300.0)  # Still locked to thumb-index midpoint

    # 5. Thumb + Middle instant eraser gesture (in KALMAN mode to verify predicted/measured sync)
    pipe_k = TrackingPipeline(mode=TrackerMode.KALMAN, detector=_SequenceFakeDetector([]))
    e0 = pipe_k.process_detection(
        _make_detection(
            cursor_xy=(500.0, 300.0),
            index_dist_m=0.040,
            middle_dist_m=0.018,
            middle_cursor_offset_px=(60.0, -40.0),
        ),
        (720, 1280),
        0.0,
    )
    assert e0.tracking_status == TrackingStatus.MEASURED
    assert e0.pinch_state == PinchState.PINCH_START
    assert e0.is_eraser_gesture is True
    # Thumb=(496, 300), Middle=(564, 260) -> midpoint=(530, 280)
    assert e0.cursor_xy == (530.0, 280.0)
    assert e0.measured_cursor_xy == (530.0, 280.0)
    assert e0.predicted_cursor_xy == (530.0, 280.0)

    # Hysteresis holds eraser across deadband even if index drifts close (below enter threshold)
    e1 = pipe_k.process_detection(
        _make_detection(
            cursor_xy=(500.0, 300.0),
            index_dist_m=0.020,
            middle_dist_m=0.033,
            middle_cursor_offset_px=(60.0, -40.0),
        ),
        (720, 1280),
        dt,
    )
    assert e1.tracking_status == TrackingStatus.MEASURED
    assert e1.pinch_state == PinchState.PINCHING
    assert e1.is_eraser_gesture is True

    # Release middle finger -> MEASURED + PINCH_STOP and is_eraser_gesture becomes False
    e2 = pipe_k.process_detection(
        _make_detection(
            cursor_xy=(500.0, 300.0),
            index_dist_m=0.025,
            middle_dist_m=0.055,
            middle_cursor_offset_px=(60.0, -40.0),
        ),
        (720, 1280),
        2 * dt,
    )
    assert e2.tracking_status == TrackingStatus.MEASURED
    assert e2.pinch_state == PinchState.PINCH_STOP
    assert e2.is_eraser_gesture is False


def test_pipeline_lost_while_pinched_emits_pinch_stop_and_coasting_continuity() -> None:
    """Coasting maintains pinch for 1-5 frames; LOST while pinched emits one-shot PINCH_STOP."""
    dt = 1.0 / 60.0
    pipe = TrackingPipeline(mode=TrackerMode.KALMAN, detector=_SequenceFakeDetector([]))

    # Establish steady draw pinch
    for k in range(5):
        out = pipe.process_detection(
            _make_detection(cursor_xy=(500.0 + k * 2.0, 300.0), index_dist_m=0.018),
            (720, 1280),
            k * dt,
        )
        assert out.tracking_status == TrackingStatus.MEASURED
    assert pipe.is_pinched is True

    # Single-frame outlier spike -> GATED, cursor does not jump, stroke stays PINCHING
    spike_det = _make_detection(cursor_xy=(950.0, 650.0), index_dist_m=0.018)
    out_gated = pipe.process_detection(spike_det, (720, 1280), 5 * dt)
    assert out_gated.tracking_status == TrackingStatus.GATED
    assert out_gated.pinch_state == PinchState.PINCHING
    assert out_gated.measured_cursor_xy == (950.0, 650.0)
    assert out_gated.cursor_xy is not None and out_gated.cursor_xy[0] < 540.0

    # Recover 1 measured frame so coast budget resets cleanly
    pipe.process_detection(
        _make_detection(cursor_xy=(512.0, 300.0), index_dist_m=0.018),
        (720, 1280),
        6 * dt,
    )

    # 5 missing frames -> COASTING, pinch continues cleanly, measured_cursor_xy is None
    for c in range(5):
        out_c = pipe.process_detection(None, (720, 1280), (7 + c) * dt)
        assert out_c.tracking_status == TrackingStatus.COASTING
        assert out_c.pinch_state == PinchState.PINCHING
        assert out_c.pose is not None
        assert out_c.cursor_xy is not None
        assert out_c.predicted_cursor_xy == out_c.cursor_xy
        assert out_c.measured_cursor_xy is None

    # 6th missing frame -> LOST + one-shot PINCH_STOP to close active stroke!
    out_lost = pipe.process_detection(None, (720, 1280), 12 * dt)
    assert out_lost.tracking_status == TrackingStatus.LOST
    assert out_lost.pinch_state == PinchState.PINCH_STOP
    assert out_lost.pose is None
    assert out_lost.cursor_xy is None
    assert out_lost.predicted_cursor_xy is None
    assert out_lost.measured_cursor_xy is None
    assert out_lost.dwell_duration_sec == 0.0
    assert pipe.is_pinched is False

    # 7th missing frame -> LOST + HOVER (never duplicate PINCH_STOP)
    out_lost2 = pipe.process_detection(None, (720, 1280), 13 * dt)
    assert out_lost2.tracking_status == TrackingStatus.LOST
    assert out_lost2.pinch_state == PinchState.HOVER

    # Verify ONE_EURO and RAW emit PINCH_STOP immediately on first missing frame
    for mode in (TrackerMode.ONE_EURO, TrackerMode.RAW):
        p = TrackingPipeline(mode=mode, detector=_SequenceFakeDetector([]))
        assert (
            p.process_detection(_make_detection(index_dist_m=0.018), (720, 1280), 0.0).pinch_state
            == PinchState.PINCH_START
        )
        lost_f = p.process_detection(None, (720, 1280), dt)
        assert lost_f.tracking_status == TrackingStatus.LOST
        assert lost_f.pinch_state == PinchState.PINCH_STOP
        assert p.process_detection(None, (720, 1280), 2 * dt).pinch_state == PinchState.HOVER

    # Regression A1: Phantom PINCH_START prevention during COASTING & GATED
    # Hovering fingers closing rapidly (0.056 -> 0.044 -> 0.032 m) then vanishing must NOT
    # trigger PINCH_START even when Kalman extrapolates dist_3d < 0.030 m!
    p_no_phantom = TrackingPipeline(mode=TrackerMode.KALMAN, detector=_SequenceFakeDetector([]))
    t_p = 0.0
    for d_m in (0.056, 0.044, 0.032):
        f_h = p_no_phantom.process_detection(_make_detection(index_dist_m=d_m), (720, 1280), t_p)
        assert f_h.pinch_state == PinchState.HOVER
        t_p += dt
    extrapolated_below_enter = False
    for _ in range(5):
        f_c = p_no_phantom.process_detection(None, (720, 1280), t_p)
        t_p += dt
        assert f_c.tracking_status == TrackingStatus.COASTING
        assert f_c.pinch_state == PinchState.HOVER
        if f_c.pinch_dist_3d_m <= 0.030:
            extrapolated_below_enter = True
    assert extrapolated_below_enter, "Expected Kalman coast velocity to extrapolate below enter threshold"
    f_l = p_no_phantom.process_detection(None, (720, 1280), t_p)
    assert f_l.tracking_status == TrackingStatus.LOST
    assert f_l.pinch_state == PinchState.HOVER

    # Same check on a GATED frame while hovering with closing velocity
    p_gated_hover = TrackingPipeline(mode=TrackerMode.KALMAN, detector=_SequenceFakeDetector([]))
    for k, d_m in enumerate((0.056, 0.044, 0.032)):
        assert (
            p_gated_hover.process_detection(_make_detection(index_dist_m=d_m), (720, 1280), k * dt).pinch_state
            == PinchState.HOVER
        )
    f_gh = p_gated_hover.process_detection(
        _make_detection(cursor_xy=(950.0, 650.0), index_dist_m=0.015), (720, 1280), 3 * dt
    )
    assert f_gh.tracking_status == TrackingStatus.GATED
    assert f_gh.pinch_state == PinchState.HOVER

    # Regression A2: Premature PINCH_STOP prevention during COASTING
    # Pinched fingers slightly opening (0.020 -> 0.026 -> 0.031 m) then occluded must remain
    # PINCHING across all 5 COASTING frames even when Kalman extrapolates dist_3d >= 0.0378 m,
    # and emit PINCH_STOP only on frame 6 LOST.
    p_no_premature = TrackingPipeline(mode=TrackerMode.KALMAN, detector=_SequenceFakeDetector([]))
    t_s = 0.0
    for idx_k, d_m in enumerate((0.020, 0.026, 0.031)):
        f_in = p_no_premature.process_detection(_make_detection(index_dist_m=d_m), (720, 1280), t_s)
        expected = PinchState.PINCH_START if idx_k == 0 else PinchState.PINCHING
        assert f_in.pinch_state == expected
        t_s += dt
    extrapolated_above_exit = False
    for _ in range(5):
        f_c = p_no_premature.process_detection(None, (720, 1280), t_s)
        t_s += dt
        assert f_c.tracking_status == TrackingStatus.COASTING
        assert f_c.pinch_state == PinchState.PINCHING
        if f_c.pinch_dist_3d_m >= 0.0378:
            extrapolated_above_exit = True
    assert extrapolated_above_exit, "Expected Kalman coast velocity to extrapolate above exit threshold"
    f_l2 = p_no_premature.process_detection(None, (720, 1280), t_s)
    assert f_l2.tracking_status == TrackingStatus.LOST
    assert f_l2.pinch_state == PinchState.PINCH_STOP


def test_pipeline_goodnotes_dwell_timer_accumulation_and_reset() -> None:
    """Dwell timer accumulates while still (<= 10 px), resets on > 10 px move, release, or eraser."""
    pipe = TrackingPipeline(mode=TrackerMode.RAW, detector=_SequenceFakeDetector([]))

    # PINCH_START establishes anchor with dwell == 0.0
    f0 = pipe.process_detection(
        _make_detection(cursor_xy=(500.0, 300.0), index_dist_m=0.018), (720, 1280), 0.0
    )
    assert f0.pinch_state == PinchState.PINCH_START
    assert f0.dwell_duration_sec == 0.0

    # Stay within <= 10.0 px (including exact 10.0 px boundary) for 6 * 0.1 s = 0.6 s
    offsets = [(3.0, 4.0), (-6.0, 8.0), (10.0, 0.0), (0.0, -9.5), (5.0, 5.0), (0.0, 0.0)]
    for i, (dx, dy) in enumerate(offsets, start=1):
        fi = pipe.process_detection(
            _make_detection(cursor_xy=(500.0 + dx, 300.0 + dy), index_dist_m=0.018),
            (720, 1280),
            i * 0.1,
        )
        assert fi.pinch_state == PinchState.PINCHING
        assert np.isclose(fi.dwell_duration_sec, i * 0.1, atol=1e-9)

    # Duplicate / backwards timestamps add 0.0 dwell (no phantom accumulation or subtraction)
    f_dup = pipe.process_detection(
        _make_detection(cursor_xy=(500.0, 300.0), index_dist_m=0.018), (720, 1280), 0.6
    )
    assert np.isclose(f_dup.dwell_duration_sec, 0.6, atol=1e-9)
    f_back = pipe.process_detection(
        _make_detection(cursor_xy=(500.0, 300.0), index_dist_m=0.018), (720, 1280), 0.4
    )
    assert np.isclose(f_back.dwell_duration_sec, 0.6, atol=1e-9)

    # Exceeding 10.0 px (10.1 px from anchor (500, 300)) immediately resets anchor & dwell to 0.0
    f_move = pipe.process_detection(
        _make_detection(cursor_xy=(510.1, 300.0), index_dist_m=0.018), (720, 1280), 0.7
    )
    assert f_move.pinch_state == PinchState.PINCHING
    assert f_move.dwell_duration_sec == 0.0

    # Holding still at new anchor (510.1, 300.0) resumes fresh accumulation
    f_still = pipe.process_detection(
        _make_detection(cursor_xy=(512.0, 301.0), index_dist_m=0.018), (720, 1280), 0.78
    )
    assert np.isclose(f_still.dwell_duration_sec, 0.08, atol=1e-9)

    # Huge stall gap (+5.0 s) is capped by max_dwell_dt (0.1 s), preventing false snap
    f_cap = pipe.process_detection(
        _make_detection(cursor_xy=(512.0, 301.0), index_dist_m=0.018), (720, 1280), 5.78
    )
    assert np.isclose(f_cap.dwell_duration_sec, 0.18, atol=1e-9)

    # Releasing pinch resets dwell immediately to 0.0
    f_stop = pipe.process_detection(
        _make_detection(cursor_xy=(512.0, 301.0), index_dist_m=0.060), (720, 1280), 5.88
    )
    assert f_stop.pinch_state == PinchState.PINCH_STOP
    assert f_stop.dwell_duration_sec == 0.0

    # Eraser gesture must NEVER accumulate dwell even when held completely still
    pipe.reset()
    for i in range(8):
        fe = pipe.process_detection(
            _make_detection(cursor_xy=(400.0, 400.0), index_dist_m=0.070, middle_dist_m=0.016),
            (720, 1280),
            i * 0.1,
        )
        assert fe.is_eraser_gesture is True
        assert fe.dwell_duration_sec == 0.0

    # COASTING and GATED must FREEZE dwell (never accumulate phantom dwell past 0.55 s!)
    dt = 1.0 / 30.0
    pipe_k = TrackingPipeline(mode=TrackerMode.KALMAN, detector=_SequenceFakeDetector([]))
    t = 0.0
    # 1 PINCH_START + 13 MEASURED frames -> dwell = 13/30 ~= 0.4333 s (< 0.55 s)
    for _ in range(14):
        out_m = pipe_k.process_detection(
            _make_detection(cursor_xy=(500.0, 300.0), index_dist_m=0.018), (720, 1280), t
        )
        t += dt
    dwell_before = out_m.dwell_duration_sec
    assert np.isclose(dwell_before, 13.0 * dt, atol=1e-9)

    # 1-frame GATED spike freezes dwell at exact dwell_before
    out_g = pipe_k.process_detection(
        _make_detection(cursor_xy=(950.0, 650.0), index_dist_m=0.018), (720, 1280), t
    )
    t += dt
    assert out_g.tracking_status == TrackingStatus.GATED
    assert np.isclose(out_g.dwell_duration_sec, dwell_before, atol=1e-9)

    # Recover 1 MEASURED frame so coast budget resets, then pull hand away for 5 COASTING frames
    out_rec = pipe_k.process_detection(
        _make_detection(cursor_xy=(500.0, 300.0), index_dist_m=0.018), (720, 1280), t
    )
    t += dt
    dwell_pre_coast = out_rec.dwell_duration_sec
    assert np.isclose(dwell_pre_coast, 14.0 * dt, atol=1e-9)
    for _ in range(5):
        out_c = pipe_k.process_detection(None, (720, 1280), t)
        t += dt
        assert out_c.tracking_status == TrackingStatus.COASTING
        assert np.isclose(out_c.dwell_duration_sec, dwell_pre_coast, atol=1e-9)
        assert out_c.dwell_duration_sec < 0.55

    # 6th missing frame -> LOST resets dwell to 0.0 and emits PINCH_STOP
    out_l = pipe_k.process_detection(None, (720, 1280), t)
    assert out_l.tracking_status == TrackingStatus.LOST
    assert out_l.pinch_state == PinchState.PINCH_STOP
    assert out_l.dwell_duration_sec == 0.0


def test_pipeline_validation_overflow_guards_and_raw_detector_integration() -> None:
    """Verify input validation atomicity, 1e308 overflow safety in all modes, and RawHandDetector flow."""
    pipe = TrackingPipeline(mode=TrackerMode.KALMAN, detector=_SequenceFakeDetector([]))
    valid_frame = np.zeros((480, 640, 3), dtype=np.uint8)

    # Invalid inputs raise ValueError cleanly
    with pytest.raises(ValueError, match="timestamp"):
        pipe.process(valid_frame, float("nan"))
    with pytest.raises(ValueError, match="timestamp"):
        pipe.process(valid_frame, True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="frame_bgr"):
        pipe.process(np.zeros((480, 640), dtype=np.uint8), 1.0)
    with pytest.raises(ValueError, match="uint8"):
        pipe.process(np.zeros((480, 640, 3), dtype=np.float32), 1.0)
    with pytest.raises(ValueError, match="frame_shape"):
        pipe.process_detection(None, (True, 640), 1.0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="frame_shape"):
        pipe.process_detection(None, (0, 640), 1.0)

    # Empty (0, 0, 3) uint8 frame safely produces LOST without ZeroDivisionError
    empty_out = pipe.process(np.zeros((0, 0, 3), dtype=np.uint8), 1.0)
    assert empty_out.tracking_status == TrackingStatus.LOST

    # Error atomicity of process_detection(): bad detection must not mutate timestamp/state/dwell
    pipe_atom = TrackingPipeline(mode=TrackerMode.KALMAN, detector=_SequenceFakeDetector([]))
    good_det = _make_detection(cursor_xy=(500.0, 300.0), index_dist_m=0.018)
    assert pipe_atom.process_detection(good_det, (720, 1280), 1.0).pinch_state == PinchState.PINCH_START
    f_good1 = pipe_atom.process_detection(good_det, (720, 1280), 1.05)
    assert np.isclose(f_good1.dwell_duration_sec, 0.05, atol=1e-9)
    saved_prev_ts = pipe_atom._prev_timestamp

    bad_px = good_det.landmarks_pixel.copy()
    bad_px[0, 0] = float("nan")
    bad_dets = [
        SimpleNamespace(
            handedness="Right",
            confidence=0.9,
            landmarks_2d=good_det.landmarks_2d,
            landmarks_pixel=bad_px,
            world_landmarks_3d=good_det.world_landmarks_3d,
        ),
        SimpleNamespace(
            handedness="Right",
            confidence=0.9,
            landmarks_2d=good_det.landmarks_2d,
            landmarks_pixel=np.zeros((20, 2)),
            world_landmarks_3d=good_det.world_landmarks_3d,
        ),
        SimpleNamespace(
            handedness="Right",
            confidence=float("nan"),
            landmarks_2d=good_det.landmarks_2d,
            landmarks_pixel=good_det.landmarks_pixel,
            world_landmarks_3d=good_det.world_landmarks_3d,
        ),
        SimpleNamespace(
            handedness="Right",
            confidence=True,
            landmarks_2d=good_det.landmarks_2d,
            landmarks_pixel=good_det.landmarks_pixel,
            world_landmarks_3d=good_det.world_landmarks_3d,
        ),
    ]
    for bad_d in bad_dets:
        with pytest.raises(ValueError):
            pipe_atom.process_detection(bad_d, (720, 1280), 9.9)
    assert pipe_atom._prev_timestamp == saved_prev_ts
    assert pipe_atom.is_pinched is True
    f_good2 = pipe_atom.process_detection(good_det, (720, 1280), 1.10)
    assert np.isclose(f_good2.dwell_duration_sec, 0.10, atol=1e-9)

    # None / blank handedness falls back cleanly to "Right" (never stringified "None")
    none_hand_det = SimpleNamespace(
        handedness=None,
        confidence=0.9,
        landmarks_2d=good_det.landmarks_2d,
        landmarks_pixel=good_det.landmarks_pixel,
        world_landmarks_3d=good_det.world_landmarks_3d,
    )
    out_nh = pipe_atom.process_detection(none_hand_det, (720, 1280), 1.15)
    assert out_nh.pose is not None and out_nh.pose.handedness == "Right"

    # Duplicate timestamp in KALMAN mode uses default_dt (no 1/0.001 velocity impulse)
    pipe_dup = TrackingPipeline(mode=TrackerMode.KALMAN, detector=_SequenceFakeDetector([]))
    for k in range(10):
        pipe_dup.process_detection(
            _make_detection(cursor_xy=(500.0, 300.0), index_dist_m=0.060),
            (720, 1280),
            k * (1.0 / 60.0),
        )
    pipe_dup.process_detection(
        _make_detection(cursor_xy=(503.0, 300.0), index_dist_m=0.060),
        (720, 1280),
        9 * (1.0 / 60.0),  # Exact duplicate timestamp
    )
    assert abs(float(pipe_dup._kalman.state_2d[INDEX_TIP, 2])) < 100.0

    # Extreme 1e308 coordinates + extreme timestamp jump across ALL 3 modes: zero RuntimeWarning / NaN
    for mode in (TrackerMode.KALMAN, TrackerMode.ONE_EURO, TrackerMode.RAW):
        p_ext = TrackingPipeline(mode=mode, detector=_SequenceFakeDetector([]))
        det_a = _make_detection(cursor_xy=(400.0, 300.0), index_dist_m=0.020)
        det_a_px = det_a.landmarks_pixel.copy()
        det_a_px[WRIST] = [1e308, 0.0]
        det_a_3d = det_a.world_landmarks_3d.copy()
        det_a_3d[INDEX_TIP] = [1e308, 0.0, 0.0]
        raw_a = RawHandDetection(
            "Right", 0.9, det_a.landmarks_2d, det_a_px, det_a_3d, timestamp_ms=1
        )
        det_b_px = det_a_px.copy()
        det_b_px[WRIST] = [-1e308, 0.0]
        det_b_3d = det_a_3d.copy()
        det_b_3d[INDEX_TIP] = [-1e308, 0.0, 0.0]
        raw_b = RawHandDetection(
            "Right", 0.9, det_a.landmarks_2d, det_b_px, det_b_3d, timestamp_ms=2
        )

        out_a = p_ext.process_detection(raw_a, (720, 1280), -1e308)
        out_b = p_ext.process_detection(raw_b, (720, 1280), 1e308)
        for o in (out_a, out_b):
            assert math.isfinite(o.pinch_dist_3d_m)
            assert math.isfinite(o.pinch_ratio)
            assert 0.0 <= o.pinch_progress <= 1.0
            assert math.isfinite(o.dwell_duration_sec)

    # Full end-to-end integration: RawHandDetector(fake_mp) -> TrackingPipeline.process()
    width, height = 640, 480
    sim0 = generate_simulated_hand_pose(t=0.5, width=width, height=height)
    sim1 = generate_simulated_hand_pose(t=0.5 + 1.0 / 60.0, width=width, height=height)
    fake_lm = _RecordingFakeLandmarker(
        [
            _make_fake_mp_result(sim0.landmarks_2d, sim0.world_landmarks_3d, "Right", 0.96),
            _make_fake_mp_result(sim1.landmarks_2d, sim1.world_landmarks_3d, "Right", 0.97),
        ]
    )
    raw_detector = RawHandDetector(landmarker=fake_lm)
    with TrackingPipeline(detector=raw_detector) as e2e_pipe:
        f0 = e2e_pipe.process(valid_frame, 1.0)
        f1 = e2e_pipe.process(valid_frame, 1.0 + 1.0 / 60.0)
        assert f0.tracking_status == TrackingStatus.MEASURED
        assert f1.tracking_status == TrackingStatus.MEASURED
        assert isinstance(f1.pose, HandPoseProtocol)
        assert f1.cursor_xy is not None
        assert f1.predicted_cursor_xy is not None
        assert f1.measured_cursor_xy is not None
    raw_detector.close()


# ---------------------------------------------------------------------------
# Architectural Boundary & Runtime Decoupling Tests
# ---------------------------------------------------------------------------

def test_python39_compatible_get_type_hints() -> None:
    """Type annotations must resolve cleanly with typing.get_type_hints() on Python 3.9+."""
    assert "world_landmarks_3d" in get_type_hints(Hand3DPose.__init__)
    assert "model_path" in get_type_hints(RawHandDetector.__init__)
    assert "frame_bgr" in get_type_hints(RawHandDetector.detect)
    assert "config" in get_type_hints(KalmanLandmarkEstimator.__init__)
    assert "dt" in get_type_hints(KalmanLandmarkEstimator.predict)
    assert "landmarks_pixel" in get_type_hints(KalmanLandmarkEstimator.correct)
    assert "dt" in get_type_hints(KalmanLandmarkEstimator.update)
    assert "config" in get_type_hints(TrackingPipeline.__init__)
    assert "frame_bgr" in get_type_hints(TrackingPipeline.process)
    assert "detection" in get_type_hints(TrackingPipeline.process_detection)
    assert "mode" in get_type_hints(TrackingPipeline.set_mode)
    assert "return" in get_type_hints(TrackingPipeline.reset)
    assert "return" in get_type_hints(TrackingPipeline.close)


def test_tracking_package_lazy_import_and_zero_legacy_imports() -> None:
    """
    1. Importing `Hand3DPose`, `KalmanLandmarkEstimator`, or `TrackingPipeline` in a fresh
       interpreter must NOT load mediapipe, cv2, or matplotlib (PEP 562 lazy loading).
    2. No file in `src/tracking/` may import `src.legacy_*`.
    """
    repo_root = Path(__file__).resolve().parent.parent

    # Runtime subprocess isolation check
    probe = (
        "import sys; "
        "from src.contracts import TrackingPipelineProtocol; "
        "from src.tracking import ("
        "    Hand3DPose, KalmanLandmarkEstimator, TrackingPipeline, "
        "    TrackingPipelineConfig, generate_simulated_hand_pose"
        "); "
        "pose = generate_simulated_hand_pose(0.5, 640, 480); "
        "est = KalmanLandmarkEstimator(); "
        "out = est.update(pose.landmarks_pixel, pose.world_landmarks_3d, 1/60); "
        "pipe = TrackingPipeline(detector=object()); "
        "assert isinstance(pipe, TrackingPipelineProtocol); "
        "forbidden = [m for m in ('mediapipe', 'cv2', 'matplotlib') if m in sys.modules]; "
        "assert not forbidden, f'Heavy modules eagerly loaded: {forbidden}'; "
        "assert pose.ref_scale >= 0.04 and out.landmarks_pixel is not None"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"

    # Static AST check across all files in src/tracking/
    tracking_dir = repo_root / "src" / "tracking"
    py_files = sorted(tracking_dir.glob("*.py"))
    assert py_files, "Expected Python modules in src/tracking/"

    pure_numpy_files = {"kinematics.py", "kalman_estimator.py", "pipeline.py"}
    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("src.legacy_"), (
                        f"Forbidden legacy import `{alias.name}` in {py_file.name}"
                    )
                    if py_file.name in pure_numpy_files:
                        assert alias.name not in {"mediapipe", "cv2", "matplotlib"}
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                assert "legacy_" not in module, (
                    f"Forbidden legacy import `{module}` in {py_file.name}"
                )
                if py_file.name in pure_numpy_files:
                    top_pkg = module.split(".")[0]
                    assert top_pkg not in {"mediapipe", "cv2", "matplotlib"}
