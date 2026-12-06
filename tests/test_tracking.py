"""
test_tracking.py - Unit & Regression Tests for Dev 1 (`src/tracking/`).

Covers Ticket [T03]:
- `Hand3DPose` compliance with `HandPoseProtocol`, defensive copying, NaN/Inf/collinear/overflow guards
- Orthonormal 3D basis (`basis_x`, `basis_y`, `basis_z`) & gimbal-lock-safe Euler angles
- Simulated pose generator (`generate_simulated_hand_pose`)
- `RawHandDetector` zero smoothing, monotonic timestamps (explicit & perf_counter), input validation,
  None-safe Category handling, owned vs. injected `close()`, and `RawHandDetection -> Hand3DPose` flow
- True runtime lazy-import decoupling (no MediaPipe/CV2/Matplotlib when importing kinematics)
- Python 3.9 `typing.get_type_hints()` compatibility and zero `src.legacy_*` imports
"""

from __future__ import annotations

import ast
import math
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from typing import Any, List, Optional, get_type_hints

import numpy as np
import pytest

from src.contracts import (
    HAND_CONNECTIONS,
    HandPoseProtocol,
    INDEX_MCP,
    INDEX_TIP,
    MIDDLE_MCP,
    PINKY_MCP,
    RING_DIP,
    RING_MCP,
    RING_PIP,
    THUMB_TIP,
    WRIST,
)
from src.tracking import (
    Hand3DPose,
    RawHandDetection,
    RawHandDetector,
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
# Architectural Boundary & Runtime Decoupling Tests
# ---------------------------------------------------------------------------

def test_python39_compatible_get_type_hints() -> None:
    """Type annotations must resolve cleanly with typing.get_type_hints() on Python 3.9+."""
    assert "world_landmarks_3d" in get_type_hints(Hand3DPose.__init__)
    assert "model_path" in get_type_hints(RawHandDetector.__init__)
    assert "frame_bgr" in get_type_hints(RawHandDetector.detect)


def test_tracking_package_lazy_import_and_zero_legacy_imports() -> None:
    """
    1. Importing `src.tracking.kinematics` in a fresh interpreter must NOT load
       mediapipe, cv2, or matplotlib (verifies PEP 562 lazy loading in __init__.py).
    2. No file in `src/tracking/` may import `src.legacy_*`.
    """
    repo_root = Path(__file__).resolve().parent.parent

    # Runtime subprocess isolation check
    probe = (
        "import sys; "
        "from src.tracking.kinematics import Hand3DPose, generate_simulated_hand_pose; "
        "pose = generate_simulated_hand_pose(0.5, 640, 480); "
        "forbidden = [m for m in ('mediapipe', 'cv2', 'matplotlib') if m in sys.modules]; "
        "assert not forbidden, f'Heavy modules eagerly loaded: {forbidden}'; "
        "assert pose.ref_scale >= 0.04"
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

    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("src.legacy_"), (
                        f"Forbidden legacy import `{alias.name}` in {py_file.name}"
                    )
                    if py_file.name == "kinematics.py":
                        assert alias.name not in {"mediapipe", "cv2", "matplotlib"}
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                assert "legacy_" not in module, (
                    f"Forbidden legacy import `{module}` in {py_file.name}"
                )
                if py_file.name == "kinematics.py":
                    top_pkg = module.split(".")[0]
                    assert top_pkg not in {"mediapipe", "cv2", "matplotlib"}
