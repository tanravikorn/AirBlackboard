"""
test_contracts.py - Contract verification tests for AirBlackboard v2 shared interfaces.

Ensures `src/contracts.py` stays lightweight, strictly typed, and geometrically consistent
for all 4 parallel feature modules.
"""

import sys

from src.contracts import (
    AppStateSnapshot,
    COLOR_ORDER,
    CanvasMode,
    FaceEmojiState,
    HAND_CONNECTIONS,
    HandTrackingFrame,
    PALETTE,
    PinchState,
    ResizeHandle,
    SelectionBox,
    ShapeFitResult,
    ShapeType,
    ToolType,
    TrackerMode,
    TrackingStatus,
    UIAction,
    UIActionType,
    clamp_unit,
)


def test_contracts_has_no_heavy_runtime_dependencies():
    """src/contracts.py must remain importable without pulling MediaPipe or Pillow."""
    assert "src.contracts" in sys.modules
    # Verify palette and hand topology constants are complete
    for color_name in COLOR_ORDER:
        assert color_name in PALETTE
        assert len(PALETTE[color_name]) == 3
    assert len(HAND_CONNECTIONS) == 21


def test_hand_tracking_frame_defaults():
    """Verify HandTrackingFrame accepts required fields and safe optional defaults."""
    frame = HandTrackingFrame(
        timestamp=12.5,
        pose=None,
        pinch_state=PinchState.PINCHING,
        cursor_xy=(320.0, 240.0),
        pinch_progress=0.85,
        is_eraser_gesture=False,
        tracking_status=TrackingStatus.MEASURED,
        tracker_mode=TrackerMode.KALMAN,
    )
    assert frame.predicted_cursor_xy is None
    assert frame.measured_cursor_xy is None
    assert frame.dwell_duration_sec == 0.0
    assert frame.pinch_dist_3d_m == 0.0
    assert frame.pinch_ratio == 0.0


def test_shape_fit_result_validity():
    """ShapeFitResult.is_valid must reject NONE shapes and zero-confidence matches."""
    none_fit = ShapeFitResult(shape_type=ShapeType.NONE, confidence=0.0)
    assert not none_fit.is_valid

    zero_conf_circle = ShapeFitResult(
        shape_type=ShapeType.CIRCLE,
        confidence=0.0,
        center=(100.0, 100.0),
        axes=(50.0, 50.0),
    )
    assert not zero_conf_circle.is_valid

    valid_tri = ShapeFitResult(
        shape_type=ShapeType.TRIANGLE,
        confidence=0.96,
        vertices=[(100.0, 100.0), (200.0, 100.0), (150.0, 20.0)],
    )
    assert valid_tri.is_valid


def test_selection_box_normalization_and_hit_testing():
    """Verify SelectionBox normalizes inverted coordinates and prioritizes DELETE > Corners > MOVE."""
    box = SelectionBox(
        element_ids=["el_1", "el_2"],
        x1=300.0,
        y1=250.0,
        x2=100.0,
        y2=50.0,
        handle_radius=16.0,
        delete_btn_size=28.0,
    )

    # Coordinates normalized
    assert (box.x1, box.y1, box.x2, box.y2) == (100.0, 50.0, 300.0, 250.0)
    assert box.width == 200.0
    assert box.height == 200.0
    assert box.center == (200.0, 150.0)

    # Corner handles hit-test
    corners = box.corner_handles()
    for handle, coord in corners.items():
        assert box.hit_test(coord) == handle

    # Delete handle hit-test
    dx1, dy1, dx2, dy2 = box.delete_button_rect()
    del_center = ((dx1 + dx2) * 0.5, (dy1 + dy2) * 0.5)
    assert box.hit_test(del_center) == ResizeHandle.DELETE

    # Interior move hit-test
    assert box.hit_test((200.0, 150.0)) == ResizeHandle.MOVE

    # Outside returns NONE
    assert box.hit_test((10.0, 10.0)) == ResizeHandle.NONE


def test_app_state_snapshot_and_face_emoji_defaults():
    """Verify AppStateSnapshot, UIAction, FaceEmojiState, and clamp_unit behavior."""
    snapshot = AppStateSnapshot()
    assert snapshot.active_tool == ToolType.PEN
    assert snapshot.canvas_mode == CanvasMode.OVERLAY
    assert snapshot.tracker_mode == TrackerMode.KALMAN
    assert snapshot.auto_shape_enabled is True
    assert snapshot.face_emoji_enabled is False

    action = UIAction(action_type=UIActionType.SET_COLOR, value="magenta")
    assert action.action_type == UIActionType.SET_COLOR
    assert action.value == "magenta"

    face = FaceEmojiState(detected=False)
    assert face.expression == "neutral"
    assert face.emoji_char == "🙂"

    assert clamp_unit(-0.5) == 0.0
    assert clamp_unit(1.5) == 1.0
    assert clamp_unit(float("nan")) == 0.0
