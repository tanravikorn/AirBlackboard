"""
test_ui_capture_face.py - Dev 4 unit tests (UI, Capture, Face Emoji).

[T16] Clean Composite PNG exporter (zero HUD) + instant / 3 s countdown capture,
shutter flash and toast.
[T17] Air-Toolbar v2: responsive layout, hover-dwell / pinch-tap -> UIAction.
[T18] HUD & telemetry renderer: skeleton, gimbal, lasso / SelectionBox handles,
Hold-to-Snap ring, Predict-vs-Measured debug overlay, capture feedback.
[T20] Pillow colour emoji renderer: OS font detection, LRU bitmap cache,
roll rotation, border-safe compositing, OpenCV vector fallback.
[T21] FaceEmojiEngine: blendshape -> emoji mapper, eye geometry, frame-skip
budget, graceful degradation without the model, plus end-to-end Dev 4 checks.
[T19] run.py integration: AirBlackboardApp frame step, tool dispatch, hotkeys,
Clean Capture before HUD, headless --demo / --synthetic runs.

All timing APIs take an explicit `now` / `timestamp` (seconds) so tests are fully
deterministic and nothing ever sleeps.
"""

from __future__ import annotations

import ast
from datetime import datetime
import inspect
import itertools
import logging
import math
import os
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from src.capture import (
    CaptureController,
    CaptureCountdown,
    CleanCaptureExporter,
    ToastNotifier,
)
from src.contracts import (
    COLOR_ORDER,
    PALETTE,
    AppStateSnapshot,
    CanvasMode,
    CaptureExporterProtocol,
    FaceEmojiProtocol,
    FaceEmojiState,
    HandTrackingFrame,
    PinchState,
    ResizeHandle,
    SelectionBox,
    ToolType,
    TrackerMode,
    TrackingStatus,
    UIAction,
    UIActionType,
)
from src.face import (
    EXPRESSION_EMOJI,
    FaceEmojiEngine,
    PillowEmojiRenderer,
    face_geometry,
    find_emoji_font,
    map_blendshapes,
)
import src.face.face_emoji as face_module
import src.face.emoji_renderer as emoji_module
from src.ui import AirToolbar, HUDOverlay
import src.ui.hud as hud_module
import src.ui.toolbar as toolbar_module

H, W = 48, 64


def _camera(value: tuple = (10, 20, 30)) -> np.ndarray:
    frame = np.empty((H, W, 3), dtype=np.uint8)
    frame[:] = value
    return frame


def _layer(bgr: tuple = (0, 0, 0), alpha: int = 0) -> np.ndarray:
    layer = np.zeros((H, W, 4), dtype=np.uint8)
    layer[..., :3] = bgr
    layer[..., 3] = alpha
    return layer


class _FixedClock:
    """Deterministic wall-clock stand-in for filename generation."""

    def __init__(self, dt: datetime) -> None:
        self.dt = dt

    def __call__(self) -> datetime:
        return self.dt


# ---------------------------------------------------------------------------
# [T16] CleanCaptureExporter.compose_clean_frame
# ---------------------------------------------------------------------------

def test_exporter_satisfies_contract_protocol() -> None:
    assert isinstance(CleanCaptureExporter(), CaptureExporterProtocol)


def test_compose_accepts_only_clean_layers() -> None:
    """Clean Capture Invariant: no toolbar/skeleton/selection/HUD parameter may exist."""
    params = list(inspect.signature(CleanCaptureExporter.compose_clean_frame).parameters)
    assert params == ["self", "camera_bgr", "drawing_bgra", "emoji_layer_bgra"]


def test_transparent_drawing_returns_camera_copy() -> None:
    cam = _camera()
    out = CleanCaptureExporter().compose_clean_frame(cam, _layer(alpha=0))
    assert out.dtype == np.uint8
    assert out.shape == (H, W, 3)
    assert np.array_equal(out, cam)
    assert out is not cam
    assert not np.shares_memory(out, cam)


def test_opaque_drawing_replaces_camera_pixels() -> None:
    cam = _camera()
    drawing = _layer()
    drawing[5:10, 5:10] = (255, 230, 0, 255)
    out = CleanCaptureExporter().compose_clean_frame(cam, drawing)
    assert np.all(out[5:10, 5:10] == (255, 230, 0))
    assert np.all(out[20:, 20:] == (10, 20, 30))


def test_partial_alpha_blends_layers() -> None:
    cam = _camera((0, 0, 0))
    drawing = _layer((200, 100, 50), alpha=128)
    out = CleanCaptureExporter().compose_clean_frame(cam, drawing)
    expected = np.array([200, 100, 50], dtype=np.float64) * 128 / 255
    assert np.all(np.abs(out.reshape(-1, 3).astype(np.float64) - expected) <= 1.0)


def test_drawing_is_composited_above_emoji() -> None:
    cam = _camera()
    emoji = _layer((0, 0, 255), alpha=255)
    drawing = _layer()
    drawing[0:4, 0:4] = (255, 0, 0, 255)
    out = CleanCaptureExporter().compose_clean_frame(cam, drawing, emoji)
    assert np.all(out[0:4, 0:4] == (255, 0, 0))   # drawing wins where both exist
    assert np.all(out[10:, 10:] == (0, 0, 255))   # emoji covers camera elsewhere


def test_output_matches_camera_dimensions() -> None:
    cam = np.zeros((720, 1280, 3), np.uint8)
    out = CleanCaptureExporter().compose_clean_frame(cam, np.zeros((720, 1280, 4), np.uint8))
    assert out.shape == cam.shape


def test_none_emoji_equals_transparent_emoji() -> None:
    cam = _camera()
    drawing = _layer((1, 2, 3), alpha=90)
    exporter = CleanCaptureExporter()
    assert np.array_equal(
        exporter.compose_clean_frame(cam, drawing, None),
        exporter.compose_clean_frame(cam, drawing, _layer(alpha=0)),
    )


def test_compose_does_not_mutate_inputs() -> None:
    cam = _camera()
    drawing = _layer((9, 9, 9), alpha=200)
    emoji = _layer((7, 7, 7), alpha=100)
    cam0, drawing0, emoji0 = cam.copy(), drawing.copy(), emoji.copy()
    CleanCaptureExporter().compose_clean_frame(cam, drawing, emoji)
    assert np.array_equal(cam, cam0)
    assert np.array_equal(drawing, drawing0)
    assert np.array_equal(emoji, emoji0)


@pytest.mark.parametrize(
    "camera, drawing, emoji",
    [
        (np.zeros((H, W, 3), np.uint8), np.zeros((H + 1, W, 4), np.uint8), None),
        (np.zeros((H, W, 3), np.uint8), np.zeros((H, W, 3), np.uint8), None),
        (np.zeros((H, W, 4), np.uint8), np.zeros((H, W, 4), np.uint8), None),
        (np.zeros((H, W, 3), np.float32), np.zeros((H, W, 4), np.uint8), None),
        (np.zeros((H, W, 3), np.uint8), np.zeros((H, W, 4), np.uint8), np.zeros((H, W, 3), np.uint8)),
    ],
)
def test_compose_rejects_invalid_layers(camera, drawing, emoji) -> None:
    with pytest.raises(ValueError):
        CleanCaptureExporter().compose_clean_frame(camera, drawing, emoji)


# ---------------------------------------------------------------------------
# [T16] CleanCaptureExporter.save_png
# ---------------------------------------------------------------------------

def test_save_png_writes_lossless_file_with_timestamp_name(tmp_path) -> None:
    clock = _FixedClock(datetime(2026, 12, 5, 14, 30, 0, 123000))
    exporter = CleanCaptureExporter(clock=clock)
    img = np.random.default_rng(0).integers(0, 256, (H, W, 3), dtype=np.uint8)
    out_dir = tmp_path / "nested" / "captures"

    path = exporter.save_png(img, str(out_dir))

    assert os.path.basename(path) == "airblackboard_20261205_143000.png"
    assert os.path.isfile(path)
    assert np.array_equal(cv2.imread(path, cv2.IMREAD_UNCHANGED), img)


def test_save_png_never_overwrites_existing_capture(tmp_path) -> None:
    exporter = CleanCaptureExporter(clock=_FixedClock(datetime(2026, 1, 1)))
    img = _camera()
    first = exporter.save_png(img, str(tmp_path))
    second = exporter.save_png(img, str(tmp_path))
    assert first != second
    assert os.path.isfile(first) and os.path.isfile(second)
    assert os.path.basename(second) == "airblackboard_20260101_000000_1.png"


def test_save_png_rejects_non_bgr_image(tmp_path) -> None:
    with pytest.raises(ValueError):
        CleanCaptureExporter().save_png(np.zeros((H, W, 4), np.uint8), str(tmp_path))


# ---------------------------------------------------------------------------
# [T16] CaptureCountdown
# ---------------------------------------------------------------------------

def test_countdown_idle_by_default() -> None:
    cd = CaptureCountdown()
    assert not cd.is_active
    assert cd.remaining(0.0) is None
    assert cd.update(100.0) is False


def test_countdown_fires_exactly_once_after_three_seconds() -> None:
    cd = CaptureCountdown(duration_sec=3.0)
    assert cd.start(10.0) is True
    assert cd.is_active
    assert cd.remaining(11.0) == pytest.approx(2.0)
    assert cd.update(12.99) is False
    assert cd.update(13.0) is True
    assert not cd.is_active
    assert cd.remaining(13.5) is None
    assert cd.update(14.0) is False


def test_countdown_remaining_never_negative() -> None:
    cd = CaptureCountdown(duration_sec=3.0)
    cd.start(0.0)
    assert cd.remaining(5.0) == 0.0


def test_countdown_restart_while_active_is_ignored() -> None:
    cd = CaptureCountdown(duration_sec=3.0)
    cd.start(0.0)
    assert cd.start(2.0) is False
    assert cd.update(3.0) is True


def test_countdown_cancel() -> None:
    cd = CaptureCountdown()
    cd.start(0.0)
    cd.cancel()
    assert not cd.is_active
    assert cd.update(10.0) is False


def test_countdown_rejects_non_positive_duration() -> None:
    with pytest.raises(ValueError):
        CaptureCountdown(duration_sec=0.0)


# ---------------------------------------------------------------------------
# [T16] ToastNotifier
# ---------------------------------------------------------------------------

def test_toast_shows_then_expires_after_default_2_5_seconds() -> None:
    toast = ToastNotifier()
    assert toast.current(0.0) is None
    toast.show("Saved", now=5.0)
    assert toast.current(7.4) == "Saved"
    assert toast.current(7.5) is None


def test_toast_new_message_replaces_old_and_custom_duration() -> None:
    toast = ToastNotifier(default_duration_sec=2.0)
    toast.show("first", now=0.0)
    toast.show("second", now=1.0, duration_sec=0.5)
    assert toast.current(1.2) == "second"
    assert toast.current(1.5) is None


def test_toast_clear() -> None:
    toast = ToastNotifier()
    toast.show("x", now=0.0)
    toast.clear()
    assert toast.current(0.1) is None


# ---------------------------------------------------------------------------
# [T16] CaptureController (countdown -> clean capture -> toast)
# ---------------------------------------------------------------------------

def test_controller_full_capture_flow(tmp_path) -> None:
    exporter = CleanCaptureExporter(clock=_FixedClock(datetime(2026, 12, 5, 9, 0, 0)))
    ctrl = CaptureController(exporter=exporter, output_dir=str(tmp_path), countdown_sec=3.0)

    assert ctrl.request(0.0) is True
    assert ctrl.countdown_remaining(1.0) == pytest.approx(2.0)
    assert ctrl.poll(2.0) is False
    assert ctrl.poll(3.0) is True

    drawing = _layer((255, 255, 255), alpha=255)
    path = ctrl.capture(_camera(), drawing, None, now=3.0)

    assert path is not None and os.path.isfile(path)
    assert np.all(cv2.imread(path) == 255)
    assert ctrl.countdown_remaining(3.0) is None
    msg = ctrl.toast_message(3.5)
    assert msg is not None and os.path.basename(path) in msg


def test_controller_reports_failure_via_toast(tmp_path) -> None:
    blocker = tmp_path / "not_a_dir"
    blocker.write_text("file blocks directory creation")
    ctrl = CaptureController(output_dir=str(blocker / "captures"))

    path = ctrl.capture(_camera(), _layer(), None, now=0.0)

    assert path is None
    msg = ctrl.toast_message(0.1)
    assert msg is not None and "fail" in msg.lower()
    assert ctrl.flash_alpha(0.0) == 0.0  # no shutter flash for a failed save


def test_controller_instant_capture_fires_on_next_poll(tmp_path) -> None:
    ctrl = CaptureController(output_dir=str(tmp_path))
    assert ctrl.poll(0.0) is False
    ctrl.request_instant()
    assert ctrl.countdown_remaining(0.0) is None
    assert ctrl.poll(0.0) is True
    assert ctrl.poll(0.0) is False


def test_controller_instant_capture_overrides_running_countdown(tmp_path) -> None:
    ctrl = CaptureController(output_dir=str(tmp_path))
    ctrl.request(0.0)
    ctrl.request_instant()
    assert ctrl.poll(1.0) is True
    ctrl.capture(_camera(), _layer(), None, now=1.0)
    assert ctrl.countdown_remaining(1.0) is None
    assert ctrl.poll(5.0) is False  # cancelled countdown never fires a second shot


def test_controller_flash_decays_non_blocking(tmp_path) -> None:
    ctrl = CaptureController(output_dir=str(tmp_path), flash_sec=0.4)
    assert ctrl.flash_alpha(0.0) == 0.0

    ctrl.capture(_camera(), _layer(), None, now=10.0)

    assert ctrl.flash_alpha(10.0) == pytest.approx(1.0)
    assert ctrl.flash_alpha(10.2) == pytest.approx(0.5)
    assert 0.0 <= ctrl.flash_alpha(10.39) < 0.1
    assert ctrl.flash_alpha(10.4) == 0.0
    assert ctrl.flash_alpha(99.0) == 0.0


# ---------------------------------------------------------------------------
# [T17] AirToolbar - layout
# ---------------------------------------------------------------------------

HOVER = PinchState.HOVER

EXPECTED_ACTIONS = {
    **{f"color_{name}": UIAction(UIActionType.SET_COLOR, name) for name in COLOR_ORDER},
    "tool_pen": UIAction(UIActionType.SET_TOOL, ToolType.PEN),
    "tool_eraser": UIAction(UIActionType.SET_TOOL, ToolType.ERASER),
    "tool_lasso": UIAction(UIActionType.SET_TOOL, ToolType.LASSO),
    "brush_dec": UIAction(UIActionType.BRUSH_DEC),
    "brush_inc": UIAction(UIActionType.BRUSH_INC),
    "toggle_shape": UIAction(UIActionType.TOGGLE_AUTO_SHAPE),
    "toggle_emoji": UIAction(UIActionType.TOGGLE_FACE_EMOJI),
    "undo": UIAction(UIActionType.UNDO),
    "redo": UIAction(UIActionType.REDO),
    "clear": UIAction(UIActionType.CLEAR),
    "save": UIAction(UIActionType.CAPTURE_SAVE),
    "mode": UIAction(UIActionType.TOGGLE_CANVAS_MODE),
}


def _center(tb: AirToolbar, key: str) -> tuple:
    x1, y1, x2, y2 = tb.button(key).rect
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


def test_toolbar_has_all_v2_buttons_with_exact_payloads() -> None:
    tb = AirToolbar(1280, 720)
    assert {b.key for b in tb.buttons} == set(EXPECTED_ACTIONS)
    for key, expected in EXPECTED_ACTIONS.items():
        assert tb.button(key).action == expected
    labels = [tb.button(k).label for k in ("tool_pen", "tool_eraser", "tool_lasso",
                                          "toggle_shape", "toggle_emoji", "undo",
                                          "redo", "clear", "save", "mode")]
    assert labels == ["Pen", "Eraser", "Lasso", "Shape", "Emoji",
                      "Undo", "Redo", "Clear", "Save", "Mode"]
    color_keys = [b.key for b in tb.buttons if b.key.startswith("color_")]
    assert color_keys == [f"color_{n}" for n in COLOR_ORDER]


@pytest.mark.parametrize("width, height", [(1280, 720), (960, 540), (640, 360)])
def test_toolbar_layout_no_overlap_or_clipping(width: int, height: int) -> None:
    tb = AirToolbar(width, height)
    rects = [b.rect for b in tb.buttons]

    for x1, y1, x2, y2 in rects:
        assert 0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height

    for (ax1, ay1, ax2, ay2), (bx1, by1, bx2, by2) in itertools.combinations(rects, 2):
        overlap = ax1 < bx2 and bx1 < ax2 and ay1 < by2 and by1 < ay2
        assert not overlap

    for b in tb.buttons:
        if b.label:
            (tw, th), _ = cv2.getTextSize(b.label, cv2.FONT_HERSHEY_SIMPLEX, tb.font_scale, 1)
            x1, y1, x2, y2 = b.rect
            assert tw < x2 - x1 and th < y2 - y1, f"label {b.label!r} clipped"

    assert tb.toolbar_rect[3] <= 0.25 * height  # leaves the canvas usable


def test_toolbar_uses_single_row_at_1280_and_960() -> None:
    for width, height in [(1280, 720), (960, 540)]:
        tb = AirToolbar(width, height)
        assert len({b.rect[1] for b in tb.buttons}) == 1


def test_small_window_wraps_to_two_rows_with_hittable_buttons() -> None:
    tb = AirToolbar(640, 360)
    assert len({b.rect[1] for b in tb.buttons}) == 2
    assert min(b.rect[3] - b.rect[1] for b in tb.buttons) >= 28  # px, finger-sized


def test_toolbar_resize_relayouts() -> None:
    tb = AirToolbar(1280, 720)
    tb.resize(960, 540)
    assert max(b.rect[2] for b in tb.buttons) <= 960


# ---------------------------------------------------------------------------
# [T17] AirToolbar - touchless interaction
# ---------------------------------------------------------------------------

def test_hover_dwell_fires_once_after_0_7s() -> None:
    tb = AirToolbar(1280, 720)
    pt = _center(tb, "save")
    assert tb.update(pt, HOVER, 0.0) is None
    assert tb.hover_progress == pytest.approx(0.0)
    assert tb.update(pt, HOVER, 0.35) is None
    assert tb.hover_progress == pytest.approx(0.5)
    assert tb.update(pt, HOVER, 0.69) is None
    assert tb.update(pt, HOVER, 0.70) == UIAction(UIActionType.CAPTURE_SAVE)
    # Keep hovering for a long time: never fires again
    for i in range(1, 60):
        assert tb.update(pt, HOVER, 0.70 + i * 0.1) is None
    assert tb.hover_progress == 0.0


def test_dwell_rearms_after_leaving_button() -> None:
    tb = AirToolbar(1280, 720)
    pt = _center(tb, "brush_inc")
    tb.update(pt, HOVER, 0.0)
    assert tb.update(pt, HOVER, 0.7) is not None
    assert tb.update((640.0, 500.0), HOVER, 0.8) is None  # leave toolbar
    assert tb.update(pt, HOVER, 0.9) is None              # dwell restarts
    assert tb.update(pt, HOVER, 1.59) is None
    assert tb.update(pt, HOVER, 1.6) == UIAction(UIActionType.BRUSH_INC)


def test_moving_to_another_button_restarts_dwell() -> None:
    tb = AirToolbar(1280, 720)
    tb.update(_center(tb, "undo"), HOVER, 0.0)
    tb.update(_center(tb, "undo"), HOVER, 0.5)
    redo = _center(tb, "redo")
    assert tb.update(redo, HOVER, 0.6) is None
    assert tb.update(redo, HOVER, 1.0) is None
    assert tb.update(redo, HOVER, 1.3) == UIAction(UIActionType.REDO)


def test_pinch_tap_fires_instantly() -> None:
    tb = AirToolbar(1280, 720)
    pt = _center(tb, "tool_lasso")
    assert tb.update(pt, PinchState.PINCH_START, 5.0) == UIAction(UIActionType.SET_TOOL, ToolType.LASSO)


def test_pinch_tap_debounce_and_no_dwell_double_fire() -> None:
    tb = AirToolbar(1280, 720)
    pt = _center(tb, "brush_inc")
    assert tb.update(pt, PinchState.PINCH_START, 0.0) is not None
    assert tb.update(pt, PinchState.PINCHING, 0.1) is None
    assert tb.update(pt, PinchState.PINCH_STOP, 0.2) is None
    assert tb.update(pt, PinchState.PINCH_START, 0.3) is None   # < 0.35 s debounce
    assert tb.update(pt, PinchState.PINCH_STOP, 0.4) is None
    # Still hovering well past 0.7 s after the tap: dwell must not re-fire
    assert tb.update(pt, HOVER, 1.5) is None
    # Deliberate second tap after debounce works (repeat "+")
    assert tb.update(pt, PinchState.PINCH_START, 1.6) == UIAction(UIActionType.BRUSH_INC)


def test_debounce_applies_across_buttons() -> None:
    tb = AirToolbar(1280, 720)
    assert tb.update(_center(tb, "undo"), PinchState.PINCH_START, 0.0) is not None
    assert tb.update(_center(tb, "redo"), PinchState.PINCH_START, 0.2) is None
    assert tb.update(_center(tb, "redo"), PinchState.PINCH_START, 0.4) is not None


def test_dwell_does_not_fire_while_pinching() -> None:
    """Dragging a stroke into the toolbar must not trigger buttons."""
    tb = AirToolbar(1280, 720)
    pt = _center(tb, "clear")
    for i in range(20):
        assert tb.update(pt, PinchState.PINCHING, i * 0.1) is None
    assert tb.hover_progress == 0.0


def test_pinch_start_outside_buttons_does_nothing() -> None:
    tb = AirToolbar(1280, 720)
    assert tb.update((640.0, 500.0), PinchState.PINCH_START, 0.0) is None
    assert tb.update(None, PinchState.PINCH_START, 0.1) is None


def test_lost_cursor_resets_hover() -> None:
    tb = AirToolbar(1280, 720)
    pt = _center(tb, "mode")
    tb.update(pt, HOVER, 0.0)
    tb.update(pt, HOVER, 0.5)
    tb.update(None, HOVER, 0.6)
    assert not tb.is_cursor_over_toolbar
    assert tb.update(pt, HOVER, 0.7) is None
    assert tb.update(pt, HOVER, 1.39) is None
    assert tb.update(pt, HOVER, 1.4) == UIAction(UIActionType.TOGGLE_CANVAS_MODE)


def test_every_button_emits_its_payload_via_pinch() -> None:
    tb = AirToolbar(1280, 720)
    for i, (key, expected) in enumerate(EXPECTED_ACTIONS.items()):
        got = tb.update(_center(tb, key), PinchState.PINCH_START, i * 1.0)
        assert got == expected, key


def test_emitted_action_is_a_fresh_object() -> None:
    tb = AirToolbar(1280, 720)
    got = tb.update(_center(tb, "color_red"), PinchState.PINCH_START, 0.0)
    got.value = "hacked"
    assert tb.button("color_red").action.value == "red"


def test_is_cursor_over_toolbar() -> None:
    tb = AirToolbar(1280, 720)
    x1, y1, x2, y2 = tb.button("color_cyan").rect
    gap_pt = (x2 + 1.0, (y1 + y2) / 2.0)  # between buttons still counts
    tb.update(gap_pt, HOVER, 0.0)
    assert tb.is_cursor_over_toolbar
    tb.update((640.0, tb.toolbar_rect[3] + 5.0), HOVER, 0.1)
    assert not tb.is_cursor_over_toolbar


def test_disabled_undo_redo_never_fire() -> None:
    tb = AirToolbar(1280, 720)
    frame = np.zeros((720, 1280, 3), np.uint8)
    tb.draw(frame, AppStateSnapshot(can_undo=False, can_redo=False))
    for key in ("undo", "redo"):
        pt = _center(tb, key)
        assert tb.update(pt, PinchState.PINCH_START, 0.0) is None
        assert tb.update(pt, HOVER, 0.5) is None
        assert tb.update(pt, HOVER, 2.0) is None
    tb.draw(frame, AppStateSnapshot(can_undo=True, can_redo=False))
    assert tb.update(_center(tb, "undo"), PinchState.PINCH_START, 3.0) == UIAction(UIActionType.UNDO)


# ---------------------------------------------------------------------------
# [T17] AirToolbar - rendering
# ---------------------------------------------------------------------------

def _region(frame: np.ndarray, rect: tuple) -> np.ndarray:
    x1, y1, x2, y2 = rect
    return frame[y1:y2, x1:x2]


def _render(state: AppStateSnapshot, size=(1280, 720)) -> tuple:
    w, h = size
    tb = AirToolbar(w, h)
    frame = np.full((h, w, 3), 90, np.uint8)
    out = tb.draw(frame, state)
    return tb, out


def test_draw_only_touches_toolbar_band() -> None:
    tb, out = _render(AppStateSnapshot())
    assert out.shape == (720, 1280, 3) and out.dtype == np.uint8
    band_bottom = tb.toolbar_rect[3]
    assert np.all(out[band_bottom:] == 90)
    assert not np.all(out[:band_bottom] == 90)


def test_draw_highlights_active_tool() -> None:
    tb, pen = _render(AppStateSnapshot(active_tool=ToolType.PEN))
    _, lasso = _render(AppStateSnapshot(active_tool=ToolType.LASSO))
    for key in ("tool_pen", "tool_lasso"):
        r = tb.button(key).rect
        assert not np.array_equal(_region(pen, r), _region(lasso, r))
    r = tb.button("tool_eraser").rect
    assert np.array_equal(_region(pen, r), _region(lasso, r))


def test_draw_highlights_active_color() -> None:
    tb, cyan = _render(AppStateSnapshot(active_color_name="cyan"))
    _, red = _render(AppStateSnapshot(active_color_name="red"))
    assert not np.array_equal(_region(cyan, tb.button("color_cyan").rect),
                              _region(red, tb.button("color_cyan").rect))
    assert np.array_equal(_region(cyan, tb.button("color_green").rect),
                          _region(red, tb.button("color_green").rect))


def test_draw_shows_toggle_states() -> None:
    tb, on = _render(AppStateSnapshot(auto_shape_enabled=True, face_emoji_enabled=True))
    _, off = _render(AppStateSnapshot(auto_shape_enabled=False, face_emoji_enabled=False))
    for key in ("toggle_shape", "toggle_emoji"):
        r = tb.button(key).rect
        assert not np.array_equal(_region(on, r), _region(off, r))


def test_draw_dims_disabled_undo_redo() -> None:
    tb, enabled = _render(AppStateSnapshot(can_undo=True, can_redo=True))
    _, disabled = _render(AppStateSnapshot(can_undo=False, can_redo=False))
    for key in ("undo", "redo"):
        r = tb.button(key).rect
        assert _region(disabled, r).mean() < _region(enabled, r).mean()


def test_draw_shows_hover_progress() -> None:
    tb = AirToolbar(1280, 720)
    state = AppStateSnapshot()
    idle = tb.draw(np.full((720, 1280, 3), 90, np.uint8), state)
    pt = _center(tb, "clear")
    tb.update(pt, HOVER, 0.0)
    tb.update(pt, HOVER, 0.35)
    hovering = tb.draw(np.full((720, 1280, 3), 90, np.uint8), state)
    r = tb.button("clear").rect
    assert not np.array_equal(_region(idle, r), _region(hovering, r))


def test_draw_relayouts_to_frame_size() -> None:
    tb = AirToolbar(1280, 720)
    tb.draw(np.zeros((540, 960, 3), np.uint8), AppStateSnapshot())
    assert max(b.rect[2] for b in tb.buttons) <= 960


def test_toolbar_has_no_scene_or_legacy_dependency() -> None:
    tree = ast.parse(inspect.getsource(toolbar_module))
    modules = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module)
    assert not any("legacy" in m or "scene" in m for m in modules), modules


# ===========================================================================
# [T18] HUD & Telemetry Renderer
# ===========================================================================

HW, HH = 1280, 720


class _FakePose:
    """Minimal object satisfying the HandPoseProtocol attributes the HUD reads."""

    def __init__(self, offset=(500.0, 300.0)) -> None:
        ox, oy = offset
        angles = np.linspace(-1.2, 1.2, 21)
        radii = np.linspace(20.0, 120.0, 21)
        self.landmarks_pixel = np.stack(
            [ox + radii * np.sin(angles), oy - radii * np.cos(angles)], axis=1
        )
        self.landmarks_2d = np.zeros((21, 3))
        self.world_landmarks_3d = np.zeros((21, 3))
        self.thumb_tip_2d = self.landmarks_pixel[4].copy()
        self.index_tip_2d = self.landmarks_pixel[8].copy()
        self.middle_tip_2d = self.landmarks_pixel[12].copy()
        self.thumb_tip_3d = self.index_tip_3d = self.middle_tip_3d = np.zeros(3)
        self.handedness, self.confidence, self.ref_scale = "Right", 0.9, 0.08
        self.basis_x = np.array([1.0, 0.0, 0.0])
        self.basis_y = np.array([0.0, 1.0, 0.0])
        self.basis_z = np.array([0.0, 0.0, 1.0])
        self.pitch_deg, self.yaw_deg, self.roll_deg = 12.5, -30.0, 4.0


def _tracking(**overrides) -> HandTrackingFrame:
    values = dict(
        timestamp=1.0,
        pose=None,
        pinch_state=PinchState.HOVER,
        cursor_xy=None,
        pinch_progress=0.0,
        is_eraser_gesture=False,
        tracking_status=TrackingStatus.MEASURED,
        tracker_mode=TrackerMode.KALMAN,
    )
    values.update(overrides)
    return HandTrackingFrame(**values)


def _blank() -> np.ndarray:
    return np.zeros((HH, HW, 3), dtype=np.uint8)


def _changed(before: np.ndarray, after: np.ndarray) -> np.ndarray:
    return np.any(before != after, axis=2)


def _hud_render(tracking=None, state=None, **kwargs):
    hud = HUDOverlay()
    frame = _blank()
    out = hud.draw(frame, tracking, state or AppStateSnapshot(), **kwargs)
    return hud, frame, out


# --- Decoupling ------------------------------------------------------------

def test_hud_has_no_cross_module_dependency() -> None:
    tree = ast.parse(inspect.getsource(hud_module))
    modules = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module)
    src_modules = {m for m in modules if m.startswith("src")}
    assert src_modules == {"src.contracts"}, src_modules


def test_hud_draw_is_in_place_and_idle_touches_only_status_bar() -> None:
    hud, frame, out = _hud_render()
    assert out is frame
    changed = _changed(_blank(), frame)
    bar_top = HH - hud.status_bar_height
    assert changed[bar_top:].any()
    assert not changed[:bar_top].any()


def test_hud_tolerates_missing_cursor_and_pose() -> None:
    _hud_render(_tracking(tracking_status=TrackingStatus.LOST),
                AppStateSnapshot(show_debug_overlay=True))


# --- SelectionBox & handles ----------------------------------------------

@pytest.mark.parametrize(
    "coords", [(400, 250, 800, 500), (400.4, 250.6, 799.5, 500.5), (90.25, 120.75, 230.6, 260.3)]
)
def test_selection_handle_pixels_align_with_hit_test(coords) -> None:
    box = SelectionBox(["e1"], *coords)
    hud = HUDOverlay()
    frame = _blank()
    hud.draw_selection_box(frame, box, cursor_xy=None)

    corners = {ResizeHandle.TL, ResizeHandle.TR, ResizeHandle.BL, ResizeHandle.BR}
    ys, xs = np.nonzero(np.all(frame == hud_module.HANDLE_FILL, axis=2))
    assert len(xs) > 0
    for x, y in zip(xs, ys):
        assert box.hit_test((float(x), float(y))) in corners, (x, y)

    ys, xs = np.nonzero(np.all(frame == hud_module.DELETE_FILL, axis=2))
    assert len(xs) > 0
    for x, y in zip(xs, ys):
        assert box.hit_test((float(x), float(y))) is ResizeHandle.DELETE, (x, y)

    # Conversely every hit-test target is visibly rendered at its center.
    for hx, hy in box.corner_handles().values():
        assert np.array_equal(frame[round(hy), round(hx)], hud_module.HANDLE_FILL)
    dx1, dy1, dx2, dy2 = box.delete_button_rect()
    assert np.array_equal(frame[round(dy1) + 2, round(dx1) + 2], hud_module.DELETE_FILL)


def test_selection_handle_extent_matches_hit_radius() -> None:
    box = SelectionBox(["e1"], 400, 250, 800, 500)
    hud = HUDOverlay()
    frame = _blank()
    hud.draw_selection_box(frame, box, cursor_xy=None)
    r = box.handle_radius
    # Just inside the hit radius (diagonally outward) is still drawn ...
    inside = (int(400 - 0.65 * r), int(250 - 0.65 * r))
    assert frame[inside[1], inside[0]].any()
    # ... and just outside the hit radius (diagonally outward) is background.
    outside = (int(400 - 0.71 * r - 3), int(250 - 0.71 * r - 3))
    assert box.hit_test(outside) is ResizeHandle.NONE
    assert not frame[outside[1], outside[0]].any()


@pytest.mark.parametrize("handle", [ResizeHandle.TL, ResizeHandle.TR, ResizeHandle.BL, ResizeHandle.BR])
def test_hovered_handle_is_highlighted(handle) -> None:
    box = SelectionBox(["e1"], 400, 250, 800, 500)
    hud = HUDOverlay()
    frame = _blank()
    centers = box.corner_handles()
    hx, hy = centers[handle]
    hud.draw_selection_box(frame, box, cursor_xy=(hx + 3, hy + 3))
    for other, (ox, oy) in centers.items():
        expected = hud_module.HANDLE_HOVER if other is handle else hud_module.HANDLE_FILL
        assert np.array_equal(frame[int(oy), int(ox)], expected), other


def test_hovered_delete_button_is_highlighted() -> None:
    box = SelectionBox(["e1"], 400, 250, 800, 500)
    dx1, dy1, dx2, dy2 = box.delete_button_rect()
    hud = HUDOverlay()
    frame = _blank()
    hud.draw_selection_box(frame, box, cursor_xy=((dx1 + dx2) / 2, (dy1 + dy2) / 2))
    assert np.array_equal(frame[round(dy1) + 2, round(dx1) + 2], hud_module.DELETE_HOVER)


def test_selection_box_drawn_from_state() -> None:
    box = SelectionBox(["e1"], 400, 250, 800, 500)
    _, frame, _ = _hud_render(state=AppStateSnapshot(selection_box=box))
    assert np.array_equal(frame[250, 400], hud_module.HANDLE_FILL)


# --- Lasso -------------------------------------------------------------------

def test_lasso_is_dashed_closed_loop() -> None:
    pts = [(300.0, 200.0), (700.0, 200.0), (700.0, 500.0), (300.0, 500.0)]
    _, frame, _ = _hud_render(state=AppStateSnapshot(lasso_points=pts))
    top = frame[200, 310:690].any(axis=1)
    assert top.any() and not top.all()  # dashed: gaps between dashes
    closing = frame[210:490, 300].any(axis=1)  # last -> first segment
    assert closing.any()


def test_lasso_with_single_point_is_ignored() -> None:
    _hud_render(state=AppStateSnapshot(lasso_points=[(10.0, 10.0)]))


# --- Hold-to-Snap ring -------------------------------------------------------

def test_dwell_ring_progress_mapping() -> None:
    hud = HUDOverlay(dwell_ring_min_sec=0.15, snap_dwell_sec=0.55)
    assert hud.dwell_ring_progress(0.0) == 0.0
    assert hud.dwell_ring_progress(0.15) == 0.0
    assert hud.dwell_ring_progress(0.35) == pytest.approx(0.5)
    assert hud.dwell_ring_progress(0.55) == 1.0
    assert hud.dwell_ring_progress(3.0) == 1.0


def test_dwell_ring_only_after_threshold() -> None:
    def ring_pixels(dwell: float) -> int:
        hud = HUDOverlay()
        frame = _blank()
        hud.draw_dwell_ring(frame, _tracking(cursor_xy=(640.0, 360.0), dwell_duration_sec=dwell))
        return int(_changed(_blank(), frame).sum())

    assert ring_pixels(0.10) == 0
    assert ring_pixels(0.15) == 0
    assert ring_pixels(0.25) > 0
    assert ring_pixels(0.55) > ring_pixels(0.25)


# --- Predict-vs-Measured debug overlay ------------------------------------

def _debug_frame(show: bool, **overrides):
    trk = _tracking(
        cursor_xy=(640.0, 400.0),
        measured_cursor_xy=(700.0, 430.0),
        predicted_cursor_xy=(600.0, 380.0),
        **overrides,
    )
    return _hud_render(trk, AppStateSnapshot(show_debug_overlay=show))[1]


def test_debug_overlay_plots_raw_predicted_corrected() -> None:
    frame = _debug_frame(True)
    assert np.array_equal(frame[430, 700], hud_module.MEASURED_COLOR)
    assert np.array_equal(frame[380, 600], hud_module.PREDICTED_COLOR)
    assert np.array_equal(frame[400, 640], hud_module.CORRECTED_COLOR)
    assert len({hud_module.MEASURED_COLOR, hud_module.PREDICTED_COLOR,
                hud_module.CORRECTED_COLOR}) == 3


def test_debug_overlay_hidden_when_disabled() -> None:
    frame = _debug_frame(False)
    assert not np.array_equal(frame[430, 700], hud_module.MEASURED_COLOR)
    assert not np.array_equal(frame[380, 600], hud_module.PREDICTED_COLOR)


def test_debug_overlay_draws_innovation_vector() -> None:
    frame = _debug_frame(True)
    # 3/4 point of predicted (600,380) -> measured (700,430), clear of the cursor
    assert frame[416:420, 675].any()
    assert not _debug_frame(False)[416:420, 675].any()


def test_status_and_mode_badge_colors() -> None:
    assert set(hud_module.STATUS_COLORS) == set(TrackingStatus)
    assert set(hud_module.MODE_COLORS) == set(TrackerMode)
    sc = hud_module.STATUS_COLORS
    assert sc[TrackingStatus.MEASURED] == (80, 200, 80)    # green
    assert sc[TrackingStatus.COASTING] == (0, 150, 255)   # orange
    assert sc[TrackingStatus.GATED] == (60, 60, 230)      # red
    assert sc[TrackingStatus.LOST] == (140, 140, 140)     # gray


@pytest.mark.parametrize("status", list(TrackingStatus))
@pytest.mark.parametrize("mode", list(TrackerMode))
def test_debug_badges_rendered(status, mode) -> None:
    frame = _debug_frame(True, tracking_status=status, tracker_mode=mode)
    for color in (hud_module.STATUS_COLORS[status], hud_module.MODE_COLORS[mode]):
        assert np.all(frame == color, axis=2).sum() > 50, (status, mode, color)


# --- Skeleton, gimbal, pinch meter ----------------------------------------

def test_skeleton_drawn_on_landmarks_and_toggleable() -> None:
    pose = _FakePose()
    trk = _tracking(pose=pose, cursor_xy=tuple(pose.index_tip_2d))
    _, frame, _ = _hud_render(trk)
    for i in (0, 5, 13, 20):
        x, y = pose.landmarks_pixel[i]
        assert frame[int(round(y)), int(round(x))].any(), i

    hud = HUDOverlay()
    hud.show_skeleton = False
    off = _blank()
    hud.draw(off, trk, AppStateSnapshot())
    x, y = pose.landmarks_pixel[13]
    assert not off[int(round(y)), int(round(x))].any()


def test_gimbal_and_pinch_meter_panels() -> None:
    hud = HUDOverlay()
    trk = _tracking(pose=_FakePose(), pinch_progress=0.6)
    frame = _blank()
    hud.draw(frame, trk, AppStateSnapshot())
    gx1, gy1, gx2, gy2 = hud.gimbal_rect(HW, HH)
    px1, py1, px2, py2 = hud.pinch_meter_rect(HW, HH)
    assert gy2 <= HH - hud.status_bar_height
    assert frame[gy1:gy2, gx1:gx2].any()
    assert frame[py1:py2, px1:px2].any()


def test_top_inset_moves_panels_below_toolbar() -> None:
    hud = HUDOverlay()
    _, y_default, _, _ = hud.pinch_meter_rect(HW, HH)
    _, y_inset, _, _ = hud.pinch_meter_rect(HW, HH, top_inset=60)
    assert y_inset == y_default + 60


# --- Status bar, help ------------------------------------------------------

def test_status_bar_reflects_state() -> None:
    a = _hud_render(state=AppStateSnapshot(active_tool=ToolType.PEN))[1]
    b = _hud_render(state=AppStateSnapshot(active_tool=ToolType.LASSO))[1]
    c = _hud_render(state=AppStateSnapshot(tracker_mode=TrackerMode.RAW))[1]
    d = _hud_render(fps=30.0)[1]
    assert not np.array_equal(a, b)
    assert not np.array_equal(a, c)
    assert not np.array_equal(a, d)


def test_help_modal_toggle() -> None:
    hud = HUDOverlay()
    assert hud.show_help is False
    hud.toggle_help()
    frame = _blank()
    hud.draw(frame, None, AppStateSnapshot())
    assert frame[HH // 2 - 50:HH // 2 + 50, HW // 2 - 50:HW // 2 + 50].any()


# --- Capture feedback ------------------------------------------------------

@pytest.mark.parametrize("remaining,label", [(2.9, "3"), (2.0, "2"), (1.01, "2"), (0.4, "1"), (0.0, "1")])
def test_countdown_label(remaining, label) -> None:
    assert HUDOverlay.countdown_label(remaining) == label


def test_countdown_rendered_centered() -> None:
    _, frame, _ = _hud_render(state=AppStateSnapshot(countdown_remaining_sec=2.5))
    changed = _changed(_blank(), frame)
    ys, xs = np.nonzero(changed[: HH - 40])
    assert abs(xs.mean() - HW / 2) < 40
    assert abs(ys.mean() - HH / 2) < 60


def test_shutter_flash_blends_white() -> None:
    _, none, _ = _hud_render(flash_alpha=0.0)
    _, half, _ = _hud_render(flash_alpha=0.5)
    _, full, _ = _hud_render(flash_alpha=1.0)
    assert none[100, 100].tolist() == [0, 0, 0]
    assert 100 < half[100, 100][0] < 160
    assert full[100, 100].tolist() == [255, 255, 255]


def test_toast_rendered_above_status_bar() -> None:
    hud, frame, _ = _hud_render(state=AppStateSnapshot(toast_message="Saved airblackboard_x.png"))
    bar_top = HH - hud.status_bar_height
    changed = _changed(_blank(), frame)
    assert changed[bar_top - 80:bar_top, HW // 2].any()
    assert not changed[: HH // 2].any()


# ===========================================================================
# [T20] Pillow Colour Emoji Renderer
# ===========================================================================

EMOJIS = ("\U0001F604", "\U0001F62E", "\U0001F609", "\U0001F620", "\U0001F617", "\U0001F642")
SYSTEM_FONT = find_emoji_font()
needs_font = pytest.mark.skipif(SYSTEM_FONT is None, reason="no OS colour emoji font installed")


def _fallback() -> PillowEmojiRenderer:
    return PillowEmojiRenderer(font_path="definitely/missing/emoji.ttf")


def _is_colourful(bgra: np.ndarray) -> bool:
    opaque = bgra[..., 3] > 200
    rgb = bgra[..., :3][opaque].astype(int)
    return len(rgb) > 0 and float((rgb.max(axis=1) - rgb.min(axis=1)).mean()) > 40


# --- Font detection ----------------------------------------------------------

def test_font_candidates_cover_all_platforms() -> None:
    paths = {p for ps in emoji_module.EMOJI_FONT_CANDIDATES.values() for p in ps}
    assert "C:/Windows/Fonts/seguiemj.ttf" in paths
    assert "/System/Library/Fonts/Apple Color Emoji.ttc" in paths
    assert "/usr/share/fonts/truetype/noto/NotoColorEmoji.ttf" in paths


def test_find_emoji_font_returns_existing_file_or_none() -> None:
    assert SYSTEM_FONT is None or os.path.isfile(SYSTEM_FONT)


def test_find_emoji_font_with_no_candidates(tmp_path) -> None:
    assert find_emoji_font([str(tmp_path / "nope.ttf")]) is None
    real = tmp_path / "emoji.ttf"
    real.write_bytes(b"x")
    assert find_emoji_font([str(tmp_path / "nope.ttf"), str(real)]) == str(real)


# --- Colour font rendering -------------------------------------------------

@needs_font
@pytest.mark.parametrize("char", EMOJIS)
def test_font_renders_crisp_colour_bitmap(char) -> None:
    r = PillowEmojiRenderer()
    assert r.uses_font and r.font_path == SYSTEM_FONT
    bmp = r.get_bitmap(char, 96)
    assert bmp.dtype == np.uint8 and bmp.shape == (96, 96, 4)
    assert (bmp[..., 3] > 0).mean() > 0.3
    assert _is_colourful(bmp)


@needs_font
def test_font_bitmaps_differ_per_emoji() -> None:
    r = PillowEmojiRenderer()
    bmps = [r.get_bitmap(c, 64) for c in EMOJIS]
    for a, b in itertools.combinations(bmps, 2):
        assert not np.array_equal(a, b)


@needs_font
def test_fixed_strike_bitmap_fonts_render_at_strike_then_resize(monkeypatch) -> None:
    """Apple Color Emoji / Noto only load at fixed strikes: render there, then resize."""
    real_truetype = emoji_module.ImageFont.truetype
    valid_strike = None
    for candidate in (109, 96, *emoji_module.BITMAP_STRIKE_SIZES):
        if candidate in (emoji_module.SCALABLE_PROBE_PX, 40):
            continue
        try:
            real_truetype(SYSTEM_FONT, candidate)
            valid_strike = candidate
            break
        except OSError:
            continue
    assert valid_strike is not None

    requested = []

    def strike_only(path, size, *args, **kwargs):
        requested.append(size)
        if size != valid_strike:
            raise OSError("invalid pixel size")
        return real_truetype(path, size, *args, **kwargs)

    monkeypatch.setattr(emoji_module.ImageFont, "truetype", strike_only)
    r = PillowEmojiRenderer(font_path=SYSTEM_FONT)
    assert r.uses_font
    bmp = r.get_bitmap(EMOJIS[0], 40)
    assert bmp.shape == (40, 40, 4)
    assert valid_strike in requested
    assert _is_colourful(bmp)


# --- LRU cache -------------------------------------------------------------

def test_size_bucket_quantisation() -> None:
    r = _fallback()
    assert r.size_step == 8
    assert r.size_bucket(60) == r.size_bucket(62) == 64
    assert r.size_bucket(1) == 8
    assert r.size_bucket(10_000) == emoji_module.MAX_EMOJI_PX


@pytest.mark.parametrize("make", [_fallback, pytest.param(PillowEmojiRenderer, marks=needs_font)])
def test_same_bucket_hits_cache(make) -> None:
    r = make()
    a = r.get_bitmap(EMOJIS[0], 61)
    b = r.get_bitmap(EMOJIS[0], 63)
    assert a is b
    info = r.cache_info()
    assert info.misses == 1 and info.hits == 1
    assert r.get_bitmap(EMOJIS[1], 61) is not a


def test_cached_bitmaps_are_read_only() -> None:
    bmp = _fallback().get_bitmap(EMOJIS[0], 64)
    with pytest.raises(ValueError):
        bmp[0, 0, 0] = 1


@pytest.mark.parametrize("make", [_fallback, pytest.param(PillowEmojiRenderer, marks=needs_font)])
def test_cached_render_under_0_3_ms(make) -> None:
    r = make()
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    r.render(frame, EMOJIS[0], (640, 360), 120, roll_deg=12.0)  # warm the cache
    best = float("inf")
    for _ in range(5):  # best-of-5 batches filters scheduler noise
        t0 = time.perf_counter()
        for i in range(100):
            r.render(frame, EMOJIS[0], (640 + i % 7, 360), 120 + i % 3, roll_deg=12.0 + i % 3)
        best = min(best, (time.perf_counter() - t0) / 100 * 1000)
    assert best < 0.3, f"{best:.3f} ms/frame"
    assert r.cache_info().misses == 1


# --- Rotation & compositing ------------------------------------------------

def _alpha_centroid(frame: np.ndarray) -> tuple:
    ys, xs = np.nonzero(frame.any(axis=2))
    return xs.mean(), ys.mean()


def test_render_in_place_and_centered() -> None:
    frame = np.zeros((300, 400, 3), dtype=np.uint8)
    out = _fallback().render(frame, EMOJIS[0], (200, 150), 80)
    assert out is frame
    cx, cy = _alpha_centroid(frame)
    assert abs(cx - 200) < 3 and abs(cy - 150) < 3
    ys, xs = np.nonzero(frame.any(axis=2))
    assert xs.max() - xs.min() <= 82 and ys.max() - ys.min() <= 82


def test_roll_rotates_sprite_about_its_center() -> None:
    r = _fallback()
    upright = r.render(np.zeros((300, 300, 3), np.uint8), EMOJIS[2], (150, 150), 120)
    tilted = r.render(np.zeros((300, 300, 3), np.uint8), EMOJIS[2], (150, 150), 120, roll_deg=30)
    assert not np.array_equal(upright, tilted)
    cx, cy = _alpha_centroid(tilted)
    assert abs(cx - 150) < 4 and abs(cy - 150) < 4
    full = r.render(np.zeros((300, 300, 3), np.uint8), EMOJIS[2], (150, 150), 120, roll_deg=360)
    assert np.abs(full.astype(int) - upright.astype(int)).max() <= 2


def test_positive_roll_rotates_clockwise_on_screen() -> None:
    # A wink face is asymmetric; rotating clockwise by 90 deg maps the top of the
    # sprite to the right side.
    r = _fallback()
    sprite = np.zeros((64, 64, 4), np.uint8)
    sprite[0:8, 28:36] = (255, 255, 255, 255)  # marker at top-centre
    frame = np.zeros((200, 200, 3), np.uint8)
    r.composite(frame, sprite, (100, 100), roll_deg=90)
    ys, xs = np.nonzero(frame.any(axis=2))
    assert xs.mean() > 120 and abs(ys.mean() - 100) < 6


@pytest.mark.parametrize(
    "center",
    [(-30, 150), (430, 150), (200, -30), (200, 330), (-30, -30), (430, 330), (-500, 50), (900, 900)],
)
@pytest.mark.parametrize("roll", [0.0, 37.0])
def test_border_clipping_never_raises(center, roll) -> None:
    r = _fallback()
    frame = np.zeros((300, 400, 3), dtype=np.uint8)
    r.render(frame, EMOJIS[0], center, 120, roll_deg=roll)
    far = abs(center[0] - 200) > 400 or abs(center[1] - 150) > 400
    assert frame.any() != far


def test_tiny_frame_and_degenerate_sizes() -> None:
    r = _fallback()
    r.render(np.zeros((5, 5, 3), np.uint8), EMOJIS[0], (2, 2), 200)
    blank = np.zeros((50, 50, 3), np.uint8)
    for size in (0, -10, float("nan")):
        r.render(blank, EMOJIS[0], (25, 25), size)
    r.render(blank, EMOJIS[0], (float("nan"), 25), 20)
    assert not blank.any()


def test_alpha_blend_matches_exporter_formula() -> None:
    r = _fallback()
    sprite = np.zeros((8, 8, 4), np.uint8)
    sprite[...] = (200, 100, 50, 128)
    frame = np.full((8, 8, 3), 20, np.uint8)
    r.composite(frame, sprite, (4, 4))
    expected = (np.array([200, 100, 50]) * 128 + 20 * 127 + 127) // 255
    assert frame[4, 4].tolist() == expected.tolist()


def test_render_onto_bgra_layer_feeds_clean_capture() -> None:
    r = _fallback()
    layer = np.zeros((H, W, 4), dtype=np.uint8)
    r.render(layer, EMOJIS[0], (W // 2, H // 2), 40)
    assert layer[H // 2, W // 2, 3] == 255
    assert layer[0, 0, 3] == 0
    clean = CleanCaptureExporter().compose_clean_frame(
        _camera(), np.zeros((H, W, 4), np.uint8), emoji_layer_bgra=layer
    )
    assert not np.array_equal(clean[H // 2, W // 2], _camera()[0, 0])
    assert np.array_equal(clean[0, 0], _camera()[0, 0])


def test_bgra_over_accumulates_alpha() -> None:
    r = _fallback()
    sprite = np.zeros((4, 4, 4), np.uint8)
    sprite[...] = (0, 0, 255, 128)
    layer = np.zeros((4, 4, 4), np.uint8)
    r.composite(layer, sprite, (2, 2))
    a1 = int(layer[2, 2, 3])
    r.composite(layer, sprite, (2, 2))
    assert a1 == 128 and 180 < layer[2, 2, 3] <= 200
    assert layer[2, 2, 2] == 255  # colour stays pure (not darkened by empty layer)


# --- Fallback --------------------------------------------------------------

def test_missing_font_falls_back_without_raising() -> None:
    r = _fallback()
    assert r.uses_font is False and r.font_path is None
    for char in EMOJIS + ("?", "", "\U0001F984"):
        bmp = r.get_bitmap(char, 64)
        assert bmp.shape == (64, 64, 4)
        assert (bmp[..., 3] > 0).mean() > 0.3


def test_corrupt_font_falls_back(tmp_path) -> None:
    bad = tmp_path / "broken.ttf"
    bad.write_bytes(b"not a font")
    r = PillowEmojiRenderer(font_path=str(bad))
    assert r.uses_font is False
    assert r.get_bitmap(EMOJIS[0], 32)[..., 3].any()


def test_fallback_draws_distinct_expressions() -> None:
    r = _fallback()
    bmps = [r.get_bitmap(c, 96) for c in EMOJIS]
    for a, b in itertools.combinations(bmps, 2):
        assert not np.array_equal(a, b)
    face = bmps[0]
    assert face[48, 48, 2] > 200 and face[48, 48, 1] > 150 and face[48, 48, 0] < 100  # yellow


@needs_font
def test_font_without_glyph_falls_back_per_char() -> None:
    r = PillowEmojiRenderer()
    bmp = r.get_bitmap("\U000E0001", 64)  # invisible tag char: no visible glyph
    assert bmp[..., 3].any()


def test_emoji_renderer_has_no_cross_module_dependency() -> None:
    tree = ast.parse(inspect.getsource(emoji_module))
    modules = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module)
    assert not {m for m in modules if m.startswith("src")}, modules


# ===========================================================================
# [T21] Face Emoji Engine (MediaPipe FaceLandmarker blendshapes)
# ===========================================================================

FACE_MODEL = "models/face_landmarker.task"


# --- Pure blendshape -> emoji mapper ---------------------------------------

@pytest.mark.parametrize(
    "scores,expression",
    [
        ({"jawOpen": 0.6}, "surprise"),
        ({"mouthSmileLeft": 0.5, "mouthSmileRight": 0.5}, "smile"),
        ({"eyeBlinkLeft": 0.8, "eyeBlinkRight": 0.1}, "wink"),
        ({"eyeBlinkLeft": 0.05, "eyeBlinkRight": 0.7}, "wink"),
        ({"browDownLeft": 0.5, "browDownRight": 0.5}, "angry"),
        ({"mouthPucker": 0.7}, "pucker"),
        ({"mouthFrownLeft": 0.35, "mouthFrownRight": 0.35}, "sad"),
        ({"mouthFrownLeft": 0.2, "mouthFrownRight": 0.2, "browInnerUp": 0.6}, "sad"),
        ({}, "neutral"),
        ({"jawOpen": 0.2, "mouthSmileLeft": 0.3, "mouthSmileRight": 0.3}, "neutral"),
    ],
)
def test_map_blendshapes_seven_expressions(scores, expression) -> None:
    got_expr, emoji, conf = map_blendshapes(scores)
    assert got_expr == expression
    assert emoji == EXPRESSION_EMOJI[expression]
    assert 0.0 <= conf <= 1.0


def test_expression_emoji_table() -> None:
    assert EXPRESSION_EMOJI == {
        "surprise": "\U0001F62E", "smile": "\U0001F604", "wink": "\U0001F609",
        "angry": "\U0001F620", "sad": "\U0001F622", "pucker": "\U0001F617",
        "neutral": "\U0001F642",
    }
    # Every emoji has a dedicated OpenCV fallback face in the T20 renderer.
    assert set(EXPRESSION_EMOJI.values()) <= set(emoji_module.FALLBACK_EXPRESSIONS)


@pytest.mark.parametrize(
    "scores",
    [
        {"jawOpen": 0.45},                                       # strictly greater
        {"mouthSmileLeft": 0.45, "mouthSmileRight": 0.45},
        {"eyeBlinkLeft": 0.55, "eyeBlinkRight": 0.1},
        {"eyeBlinkLeft": 0.8, "eyeBlinkRight": 0.25},
        {"eyeBlinkLeft": 0.9, "eyeBlinkRight": 0.9},               # both closed: blink
        {"browDownLeft": 0.425, "browDownRight": 0.425},
        {"mouthPucker": 0.55},
        {"mouthFrownLeft": 0.3, "mouthFrownRight": 0.3},          # sad score == 0.6
        {"browInnerUp": 1.0},                                     # raised brows alone
    ],
)
def test_map_blendshapes_thresholds_are_strict(scores) -> None:
    assert map_blendshapes(scores)[0] == "neutral"


def test_map_blendshapes_priority_order() -> None:
    everything = {
        "jawOpen": 0.9, "mouthSmileLeft": 0.9, "mouthSmileRight": 0.9,
        "eyeBlinkLeft": 0.9, "eyeBlinkRight": 0.0, "browDownLeft": 0.9,
        "browDownRight": 0.9, "mouthPucker": 0.9, "mouthFrownLeft": 0.9,
        "mouthFrownRight": 0.9, "browInnerUp": 0.9,
    }
    order = ["surprise", "smile", "wink", "angry", "sad", "pucker"]
    keys = {"surprise": ["jawOpen"], "smile": ["mouthSmileLeft", "mouthSmileRight"],
            "wink": ["eyeBlinkLeft"], "angry": ["browDownLeft", "browDownRight"],
            "sad": ["mouthFrownLeft", "mouthFrownRight", "browInnerUp"],
            "pucker": ["mouthPucker"]}
    scores = dict(everything)
    for expr in order:
        assert map_blendshapes(scores)[0] == expr
        for k in keys[expr]:
            scores[k] = 0.0


def test_map_blendshapes_ignores_bad_values() -> None:
    assert map_blendshapes({"jawOpen": float("nan"), "mouthPucker": None})[0] == "neutral"


# --- Eye geometry ------------------------------------------------------------

def _face_points(center=(320.0, 240.0), eye_span=100.0, roll_deg=0.0, n=478) -> np.ndarray:
    """Synthetic 478-point face: an oval plus eye corners at the MediaPipe indices."""
    cx, cy = center
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    pts = np.stack([cx + 0.75 * eye_span * np.cos(t), cy + 0.15 * eye_span + eye_span * np.sin(t)], 1)
    half = eye_span / 2
    # subject's right eye appears on image-left in a non-mirrored frame
    pts[33] = (cx - half, cy)
    pts[133] = (cx - half * 0.35, cy)
    pts[362] = (cx + half * 0.35, cy)
    pts[263] = (cx + half, cy)
    a = math.radians(roll_deg)
    rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    return (pts - (cx, cy)) @ rot.T + (cx, cy)


def test_face_geometry_level_face() -> None:
    bbox, center, size, roll = face_geometry(_face_points(), (480, 640))
    assert roll == pytest.approx(0.0, abs=1e-6)
    assert center[0] == pytest.approx(320.0)
    assert center[1] > 240.0  # emoji centre sits below the eye line
    assert size == pytest.approx(100.0 * face_module.FACE_SIZE_PER_EYE_SPAN)
    x1, y1, x2, y2 = bbox
    assert all(isinstance(v, int) for v in bbox)
    assert x1 < 320 < x2 and y1 < 240 < y2


@pytest.mark.parametrize("roll", [-35.0, -10.0, 15.0, 40.0])
def test_face_geometry_roll_follows_image_convention(roll) -> None:
    _, center, size, got = face_geometry(_face_points(roll_deg=roll), (480, 640))
    assert got == pytest.approx(roll, abs=1e-6)  # +roll = clockwise on screen (y down)
    assert size == pytest.approx(100.0 * face_module.FACE_SIZE_PER_EYE_SPAN)
    # centre moves along the rotated "down" direction
    down = (-math.sin(math.radians(roll)), math.cos(math.radians(roll)))
    off = (center[0] - 320.0, center[1] - 240.0)
    assert off[0] * down[1] - off[1] * down[0] == pytest.approx(0.0, abs=1e-6)


def test_face_geometry_is_mirror_safe() -> None:
    pts = _face_points(roll_deg=20.0)
    mirrored = pts.copy()
    mirrored[:, 0] = 640 - mirrored[:, 0]
    _, _, _, roll = face_geometry(mirrored, (480, 640))
    assert roll == pytest.approx(-20.0, abs=1e-6)


def test_face_geometry_clips_bbox_to_frame() -> None:
    bbox, _, _, _ = face_geometry(_face_points(center=(10.0, 10.0)), (480, 640))
    x1, y1, x2, y2 = bbox
    assert x1 == 0 and y1 == 0 and x2 <= 639 and y2 <= 479


# --- Engine with an injected fake FaceLandmarker ---------------------------

class _FakeFaceLandmarker:
    def __init__(self, scores=None, points=None, raises=False) -> None:
        self.scores = scores
        self.points = points
        self.raises = raises
        self.timestamps = []
        self.closed = False

    def detect_for_video(self, image, timestamp_ms):
        self.timestamps.append(timestamp_ms)
        if self.raises:
            raise RuntimeError("boom")
        if self.points is None:
            return SimpleNamespace(face_landmarks=[], face_blendshapes=[])
        h, w = image.height, image.width
        lms = [SimpleNamespace(x=x / w, y=y / h, z=0.0) for x, y in self.points]
        cats = [SimpleNamespace(category_name=k, score=v) for k, v in (self.scores or {}).items()]
        return SimpleNamespace(face_landmarks=[lms], face_blendshapes=[cats])

    def close(self) -> None:
        self.closed = True


def _engine(**fake_kwargs) -> tuple:
    fake = _FakeFaceLandmarker(**fake_kwargs)
    engine = FaceEmojiEngine(landmarker=fake, renderer=PillowEmojiRenderer(font_path="missing.ttf"))
    return engine, fake


FRAME = np.zeros((480, 640, 3), dtype=np.uint8)


def test_engine_satisfies_face_emoji_protocol() -> None:
    engine, _ = _engine()
    assert isinstance(engine, FaceEmojiProtocol)
    assert isinstance(FaceEmojiEngine(model_path="missing/face.task"), FaceEmojiProtocol)


def test_engine_detects_expression_and_geometry() -> None:
    engine, _ = _engine(points=_face_points(roll_deg=10.0),
                        scores={"mouthSmileLeft": 0.6, "mouthSmileRight": 0.6})
    state = engine.process(FRAME, 0.0)
    assert isinstance(state, FaceEmojiState)
    assert state.detected and state.expression == "smile"
    assert state.emoji_char == EXPRESSION_EMOJI["smile"]
    assert state.roll_deg == pytest.approx(10.0, abs=0.5)
    assert state.face_size_px == pytest.approx(100.0 * face_module.FACE_SIZE_PER_EYE_SPAN, rel=0.02)
    assert state.center_xy[1] > 240.0
    assert 0.0 < state.confidence <= 1.0


def test_engine_no_face_returns_undetected() -> None:
    engine, _ = _engine()
    state = engine.process(FRAME, 0.0)
    assert state.detected is False and state.center_xy is None


def test_engine_infers_every_second_frame_and_reuses_state() -> None:
    engine, fake = _engine(points=_face_points(), scores={"jawOpen": 0.8})
    states = [engine.process(FRAME, i / 30.0) for i in range(6)]
    assert len(fake.timestamps) == 3
    assert states[1] is states[0] and states[3] is states[2] and states[5] is states[4]
    assert all(s.expression == "surprise" for s in states)


def test_engine_timestamps_strictly_increase() -> None:
    engine = FaceEmojiEngine(landmarker=_FakeFaceLandmarker(), infer_every=1)
    for t in (1.0, 1.0, 0.5, 1.0004, 2.0):
        engine.process(FRAME, t)
    ts = engine._landmarker.timestamps
    assert ts == sorted(ts) and len(set(ts)) == len(ts)
    assert ts[0] == 1000 and ts[-1] == 2000


def test_engine_survives_inference_errors() -> None:
    engine, _ = _engine(raises=True)
    state = engine.process(FRAME, 0.0)
    assert state.detected is False


def test_engine_render_draws_emoji_at_face() -> None:
    engine, _ = _engine(points=_face_points(), scores={"jawOpen": 0.8})
    state = engine.process(FRAME, 0.0)
    frame = FRAME.copy()
    out = engine.render(frame, state)
    assert out is frame
    cx, cy = (int(round(v)) for v in state.center_xy)
    assert frame[cy, cx].any()
    ys, xs = np.nonzero(frame.any(axis=2))
    width = xs.max() - xs.min() + 1
    expected = state.face_size_px * engine.emoji_scale
    assert abs(width - expected) <= 0.1 * expected


def test_engine_render_onto_bgra_layer() -> None:
    engine, _ = _engine(points=_face_points(), scores={})
    state = engine.process(FRAME, 0.0)
    layer = np.zeros((480, 640, 4), dtype=np.uint8)
    engine.render(layer, state)
    cx, cy = (int(round(v)) for v in state.center_xy)
    assert layer[cy, cx, 3] == 255


def test_engine_render_skips_undetected_state() -> None:
    engine, _ = _engine()
    frame = FRAME.copy()
    engine.render(frame, FaceEmojiState(detected=False))
    engine.render(frame, FaceEmojiState(detected=True, center_xy=None, face_size_px=50.0))
    assert not frame.any()


def test_engine_close_is_idempotent_and_disables() -> None:
    engine, fake = _engine(points=_face_points(), scores={})
    engine.close()
    engine.close()
    assert fake.closed
    assert engine.process(FRAME, 1.0).detected is False


# --- Graceful degradation ----------------------------------------------------

def test_missing_model_disables_cleanly(caplog) -> None:
    with caplog.at_level(logging.WARNING, logger=face_module.__name__):
        engine = FaceEmojiEngine(model_path="definitely/missing/face_landmarker.task")
    assert engine.enabled is False
    assert "setup_models.py --with-face" in caplog.text
    assert "setup_models.py --with-face" in engine.disabled_reason
    state = engine.process(FRAME, 0.0)
    assert state.detected is False
    frame = FRAME.copy()
    assert engine.render(frame, state) is frame and not frame.any()
    engine.close()


def test_corrupt_model_disables_cleanly(tmp_path) -> None:
    bad = tmp_path / "face_landmarker.task"
    bad.write_bytes(b"not a model")
    engine = FaceEmojiEngine(model_path=str(bad))
    assert engine.enabled is False
    assert engine.process(FRAME, 0.0).detected is False


@pytest.mark.skipif(not os.path.isfile(FACE_MODEL), reason="run scripts/setup_models.py --with-face")
def test_real_face_landmarker_loads_and_handles_empty_frame() -> None:
    engine = FaceEmojiEngine(model_path=FACE_MODEL)
    try:
        assert engine.enabled, engine.disabled_reason
        state = engine.process(FRAME, 0.0)
        assert state.detected is False
    finally:
        engine.close()


def test_face_module_has_no_cross_module_dependency() -> None:
    tree = ast.parse(inspect.getsource(face_module))
    modules = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module)
    src_modules = {m for m in modules if m.startswith("src")}
    assert src_modules <= {"src.contracts", "src.face.emoji_renderer", "src.face.expression_classifier"}, src_modules


# ===========================================================================
# Dev 4 end-to-end checks (T21 suite requirements)
# ===========================================================================

def test_clean_capture_png_has_drawing_but_no_toolbar_or_hud(tmp_path) -> None:
    w, h = 640, 360
    yy, xx = np.mgrid[0:h, 0:w]
    camera = np.dstack([xx % 256, yy % 256, np.full_like(xx, 90)]).astype(np.uint8)
    drawing = np.zeros((h, w, 4), np.uint8)
    cv2.line(drawing, (100, 200), (500, 220), (255, 230, 0, 255), 6)
    emoji = np.zeros((h, w, 4), np.uint8)
    PillowEmojiRenderer(font_path="missing.ttf").render(emoji, EXPRESSION_EMOJI["smile"], (560, 250), 60)

    exporter = CleanCaptureExporter()
    clean = exporter.compose_clean_frame(camera, drawing, emoji)

    # The live display gets toolbar + HUD drawn on its own copy.
    display = clean.copy()
    toolbar = AirToolbar(w, h)
    toolbar.draw(display, AppStateSnapshot())
    HUDOverlay().draw(display, _tracking(cursor_xy=(300.0, 200.0)), AppStateSnapshot(show_debug_overlay=True))
    assert not np.array_equal(display, clean)

    path = exporter.save_png(clean, str(tmp_path))
    saved = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    assert saved.shape == (h, w, 3)
    assert np.array_equal(saved, clean)                      # lossless, exactly the clean frame
    assert np.array_equal(saved[210, 300], (255, 230, 0))    # drawn stroke present
    assert saved[250, 560].tolist() != camera[250, 560].tolist()  # emoji present
    band_bottom = toolbar.toolbar_rect[3]
    assert np.array_equal(saved[:band_bottom], camera[:band_bottom])  # no toolbar pixels
    bar_top = h - HUDOverlay.status_bar_height
    assert np.array_equal(saved[bar_top:], camera[bar_top:])          # no HUD status bar


@pytest.mark.parametrize("key", ["color_red", "tool_lasso", "toggle_shape", "save"])
def test_toolbar_key_buttons_fire_by_dwell_and_by_pinch(key) -> None:
    expected = EXPECTED_ACTIONS[key]
    tb = AirToolbar(1280, 720)
    pt = _center(tb, key)
    assert tb.hit_test(pt).key == key
    assert tb.update(pt, HOVER, 0.0) is None
    assert tb.update(pt, HOVER, toolbar_module.DEFAULT_DWELL_SEC) == expected

    tb = AirToolbar(1280, 720)
    assert tb.update(pt, PinchState.PINCH_START, 5.0) == expected


# ===========================================================================
# [T19] run.py integration (AirBlackboardApp, headless, no camera / model)
# ===========================================================================

import run as run_module
from run import AirBlackboardApp

AW, AH = 640, 480
START, PINCHING, STOP = PinchState.PINCH_START, PinchState.PINCHING, PinchState.PINCH_STOP


class _ScriptedPipeline:
    """Stands in for TrackingPipeline: returns queued HandTrackingFrames."""

    def __init__(self) -> None:
        self.queue = []
        self.mode = TrackerMode.KALMAN
        self.modes = []
        self.closed = False

    def push(self, pinch, xy, dwell=0.0, status=TrackingStatus.MEASURED):
        self.queue.append((pinch, xy, dwell, status))

    def process(self, frame_bgr, timestamp):
        pinch, xy, dwell, status = self.queue.pop(0) if self.queue else (HOVER, None, 0.0, TrackingStatus.LOST)
        return HandTrackingFrame(
            timestamp=timestamp, pose=None, pinch_state=pinch, cursor_xy=xy,
            pinch_progress=1.0 if pinch in (START, PINCHING) else 0.0, is_eraser_gesture=False,
            tracking_status=status, tracker_mode=self.mode, dwell_duration_sec=dwell,
        )

    def set_mode(self, mode):
        self.modes.append(mode)
        self.mode = mode

    def close(self):
        self.closed = True


class _AppHarness:
    def __init__(self, tmp_path, **kwargs) -> None:
        self.pipe = _ScriptedPipeline()
        self.app = AirBlackboardApp(AW, AH, self.pipe, output_dir=str(tmp_path), **kwargs)
        self.t = 10.0
        yy, xx = np.mgrid[0:AH, 0:AW]
        self.camera = np.dstack([xx % 200 + 20, yy % 200 + 20, np.full_like(xx, 60)]).astype(np.uint8)

    def step(self, pinch=HOVER, xy=None, dwell=0.0, status=TrackingStatus.MEASURED):
        self.pipe.push(pinch, xy, dwell, status)
        self.t += 1 / 30
        return self.app.step(self.camera.copy(), self.t)

    def stroke(self, points, dwell_at_end=0.0, hold_frames=0):
        self.step(START, points[0])
        for p in points[1:]:
            self.step(PINCHING, p)
        for i in range(hold_frames):
            self.step(PINCHING, points[-1], dwell=dwell_at_end * (i + 1) / hold_frames)
        self.step(STOP, points[-1])

    def key(self, ch):
        return self.app.handle_key(ord(ch), self.t)


def _line(x0, y0, x1, y1, n=20):
    return [(x0 + (x1 - x0) * i / (n - 1), y0 + (y1 - y0) * i / (n - 1)) for i in range(n)]


def _circle(cx, cy, r, n=48):
    return [(cx + r * math.cos(2 * math.pi * i / n), cy + r * math.sin(2 * math.pi * i / n)) for i in range(n + 1)]


def test_run_py_has_no_legacy_imports() -> None:
    tree = ast.parse(inspect.getsource(run_module))
    modules = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
    modules |= {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    assert not any("legacy" in m for m in modules), modules


def test_pen_stroke_commits_and_undo_redo_keys(tmp_path) -> None:
    h = _AppHarness(tmp_path)
    h.stroke(_line(100, 300, 500, 320))
    scene = h.app.scene
    assert len(scene.elements) == 1 and scene.can_undo
    assert h.key("z") and len(scene.elements) == 0
    assert h.key("y") and len(scene.elements) == 1
    assert h.key("c") and len(scene.elements) == 0


def test_stroke_uses_active_colour_and_size(tmp_path) -> None:
    h = _AppHarness(tmp_path)
    h.key("5")  # red
    h.key("+")
    h.stroke(_line(100, 300, 500, 300))
    el = h.app.scene.elements[0]
    assert el.color_bgr == PALETTE_RED and el.thickness == 7


PALETTE_RED = tuple(__import__("src.contracts", fromlist=["PALETTE"]).PALETTE["red"])


def test_pinch_on_toolbar_triggers_action_not_stroke(tmp_path) -> None:
    h = _AppHarness(tmp_path)
    tb = h.app.toolbar
    x1, y1, x2, y2 = tb.button("color_green").rect
    pt = ((x1 + x2) / 2, (y1 + y2) / 2)
    h.step(START, pt)
    h.step(PINCHING, pt)
    h.step(STOP, pt)
    assert h.app.color_name == "green"
    assert h.app.scene.elements == []


def test_stroke_ends_when_hand_is_lost_or_enters_toolbar(tmp_path) -> None:
    h = _AppHarness(tmp_path)
    for p in _line(100, 300, 400, 300):
        h.step(START if p[0] == 100 else PINCHING, p)
    h.step(PINCHING, None, status=TrackingStatus.LOST)
    assert len(h.app.scene.elements) == 1
    h.step(START, (100, 400))
    h.step(PINCHING, (200, 400))
    h.step(PINCHING, (200, 10))  # dragged up into the toolbar band
    assert len(h.app.scene.elements) == 2
    h.step(PINCHING, (300, 400))  # coming back out while still pinched: no new stroke
    h.step(STOP, (300, 400))
    assert len(h.app.scene.elements) == 2


def test_eraser_removes_ink_with_single_undo(tmp_path) -> None:
    h = _AppHarness(tmp_path)
    h.stroke(_line(100, 300, 500, 300))
    assert h.key("e") and h.app.active_tool is ToolType.ERASER
    h.stroke(_line(80, 250, 80, 350) + _line(80, 300, 560, 300))
    assert h.app.scene.elements == []
    h.key("z")
    assert len(h.app.scene.elements) == 1  # the whole erase drag is one undo step
    assert h.key("e") and h.app.active_tool is ToolType.PEN


def test_eraser_size_keys(tmp_path) -> None:
    h = _AppHarness(tmp_path)
    h.key("e")
    before = h.app.eraser_size
    h.key("+")
    assert h.app.eraser_size > before and h.app.brush_size == 5


def test_lasso_selects_ink(tmp_path) -> None:
    h = _AppHarness(tmp_path)
    h.stroke(_line(250, 300, 350, 300))
    assert h.key("l") and h.app.active_tool is ToolType.LASSO
    h.stroke(_circle(300, 300, 120))
    h.step(HOVER, (300, 300))
    box = h.app.scene.selection_box
    assert box is not None and box.element_ids
    assert h.app.snapshot(h.t).selection_box is box
    assert h.key("l") and h.app.active_tool is ToolType.PEN
    assert h.app.scene.selection_box is None


def test_hold_to_snap_replaces_stroke_with_shape(tmp_path) -> None:
    h = _AppHarness(tmp_path)
    h.stroke(_circle(320, 260, 110), dwell_at_end=0.8, hold_frames=8)
    elements = h.app.scene.elements
    assert len(elements) == 1
    assert type(elements[0]).__name__ == "ShapeElement"


def test_auto_shape_toggle_disables_snap(tmp_path) -> None:
    h = _AppHarness(tmp_path)
    assert h.key("a") and h.app.auto_shape is False
    h.stroke(_circle(320, 260, 110), dwell_at_end=0.8, hold_frames=8)
    assert type(h.app.scene.elements[0]).__name__ == "StrokeElement"


def test_hotkeys_cycle_modes_and_toggles(tmp_path) -> None:
    h = _AppHarness(tmp_path)
    app = h.app
    h.key("m")
    h.key("m")
    assert h.pipe.modes == [TrackerMode.ONE_EURO, TrackerMode.RAW]
    assert app.snapshot(h.t).tracker_mode is TrackerMode.RAW
    h.key("m")
    assert app.tracker_mode is TrackerMode.KALMAN
    assert [app.canvas_mode] + [h.key("t") and app.canvas_mode for _ in range(3)] == [
        CanvasMode.OVERLAY, CanvasMode.SPLIT, CanvasMode.FULL_CANVAS, CanvasMode.OVERLAY]
    h.key("d")
    assert app.show_debug and app.snapshot(h.t).show_debug_overlay
    h.key("h")
    assert app.hud.show_help
    h.key("k")
    assert app.hud.show_skeleton is False
    for i, name in enumerate(COLOR_ORDER):
        h.key(str(i + 1))
        assert app.color_name == name
    assert h.key("x") is False


def test_toolbar_save_counts_down_and_key_s_is_instant(tmp_path) -> None:
    h = _AppHarness(tmp_path)
    h.app.apply_action(UIAction(UIActionType.CAPTURE_SAVE), h.t)
    assert h.app.snapshot(h.t).countdown_remaining_sec == pytest.approx(3.0)
    h.app.capture.cancel()
    h.key("s")
    h.step()
    assert h.app.last_capture_path and os.path.isfile(h.app.last_capture_path)


def test_capture_is_clean_while_display_has_hud(tmp_path) -> None:
    h = _AppHarness(tmp_path)
    h.stroke(_line(100, 300, 500, 300))
    h.key("d")
    h.key("s")
    display = h.step(HOVER, (320, 200))
    saved = cv2.imread(h.app.last_capture_path, cv2.IMREAD_UNCHANGED)
    assert saved.shape == (AH, AW, 3)
    band = h.app.toolbar.toolbar_rect[3]
    assert np.array_equal(saved[:band], h.camera[:band])          # no toolbar
    assert np.array_equal(saved[-32:], h.camera[-32:])            # no HUD status bar
    assert not np.array_equal(display[:band], h.camera[:band])    # ...but the display has them
    assert tuple(saved[300, 300]) == PALETTE_CYAN                  # ink is in the capture
    assert h.app.snapshot(h.t).toast_message.startswith("Saved")


PALETTE_CYAN = tuple(__import__("src.contracts", fromlist=["PALETTE"]).PALETTE["cyan"])


class _FakeFaceEngine:
    enabled = True

    def __init__(self) -> None:
        self.processed = 0
        self.closed = False

    def process(self, frame, ts):
        self.processed += 1
        return FaceEmojiState(detected=True, center_xy=(500.0, 250.0), face_size_px=80.0,
                              expression="smile", emoji_char=EXPRESSION_EMOJI["smile"])

    def render(self, frame, state):
        cv2.circle(frame, (500, 250), 30, (0, 0, 255) + ((255,) if frame.shape[2] == 4 else ()), -1)
        return frame

    def close(self):
        self.closed = True


def test_face_emoji_toggle_lazy_engine_and_capture_layer(tmp_path) -> None:
    created = []

    def factory():
        created.append(_FakeFaceEngine())
        return created[-1]

    h = _AppHarness(tmp_path, face_engine_factory=factory)
    h.step()
    assert created == []  # no model loaded until the user enables it
    h.key("f")
    assert h.app.face_enabled and len(created) == 1
    h.key("s")
    h.step()
    for _ in range(15):  # let the 0.4 s shutter flash fade
        display = h.step()
    assert tuple(display[250, 500]) == (0, 0, 255)
    saved = cv2.imread(h.app.last_capture_path)
    assert tuple(saved[250, 500]) == (0, 0, 255)  # emoji layer goes into Clean Capture
    h.key("f")
    assert not h.app.face_enabled
    h.app.close()
    assert created[0].closed and h.pipe.closed


def test_face_toggle_without_model_stays_off_with_toast(tmp_path) -> None:
    h = _AppHarness(tmp_path, face_engine_factory=lambda: FaceEmojiEngine(model_path="missing/face.task"))
    h.key("f")
    assert h.app.face_enabled is False
    assert "setup_models.py --with-face" in h.app.snapshot(h.t).toast_message
    h.step()  # keeps running


@pytest.mark.parametrize("mode", ["--demo", "--synthetic"])
def test_headless_main_runs_and_saves_frames(tmp_path, monkeypatch, mode) -> None:
    monkeypatch.chdir(tmp_path)
    assert run_module.main([mode, "--save-frames", "3", "--width", "640", "--height", "360",
                            "--output-dir", str(tmp_path / "caps")]) == 0
    frames = sorted(tmp_path.glob("test_frame_*.png"))
    assert len(frames) == 3
    assert cv2.imread(str(frames[0])).shape == (360, 640, 3)


def test_sad_fallback_face_has_a_blue_tear() -> None:
    sad = emoji_module.draw_fallback_face("sad", 128)
    neutral = emoji_module.draw_fallback_face("neutral", 128)
    assert sad.shape == (128, 128, 4)
    blue = (sad[..., 0] > 180) & (sad[..., 2] < 120) & (sad[..., 3] > 200)
    assert blue.sum() > 30
    assert not np.array_equal(sad, neutral)


# --- Optional sad-face CNN (OpenCV Zoo MobileFaceNet FER) -------------------

import src.face.expression_classifier as fer_module
from src.face import ExpressionClassifier


def _face_points_5(center=(320.0, 240.0), eye_span=100.0):
    pts = _face_points(center=center, eye_span=eye_span)
    cx, cy = center
    pts[1] = (cx, cy + 0.4 * eye_span)                       # nose tip
    pts[61] = (cx - 0.4 * eye_span, cy + 0.8 * eye_span)    # mouth corners
    pts[291] = (cx + 0.4 * eye_span, cy + 0.8 * eye_span)
    return pts


def test_five_points_order_is_mirror_safe() -> None:
    pts = _face_points_5()
    five = fer_module.five_points(pts)
    assert five.shape == (5, 2) and five.dtype == np.float32
    assert five[0, 0] < five[1, 0] and five[3, 0] < five[4, 0]  # left before right on screen
    mirrored = pts.copy()
    mirrored[:, 0] = 640 - mirrored[:, 0]
    m5 = fer_module.five_points(mirrored)
    assert m5[0, 0] < m5[1, 0] and m5[3, 0] < m5[4, 0]
    assert fer_module.five_points(pts[:100]) is None
    bad = pts.copy(); bad[1] = (np.nan, 0)
    assert fer_module.five_points(bad) is None


def test_align_face_maps_points_onto_template() -> None:
    frame = np.zeros((480, 640, 3), np.uint8)
    five = fer_module.five_points(_face_points_5())
    for x, y in five:
        cv2.circle(frame, (int(x), int(y)), 4, (255, 255, 255), -1)
    face = fer_module.align_face(frame, five)
    assert face.shape == (112, 112, 3)
    # the bright dots land near the template positions
    for tx, ty in fer_module.ARCFACE_TEMPLATE:
        assert face[int(ty) - 4:int(ty) + 5, int(tx) - 4:int(tx) + 5].max() > 100
    assert fer_module.align_face(np.zeros((480, 640, 4), np.uint8), five).shape == (112, 112, 3)


class _FakeNet:
    def __init__(self, logits) -> None:
        self.logits = np.asarray(logits, np.float32).reshape(1, -1)
        self.blobs = []

    def setInput(self, blob):
        self.blobs.append(blob)

    def forward(self):
        return self.logits


def test_classifier_softmaxes_logits() -> None:
    logits = [0, 0, 0, 0, 0, 3.0, 0]
    clf = ExpressionClassifier(net=_FakeNet(logits))
    probs = clf.predict(FRAME, _face_points_5())
    assert set(probs) == set(fer_module.FER_LABELS)
    assert sum(probs.values()) == pytest.approx(1.0)
    assert max(probs, key=probs.get) == "sad"
    blob = clf._net.blobs[0]
    assert blob.shape == (1, 3, 112, 112) and blob.min() >= -1.0 and blob.max() <= 1.0


def test_classifier_disabled_without_model_and_on_bad_input() -> None:
    clf = ExpressionClassifier("missing/fer.onnx")
    assert not clf.enabled and "not found" in clf.disabled_reason
    assert clf.predict(FRAME, _face_points_5()) is None
    assert ExpressionClassifier(net=_FakeNet([1, 2, 3])).predict(FRAME, _face_points_5()) is None
    assert ExpressionClassifier(net=_FakeNet([0] * 7)).predict(FRAME, np.zeros((10, 2))) is None


def test_map_blendshapes_uses_cnn_sad_probability() -> None:
    assert map_blendshapes({}, sad_prob=0.8)[0] == "sad"
    assert map_blendshapes({}, sad_prob=face_module.SAD_PROB_MIN)[0] == "neutral"  # strict
    assert map_blendshapes({}, sad_prob=None)[0] == "neutral"
    # clear blendshape expressions still win over the CNN
    assert map_blendshapes({"mouthSmileLeft": 0.6, "mouthSmileRight": 0.6}, sad_prob=0.9)[0] == "smile"
    assert map_blendshapes({"jawOpen": 0.8}, sad_prob=0.9)[0] == "surprise"


def test_engine_smooths_cnn_sad_probability() -> None:
    class _Seq:
        enabled = True

        def __init__(self, ps):
            self.ps = list(ps)

        def predict(self, frame, pts):
            return {"sad": self.ps.pop(0)}

    fake = _FakeFaceLandmarker(points=_face_points_5(), scores={})
    engine = FaceEmojiEngine(landmarker=fake, infer_every=1, classifier=_Seq([0.9, 0.0, 0.9, 0.9]))
    exprs = [engine.process(FRAME, i / 30).expression for i in range(4)]
    # 0.9 -> sad; one 0.0 frame drops the EMA to 0.45 (not > 0.45) -> neutral; recovers next frame
    assert exprs == ["sad", "neutral", "sad", "sad"]


def test_engine_without_cnn_by_default_when_landmarker_injected() -> None:
    engine, _ = _engine(points=_face_points(), scores={})
    assert engine.classifier is None


@pytest.mark.skipif(not os.path.isfile(fer_module.FER_MODEL_PATH), reason="FER model not downloaded")
def test_real_fer_model_loads_and_is_fast() -> None:
    clf = ExpressionClassifier()
    assert clf.enabled
    frame = np.random.default_rng(0).integers(0, 255, (480, 640, 3), dtype=np.uint8)
    pts = _face_points_5()
    clf.predict(frame, pts)  # warm-up
    t0 = time.perf_counter()
    for _ in range(10):
        probs = clf.predict(frame, pts)
    ms = (time.perf_counter() - t0) / 10 * 1000
    assert sum(probs.values()) == pytest.approx(1.0, abs=1e-5)
    assert ms < 25.0, ms


# ===========================================================================
# Open palm -> fist capture gesture (src/capture/hand_gesture.py + run.py)
# ===========================================================================

from dataclasses import replace as _dc_replace

from src.capture import HandShape, PalmFistTrigger, TriggerState, classify_hand_shape, finger_straightness

_FINGER_MCPS_X = (-0.03, -0.01, 0.01, 0.03)
_BONES_M = (0.040, 0.025, 0.020)


def _hand_3d(curl_deg: float = 0.0, curl_ring_pinky_deg: float = None) -> np.ndarray:
    """Synthetic 21x3 world hand: every finger joint bends by `curl_deg` toward the palm."""
    pts = np.zeros((21, 3))
    pts[1:5] = [(-0.04, -0.02, 0.0), (-0.055, -0.04, 0.0), (-0.065, -0.06, 0.0), (-0.07, -0.075, 0.0)]
    for k, x in enumerate(_FINGER_MCPS_X):
        deg = curl_deg if (curl_ring_pinky_deg is None or k < 2) else curl_ring_pinky_deg
        base = 5 + 4 * k
        p = np.array([x, -0.09, 0.0])
        pts[base] = p
        for j, length in enumerate(_BONES_M):
            a = math.radians(deg * (j + 1))
            p = p + length * np.array([0.0, -math.cos(a), math.sin(a)])
            pts[base + j + 1] = p
    return pts


def _rotate(pts: np.ndarray, yaw: float, pitch: float, scale: float = 1.0) -> np.ndarray:
    cy, sy, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    return (pts @ (ry @ rx).T) * scale + np.array([0.1, -0.2, 0.5])


PALM, FIST, TWO_FINGER = _hand_3d(0.0), _hand_3d(75.0), _hand_3d(0.0, curl_ring_pinky_deg=80.0)


def test_hand_shape_classification() -> None:
    assert classify_hand_shape(PALM) is HandShape.OPEN_PALM
    assert classify_hand_shape(FIST) is HandShape.FIST
    assert classify_hand_shape(TWO_FINGER) is HandShape.OTHER      # 2-finger hover is not a palm
    assert classify_hand_shape(_hand_3d(55.0)) is HandShape.OTHER  # half-closed: neither
    assert classify_hand_shape(None) is HandShape.OTHER
    assert classify_hand_shape(np.full((21, 3), np.nan)) is HandShape.OTHER
    assert finger_straightness(np.zeros((5, 3))) is None


def test_hand_shape_is_rotation_and_scale_invariant() -> None:
    for yaw, pitch, scale in ((0.8, -0.5, 1.0), (-1.2, 0.9, 0.7), (2.5, 0.3, 1.3)):
        assert classify_hand_shape(_rotate(PALM, yaw, pitch, scale)) is HandShape.OPEN_PALM
        assert classify_hand_shape(_rotate(FIST, yaw, pitch, scale)) is HandShape.FIST


def _feed(trigger: PalmFistTrigger, hand, t0: float, seconds: float, fps: float = 30.0):
    """Feed `hand` for `seconds`; returns (fired_count, end_time)."""
    fired, n = 0, int(round(seconds * fps))
    for i in range(n):
        fired += trigger.update(hand, t0 + i / fps)
    return fired, t0 + n / fps


def test_palm_then_fist_fires_exactly_once() -> None:
    trig = PalmFistTrigger()
    fired, t = _feed(trig, PALM, 0.0, 0.5)
    assert fired == 0 and trig.state is TriggerState.ARMED
    fired, t = _feed(trig, FIST, t, 1.0)          # holding the fist does not repeat
    assert fired == 1 and trig.state is TriggerState.LATCHED
    fired, t = _feed(trig, PALM, t, 0.5)
    assert trig.state is TriggerState.ARMED       # re-opened and held: armed again
    fired, _ = _feed(trig, FIST, t, 0.3)
    assert fired == 1                             # ... and a second photo works


def test_fist_alone_or_brief_palm_does_not_fire() -> None:
    trig = PalmFistTrigger()
    assert _feed(trig, FIST, 0.0, 1.0)[0] == 0
    trig = PalmFistTrigger()
    _, t = _feed(trig, PALM, 0.0, 0.15)           # shorter than palm_hold_sec
    assert trig.state is TriggerState.IDLE
    assert _feed(trig, FIST, t, 1.0)[0] == 0


def test_fist_hold_rejects_single_noisy_frame() -> None:
    trig = PalmFistTrigger()
    _, t = _feed(trig, PALM, 0.0, 0.5)
    assert not trig.update(FIST, t)               # one fist frame is not enough
    assert not trig.update(PALM, t + 1 / 30)
    assert trig.state is TriggerState.ARMED


def test_arm_window_expires_and_lost_hand_resets() -> None:
    trig = PalmFistTrigger(fist_window_sec=1.0)
    _, t = _feed(trig, PALM, 0.0, 0.5)
    _, t = _feed(trig, TWO_FINGER, t, 1.2)        # wandered off for longer than the window
    assert trig.state is TriggerState.IDLE
    assert _feed(trig, FIST, t, 0.5)[0] == 0

    trig = PalmFistTrigger()
    _, t = _feed(trig, PALM, 0.0, 0.5)
    trig.update(None, t)                          # hand left the frame
    assert trig.state is TriggerState.IDLE
    assert _feed(trig, FIST, t, 0.5)[0] == 0


def test_closing_motion_through_other_shapes_still_fires() -> None:
    trig = PalmFistTrigger()
    _, t = _feed(trig, PALM, 0.0, 0.5)
    for deg in (20, 40, 55, 65):                  # natural closing passes through OTHER
        trig.update(_hand_3d(deg), t)
        t += 1 / 30
    assert _feed(trig, FIST, t, 0.3)[0] == 1


def test_trigger_rejects_bad_thresholds() -> None:
    with pytest.raises(ValueError):
        PalmFistTrigger(open_min=0.6, fist_max=0.7)


class _PosePipeline(_ScriptedPipeline):
    """Scripted pipeline whose frames carry a pose with chosen 3D world landmarks."""

    def __init__(self) -> None:
        super().__init__()
        self.world = None

    def process(self, frame_bgr, timestamp):
        frame = super().process(frame_bgr, timestamp)
        if self.world is None:
            return frame
        pose = _FakePose()
        pose.world_landmarks_3d = np.asarray(self.world, dtype=np.float64)
        return _dc_replace(frame, pose=pose)



def _gesture_harness(tmp_path, **kwargs) -> _AppHarness:
    h = _AppHarness(tmp_path, **kwargs)
    h.pipe = _PosePipeline()
    h.app.pipeline = h.pipe
    return h


def _hold(h: _AppHarness, world, seconds: float, pinch=HOVER, xy=(320.0, 300.0)) -> None:
    h.pipe.world = world
    for _ in range(int(round(seconds * 30))):
        h.step(pinch, xy)


def test_app_palm_then_fist_starts_countdown_and_saves(tmp_path) -> None:
    h = _gesture_harness(tmp_path)
    _hold(h, PALM, 0.5)
    assert h.app.snapshot(h.t).countdown_remaining_sec is None
    _hold(h, FIST, 0.3)
    snap = h.app.snapshot(h.t)
    assert snap.countdown_remaining_sec is not None
    assert snap.toast_message.startswith("Fist detected")
    _hold(h, None, 3.2)                           # hand leaves the shot, countdown runs out
    assert h.app.last_capture_path and os.path.isfile(h.app.last_capture_path)


def test_app_fist_gesture_never_draws_even_if_tracking_reports_draw(tmp_path) -> None:
    h = _gesture_harness(tmp_path)
    _hold(h, PALM, 0.5)
    h.pipe.world = FIST                           # tracking noise: the fist frames claim "draw"
    h.step(START, (320.0, 300.0))
    for i in range(10):
        h.step(PINCHING, (330.0 + 5 * i, 300.0))
    h.step(STOP, (380.0, 300.0))
    assert h.app.scene.elements == []
    assert h.app.snapshot(h.t).countdown_remaining_sec is not None


def test_app_palm_rest_does_not_block_one_finger_drawing(tmp_path) -> None:
    h = _gesture_harness(tmp_path)
    _hold(h, PALM, 0.5)                           # resting open palm arms the trigger ...
    h.pipe.world = _hand_3d(0.0, curl_ring_pinky_deg=80.0)
    h.stroke(_line(100, 300, 400, 300))           # ... but 1F drawing right after still works
    assert len(h.app.scene.elements) == 1


def test_app_gesture_capture_can_be_disabled(tmp_path) -> None:
    h = _gesture_harness(tmp_path, gesture_capture=False)
    _hold(h, PALM, 0.5)
    _hold(h, FIST, 0.5)
    assert h.app.snapshot(h.t).countdown_remaining_sec is None


def test_no_gesture_capture_cli_flag() -> None:
    assert run_module.parse_args([]).no_gesture_capture is False
    assert run_module.parse_args(["--no-gesture-capture"]).no_gesture_capture is True


# ===========================================================================
# Mouse input on the toolbar + black ink
# ===========================================================================

def test_toolbar_mouse_click_fires_button_immediately() -> None:
    tb = AirToolbar(1280, 720)
    tb.draw(np.zeros((720, 1280, 3), np.uint8), AppStateSnapshot(can_undo=True))
    assert tb.click(_center(tb, "tool_lasso")) == UIAction(UIActionType.SET_TOOL, ToolType.LASSO)
    assert tb.click(_center(tb, "tool_lasso")) is not None    # no dwell latch / cooldown for clicks
    assert tb.click(_center(tb, "undo")) == UIAction(UIActionType.UNDO)
    assert tb.click((640.0, 400.0)) is None                     # canvas, not a button


def test_toolbar_mouse_click_ignores_disabled_buttons() -> None:
    tb = AirToolbar(1280, 720)
    tb.draw(np.zeros((720, 1280, 3), np.uint8), AppStateSnapshot(can_undo=False, can_redo=False))
    assert tb.click(_center(tb, "undo")) is None
    assert tb.click(_center(tb, "redo")) is None


def test_toolbar_mouse_hover_highlights_button() -> None:
    tb = AirToolbar(1280, 720)
    state = AppStateSnapshot()
    idle = tb.draw(np.full((720, 1280, 3), 90, np.uint8), state)
    tb.mouse_move(_center(tb, "clear"))
    hover = tb.draw(np.full((720, 1280, 3), 90, np.uint8), state)
    r = tb.button("clear").rect
    assert not np.array_equal(_region(idle, r), _region(hover, r))
    tb.mouse_move(None)
    again = tb.draw(np.full((720, 1280, 3), 90, np.uint8), state)
    assert np.array_equal(_region(idle, r), _region(again, r))


def test_app_mouse_clicks_drive_toolbar(tmp_path) -> None:
    h = _AppHarness(tmp_path)
    h.step()
    tb = h.app.toolbar
    assert h.app.handle_mouse(cv2.EVENT_LBUTTONDOWN, *map(int, _center(tb, "tool_eraser")), h.t)
    assert h.app.active_tool is ToolType.ERASER
    assert h.app.handle_mouse(cv2.EVENT_LBUTTONDOWN, *map(int, _center(tb, "color_black")), h.t)
    assert h.app.color_name == "black" and h.app.active_tool is ToolType.PEN
    assert not h.app.handle_mouse(cv2.EVENT_LBUTTONDOWN, 320, 300, h.t)      # canvas click: no-op
    assert not h.app.handle_mouse(cv2.EVENT_MOUSEMOVE, *map(int, _center(tb, "save")), h.t)
    assert not h.app.handle_mouse(cv2.EVENT_RBUTTONDOWN, *map(int, _center(tb, "clear")), h.t)


def test_app_mouse_save_is_instant(tmp_path) -> None:
    h = _AppHarness(tmp_path)
    h.stroke(_line(100, 300, 500, 300))
    assert h.app.handle_mouse(cv2.EVENT_LBUTTONDOWN, *map(int, _center(h.app.toolbar, "save")), h.t)
    h.step()
    assert h.app.last_capture_path and os.path.isfile(h.app.last_capture_path)


def test_black_ink_in_palette_hotkey_and_capture(tmp_path) -> None:
    assert "black" in COLOR_ORDER and PALETTE["black"] == (0, 0, 0)
    assert COLOR_ORDER.index("black") == 7
    h = _AppHarness(tmp_path)
    assert h.key("8") and h.app.color_name == "black"
    h.stroke(_line(100, 300, 500, 300))
    assert h.app.scene.elements[0].color_bgr == (0, 0, 0)
    h.key("s")
    h.step()
    saved = cv2.imread(h.app.last_capture_path)
    assert tuple(saved[300, 300]) == (0, 0, 0)                 # black ink survives Clean Capture
    assert not np.array_equal(saved[300, 300], h.camera[300, 300])


def test_black_swatch_has_visible_outline_on_dark_dock() -> None:
    tb = AirToolbar(1280, 720)
    out = tb.draw(np.zeros((720, 1280, 3), np.uint8), AppStateSnapshot(active_color_name="cyan"))
    x1, y1, x2, y2 = tb.button("color_black").rect
    assert out[y1:y2, x1:x2].max() >= 120                      # light ring around the black disc


# ===========================================================================
# Keyboard shortcut hints on toolbar buttons
# ===========================================================================

EXPECTED_HINTS = {
    **{f"color_{name}": str(i + 1) for i, name in enumerate(COLOR_ORDER)},
    "tool_pen": "P", "tool_eraser": "E", "tool_lasso": "L",
    "toggle_shape": "A", "toggle_emoji": "F",
    "undo": "Z", "redo": "Y", "clear": "C", "save": "S", "mode": "T",
}


def test_toolbar_hints_match_hotkeys(tmp_path) -> None:
    tb = AirToolbar(1280, 720)
    assert {b.key: b.hint for b in tb.buttons if b.hint} == EXPECTED_HINTS
    # Every hint is a real hotkey that does what the button does.
    h = _AppHarness(tmp_path)
    for key, hint in EXPECTED_HINTS.items():
        action = h.app.KEY_ACTIONS.get(ord(hint.lower()))
        if action is not None:
            assert action.action_type is tb.button(key).action.action_type, key
    assert h.key("e") and h.app.active_tool is ToolType.ERASER
    assert h.key("p") and h.app.active_tool is ToolType.PEN
    assert h.key("P") and h.app.active_tool is ToolType.PEN


def test_toolbar_hints_are_drawn_inside_buttons() -> None:
    tb = AirToolbar(1280, 720)
    assert tb.show_hints
    with_hints = tb.draw(np.full((720, 1280, 3), 90, np.uint8), AppStateSnapshot())
    for b in tb.buttons:
        b.hint = ""
    without = tb.draw(np.full((720, 1280, 3), 90, np.uint8), AppStateSnapshot())
    for key in ("tool_eraser", "tool_pen", "color_black", "save"):
        r = tb.button(key).rect
        assert not np.array_equal(_region(with_hints, r), _region(without, r)), key


def test_toolbar_hints_hidden_when_buttons_too_small() -> None:
    assert AirToolbar(960, 540).show_hints
    small = AirToolbar(640, 360)
    assert not small.show_hints
    small.draw(np.zeros((360, 640, 3), np.uint8), AppStateSnapshot())  # still renders fine


# ===========================================================================
# Open-hand (5 finger) swipe left / right -> Undo / Redo
# ===========================================================================

from src.capture import PalmSwipeDetector, SwipeDirection, is_five_finger_palm, thumb_straightness


def _thumb_tucked(pts: np.ndarray) -> np.ndarray:
    """Copy of `pts` with the thumb folded across the palm (4 fingers open, thumb closed)."""
    out = pts.copy()
    out[2] = (-0.03, -0.035, 0.01)
    out[3] = (-0.012, -0.05, 0.025)
    out[4] = (-0.03, -0.04, 0.03)
    return out


def _screen(world: np.ndarray, cx: float, cy: float, px_per_m: float = 1200.0) -> np.ndarray:
    """Project a synthetic world hand to screen px with its palm around (cx, cy)."""
    return world[:, :2] * px_per_m + np.array([cx, cy + 0.06 * px_per_m])


def _swipe(det: PalmSwipeDetector, t0: float, x0: float, x1: float, seconds: float, *, y0: float = 400.0,
           y1: float = None, world=None, px_per_m: float = 1200.0, fps: float = 30.0, drop=()):
    """Move a 5-finger palm from x0 to x1; returns (list of fired directions, end time)."""
    world = PALM if world is None else world
    y1 = y0 if y1 is None else y1
    n = max(int(round(seconds * fps)), 1)
    fired = []
    for i in range(n + 1):
        f = i / n
        if i in drop:
            d = det.update(None, None, t0 + i / fps)
        else:
            d = det.update(_screen(world, x0 + (x1 - x0) * f, y0 + (y1 - y0) * f, px_per_m), world, t0 + i / fps)
        if d is not None:
            fired.append(d)
    return fired, t0 + (n + 1) / fps


def test_five_finger_palm_requires_open_thumb() -> None:
    assert is_five_finger_palm(PALM)
    assert is_five_finger_palm(_rotate(PALM, 0.7, -0.4, 0.8))
    assert thumb_straightness(_thumb_tucked(PALM)) < 0.7
    assert not is_five_finger_palm(_thumb_tucked(PALM))
    assert not is_five_finger_palm(FIST)
    assert not is_five_finger_palm(TWO_FINGER)
    assert not is_five_finger_palm(None)


def test_swipe_left_and_right() -> None:
    assert _swipe(PalmSwipeDetector(), 0.0, 900, 500, 0.3)[0] == [SwipeDirection.LEFT]
    assert _swipe(PalmSwipeDetector(), 0.0, 400, 800, 0.3)[0] == [SwipeDirection.RIGHT]


def test_slow_drift_vertical_and_short_moves_do_not_fire() -> None:
    assert _swipe(PalmSwipeDetector(), 0.0, 900, 500, 2.0)[0] == []                    # slow drift
    assert _swipe(PalmSwipeDetector(), 0.0, 600, 600, 0.3, y0=200, y1=600)[0] == []    # vertical
    assert _swipe(PalmSwipeDetector(), 0.0, 900, 700, 0.3, y0=200, y1=500)[0] == []    # steep diagonal
    assert _swipe(PalmSwipeDetector(), 0.0, 700, 600, 0.2)[0] == []                    # too short


def test_swipe_needs_open_five_finger_hand() -> None:
    assert _swipe(PalmSwipeDetector(), 0.0, 900, 500, 0.3, world=_thumb_tucked(PALM))[0] == []
    assert _swipe(PalmSwipeDetector(), 0.0, 900, 500, 0.3, world=FIST)[0] == []
    assert _swipe(PalmSwipeDetector(), 0.0, 900, 500, 0.3, world=TWO_FINGER)[0] == []


def test_return_motion_after_swipe_is_ignored() -> None:
    det = PalmSwipeDetector()
    fired, t = _swipe(det, 0.0, 900, 500, 0.3)
    assert fired == [SwipeDirection.LEFT]
    fired, t = _swipe(det, t, 500, 900, 0.3)          # bringing the hand back quickly
    assert fired == []
    fired, _ = _swipe(det, t + 1.0, 500, 900, 0.3)    # a deliberate redo later still works
    assert fired == [SwipeDirection.RIGHT]


def test_repeated_same_direction_swipes() -> None:
    det = PalmSwipeDetector()
    fired, t = _swipe(det, 0.0, 1000, 600, 0.3)
    fired2, t = _swipe(det, t + 0.5, 1000, 600, 0.3)  # hand repositioned (not seen) then swiped again
    assert fired + fired2 == [SwipeDirection.LEFT, SwipeDirection.LEFT]


def test_swipe_tolerates_blurred_frames_and_far_hands() -> None:
    assert _swipe(PalmSwipeDetector(), 0.0, 900, 500, 0.3, drop=(3, 4))[0] == [SwipeDirection.LEFT]
    # Palm ~108 px at 1200 px/m (needs ~174 px); twice as far it is ~54 px (needs ~87 px):
    # the same 150 px move is a swipe for the far hand only.
    assert _swipe(PalmSwipeDetector(), 0.0, 700, 550, 0.3, px_per_m=600.0)[0] == [SwipeDirection.LEFT]
    assert _swipe(PalmSwipeDetector(), 0.0, 700, 550, 0.3, px_per_m=1200.0)[0] == []


def test_swipe_rejects_bad_config() -> None:
    with pytest.raises(ValueError):
        PalmSwipeDetector(min_dist_palms=0.0)


class _SwipePipeline(_PosePipeline):
    """Pose pipeline whose frames also carry chosen screen landmarks."""

    def __init__(self) -> None:
        super().__init__()
        self.pixel = None

    def process(self, frame_bgr, timestamp):
        frame = super().process(frame_bgr, timestamp)
        if frame.pose is not None and self.pixel is not None:
            frame.pose.landmarks_pixel = np.asarray(self.pixel, dtype=np.float64)
        return frame


def _app_swipe(h: _AppHarness, x0: float, x1: float, seconds: float = 0.3, world=None) -> None:
    world = PALM if world is None else world
    n = int(round(seconds * 30))
    h.pipe.world = world
    for i in range(n + 1):
        h.pipe.pixel = _screen(world, x0 + (x1 - x0) * i / n, 360.0, 900.0)
        h.step(HOVER, (300.0, 300.0))
    h.pipe.world = h.pipe.pixel = None


def _swipe_harness(tmp_path, **kwargs) -> _AppHarness:
    h = _AppHarness(tmp_path, **kwargs)
    h.pipe = _SwipePipeline()
    h.app.pipeline = h.pipe
    return h


def test_app_swipe_left_undoes_and_right_redoes(tmp_path) -> None:
    h = _swipe_harness(tmp_path)
    for y in (200, 300, 400):
        h.stroke(_line(100, y, 300, y))
    assert len(h.app.scene.elements) == 3
    _app_swipe(h, 500, 200)
    assert len(h.app.scene.elements) == 2
    assert h.app.snapshot(h.t).toast_message == "<< Undo"
    for _ in range(30):
        h.step()                                    # > reverse cooldown
    _app_swipe(h, 200, 500)
    assert len(h.app.scene.elements) == 3
    assert h.app.snapshot(h.t).toast_message == "Redo >>"


def test_app_swipe_with_nothing_to_undo_says_so(tmp_path) -> None:
    h = _swipe_harness(tmp_path)
    _app_swipe(h, 500, 200)
    assert h.app.snapshot(h.t).toast_message == "Nothing to undo"


def test_app_swipe_can_be_disabled(tmp_path) -> None:
    h = _swipe_harness(tmp_path, swipe_undo=False)
    h.stroke(_line(100, 300, 300, 300))
    _app_swipe(h, 500, 200)
    assert len(h.app.scene.elements) == 1
    assert run_module.parse_args(["--no-swipe"]).no_swipe is True
    assert run_module.parse_args([]).no_swipe is False
