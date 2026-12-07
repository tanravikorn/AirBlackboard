"""
test_ui_capture_face.py - Dev 4 unit tests (UI, Capture, Face Emoji).

[T16] Clean Composite PNG exporter (zero HUD) + instant / 3 s countdown capture,
shutter flash and toast.
[T17] Air-Toolbar v2: responsive layout, hover-dwell / pinch-tap -> UIAction.

All timing APIs take an explicit `now` / `timestamp` (seconds) so tests are fully
deterministic and nothing ever sleeps.
"""

from __future__ import annotations

import ast
from datetime import datetime
import inspect
import itertools
import os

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
    AppStateSnapshot,
    CanvasMode,
    CaptureExporterProtocol,
    PinchState,
    ToolType,
    UIAction,
    UIActionType,
)
from src.ui import AirToolbar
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
