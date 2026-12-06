"""
test_ui_capture_face.py - Dev 4 unit tests (UI, Capture, Face Emoji).

[T16] Clean Composite PNG exporter (zero HUD) + instant / 3 s countdown capture,
shutter flash and toast. All timing APIs take an explicit `now` (seconds) so tests
are fully deterministic and nothing ever sleeps.
"""

from __future__ import annotations

from datetime import datetime
import inspect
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
from src.contracts import CaptureExporterProtocol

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
