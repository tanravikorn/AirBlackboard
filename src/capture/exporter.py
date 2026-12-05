"""
exporter.py - [T16] Clean Composite Capture Exporter (Dev 4).

Clean Capture Invariant: a capture is built ONLY from
`[camera_bgr, emoji_layer_bgra (optional), drawing_bgra]`, never from the
display frame, so the toolbar, hand skeleton, Lasso handles and debug HUD can
never leak into a saved PNG.

Also provides the non-blocking capture feedback used by run.py ([T19]):
instant (`S` key) or 3 s countdown (Toolbar Save) capture, a decaying shutter
flash and a toast. Every timing API takes an explicit `now` in seconds
(e.g. `time.monotonic()`) and returns immediately; nothing sleeps.

Typical main-loop wiring:

    now = time.monotonic()
    if key == ord("s"):
        capture.request_instant()
    elif action.action_type == UIActionType.CAPTURE_SAVE:
        capture.request(now)
    if capture.poll(now):
        capture.capture(camera_bgr, scene.render_drawing_layer(), emoji_layer, now)
    state.countdown_remaining_sec = capture.countdown_remaining(now)
    state.toast_message = capture.toast_message(now)
    flash = capture.flash_alpha(now)   # HUD blends white at this opacity

`poll()` and `capture()` are separate so the clean layers are only rendered
on the one frame where the shutter actually fires.
"""

from __future__ import annotations

from datetime import datetime
import os
from typing import Callable, Optional

import cv2
import numpy as np

FILENAME_PREFIX: str = "airblackboard"
DEFAULT_COUNTDOWN_SEC: float = 3.0
DEFAULT_TOAST_SEC: float = 2.5
DEFAULT_FLASH_SEC: float = 0.4


# ---------------------------------------------------------------------------
# Pixel compositing
# ---------------------------------------------------------------------------

def _require_layer(name: str, img: np.ndarray, channels: int) -> None:
    """Raise ValueError unless `img` is a uint8 (H, W, channels) array."""
    if not isinstance(img, np.ndarray):
        raise ValueError(f"{name} must be a numpy array, got {type(img).__name__}")
    if img.dtype != np.uint8:
        raise ValueError(f"{name} must be uint8, got {img.dtype}")
    if img.ndim != 3 or img.shape[2] != channels:
        raise ValueError(f"{name} must have shape (H, W, {channels}), got {img.shape}")


def alpha_over(base_bgr: np.ndarray, layer_bgra: np.ndarray) -> np.ndarray:
    """
    Composite a straight-alpha BGRA layer over a BGR image using integer math.

    Uses uint16 intermediates with round-half-up, so alpha 0 keeps the base
    exactly and alpha 255 copies the layer exactly. Only the bounding box of
    non-transparent pixels is blended, since drawings and emoji are usually
    sparse. Returns a new uint8 array.
    """
    out = base_bgr.copy()
    alpha_full = layer_bgra[..., 3]
    rows = np.flatnonzero(alpha_full.any(axis=1))
    if rows.size == 0:
        return out
    cols = np.flatnonzero(alpha_full.any(axis=0))
    y0, y1, x0, x1 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1

    roi = layer_bgra[y0:y1, x0:x1]
    alpha = roi[..., 3:4].astype(np.uint16)
    fg = roi[..., :3].astype(np.uint16)
    bg = out[y0:y1, x0:x1].astype(np.uint16)
    out[y0:y1, x0:x1] = ((fg * alpha + bg * (255 - alpha) + 127) // 255).astype(np.uint8)
    return out


class CleanCaptureExporter:
    """
    Implements `CaptureExporterProtocol`.

    Args:
        clock: Returns the wall-clock time used in capture filenames.
            Injectable for deterministic tests; defaults to `datetime.now`.
    """

    def __init__(self, clock: Callable[[], datetime] = datetime.now) -> None:
        self._clock = clock

    def compose_clean_frame(
        self,
        camera_bgr: np.ndarray,
        drawing_bgra: np.ndarray,
        emoji_layer_bgra: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Build the clean composite: camera, then emoji, then drawing on top.

        `camera_bgr` should already be mirrored the same way as the display.
        All layers must share the camera's (H, W) in pixels. Inputs are never
        modified; a new (H, W, 3) uint8 BGR array is returned.

        Raises:
            ValueError: On wrong dtype, channel count, or mismatched size.
        """
        _require_layer("camera_bgr", camera_bgr, 3)
        _require_layer("drawing_bgra", drawing_bgra, 4)
        size = camera_bgr.shape[:2]
        if drawing_bgra.shape[:2] != size:
            raise ValueError(
                f"drawing_bgra size {drawing_bgra.shape[:2]} != camera size {size}"
            )

        out = camera_bgr
        if emoji_layer_bgra is not None:
            _require_layer("emoji_layer_bgra", emoji_layer_bgra, 4)
            if emoji_layer_bgra.shape[:2] != size:
                raise ValueError(
                    f"emoji_layer_bgra size {emoji_layer_bgra.shape[:2]} != camera size {size}"
                )
            out = alpha_over(out, emoji_layer_bgra)
        return alpha_over(out, drawing_bgra)

    def save_png(self, clean_bgr: np.ndarray, output_dir: str = "captures") -> str:
        """
        Write `clean_bgr` as a lossless PNG and return the saved file path.

        Files are named `airblackboard_YYYYMMDD_HHMMSS.png`; if that name
        exists (two captures in the same second), `_1`, `_2`, ... is appended
        so a capture never overwrites another. `output_dir` is created if missing.

        Raises:
            ValueError: If `clean_bgr` is not a uint8 (H, W, 3) image.
            OSError: If the directory or file cannot be written.
        """
        _require_layer("clean_bgr", clean_bgr, 3)

        ok, buf = cv2.imencode(".png", clean_bgr)
        if not ok:
            raise OSError("cv2.imencode failed to encode PNG")
        data = buf.tobytes()

        os.makedirs(output_dir, exist_ok=True)
        stem = f"{FILENAME_PREFIX}_{self._clock():%Y%m%d_%H%M%S}"

        suffix = 0
        while True:
            name = f"{stem}.png" if suffix == 0 else f"{stem}_{suffix}.png"
            path = os.path.join(output_dir, name)
            try:
                # "xb" fails if the file exists, so concurrent saves cannot clobber.
                # Writing bytes ourselves also handles non-ASCII paths on Windows,
                # which cv2.imwrite does not.
                with open(path, "xb") as fh:
                    fh.write(data)
                return path
            except FileExistsError:
                suffix += 1


# ---------------------------------------------------------------------------
# Non-blocking capture feedback
# ---------------------------------------------------------------------------

class CaptureCountdown:
    """
    One-shot countdown before the capture shutter fires.

    Args:
        duration_sec: Countdown length in seconds (must be > 0).
    """

    def __init__(self, duration_sec: float = DEFAULT_COUNTDOWN_SEC) -> None:
        if duration_sec <= 0:
            raise ValueError(f"duration_sec must be > 0, got {duration_sec}")
        self.duration_sec: float = float(duration_sec)
        self._deadline: Optional[float] = None

    @property
    def is_active(self) -> bool:
        """True while a countdown is running and has not yet fired."""
        return self._deadline is not None

    def start(self, now: float) -> bool:
        """
        Start the countdown at time `now` (s).

        Returns False and leaves the running countdown untouched if one is
        already active, so a repeated Save press does not reset the timer.
        """
        if self.is_active:
            return False
        self._deadline = now + self.duration_sec
        return True

    def cancel(self) -> None:
        """Abort the running countdown without firing."""
        self._deadline = None

    def remaining(self, now: float) -> Optional[float]:
        """Seconds left (clamped at 0.0), or None when idle."""
        if self._deadline is None:
            return None
        return max(0.0, self._deadline - now)

    def update(self, now: float) -> bool:
        """Return True exactly once, on the first call at or after the deadline."""
        if self._deadline is None or now < self._deadline:
            return False
        self._deadline = None
        return True


class ToastNotifier:
    """
    Single short-lived status message; a new message replaces the current one.

    Args:
        default_duration_sec: How long a toast stays visible, in seconds.
    """

    def __init__(self, default_duration_sec: float = DEFAULT_TOAST_SEC) -> None:
        self.default_duration_sec: float = float(default_duration_sec)
        self._message: Optional[str] = None
        self._expires_at: float = 0.0

    def show(self, message: str, now: float, duration_sec: Optional[float] = None) -> None:
        """Display `message` from `now` (s) for `duration_sec` (s, default if None)."""
        duration = self.default_duration_sec if duration_sec is None else float(duration_sec)
        self._message = message
        self._expires_at = now + duration

    def clear(self) -> None:
        """Hide the current toast immediately."""
        self._message = None

    def current(self, now: float) -> Optional[str]:
        """Return the visible message at `now` (s), or None once it has expired."""
        if self._message is None or now >= self._expires_at:
            return None
        return self._message


class CaptureController:
    """
    Instant or countdown capture -> clean composite PNG -> shutter flash + toast.

    Args:
        exporter: Clean frame exporter (a new `CleanCaptureExporter` if None).
        output_dir: Directory that receives PNG captures.
        countdown_sec: Delay between a Toolbar Save request and the shutter (s).
        toast_sec: How long the result toast stays visible (s).
        flash_sec: Time for the shutter flash to decay linearly from 1.0 to 0.0 (s).
    """

    def __init__(
        self,
        exporter: Optional[CleanCaptureExporter] = None,
        output_dir: str = "captures",
        countdown_sec: float = DEFAULT_COUNTDOWN_SEC,
        toast_sec: float = DEFAULT_TOAST_SEC,
        flash_sec: float = DEFAULT_FLASH_SEC,
    ) -> None:
        if flash_sec <= 0:
            raise ValueError(f"flash_sec must be > 0, got {flash_sec}")
        self.exporter = exporter if exporter is not None else CleanCaptureExporter()
        self.output_dir = output_dir
        self.countdown = CaptureCountdown(countdown_sec)
        self.toast = ToastNotifier(toast_sec)
        self.flash_sec: float = float(flash_sec)
        self._instant_pending: bool = False
        self._flash_started_at: Optional[float] = None

    def request(self, now: float) -> bool:
        """Start the countdown (Toolbar Save); False if one is already running."""
        return self.countdown.start(now)

    def request_instant(self) -> None:
        """Capture on the next `poll()` (`S` key); overrides any running countdown."""
        self._instant_pending = True

    def cancel(self) -> None:
        """Abort any pending capture."""
        self.countdown.cancel()
        self._instant_pending = False

    def poll(self, now: float) -> bool:
        """True exactly once, on the frame where a requested capture should fire."""
        if self._instant_pending:
            self._instant_pending = False
            self.countdown.cancel()
            return True
        return self.countdown.update(now)

    def capture(
        self,
        camera_bgr: np.ndarray,
        drawing_bgra: np.ndarray,
        emoji_layer_bgra: Optional[np.ndarray],
        now: float,
    ) -> Optional[str]:
        """
        Compose and save a clean capture immediately, then flash and toast.

        Returns the saved path, or None if writing failed (the error is shown
        as a toast and no flash plays, instead of crashing the render loop).
        Invalid layers still raise ValueError, since that is a programming error.
        """
        self.cancel()
        clean = self.exporter.compose_clean_frame(camera_bgr, drawing_bgra, emoji_layer_bgra)
        try:
            path = self.exporter.save_png(clean, self.output_dir)
        except OSError as exc:
            self.toast.show(f"Capture failed: {exc}", now)
            return None
        self._flash_started_at = now
        self.toast.show(f"Saved {os.path.basename(path)}", now)
        return path

    def countdown_remaining(self, now: float) -> Optional[float]:
        """Seconds until the shutter fires, or None when idle (for the HUD)."""
        return self.countdown.remaining(now)

    def flash_alpha(self, now: float) -> float:
        """Shutter flash opacity in [0.0, 1.0], decaying linearly after a capture."""
        if self._flash_started_at is None:
            return 0.0
        alpha = 1.0 - (now - self._flash_started_at) / self.flash_sec
        if alpha <= 0.0:
            self._flash_started_at = None
            return 0.0
        return min(1.0, alpha)

    def toast_message(self, now: float) -> Optional[str]:
        """Currently visible toast text, or None (for the HUD)."""
        return self.toast.current(now)
