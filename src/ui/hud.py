"""
hud.py - [T18] HUD & Telemetry Renderer (Dev 4).

Draws every non-exported overlay of AirBlackboard v2 strictly from the two
read-only contracts `HandTrackingFrame` and `AppStateSnapshot`:

* 3D hand skeleton (`HAND_CONNECTIONS`), 3D orientation gimbal (basis_x/y/z +
  Pitch/Yaw/Roll) and pinch meter.
* GoodNotes Lasso: dashed `lasso_points` loop, `SelectionBox` rectangle, 4 corner
  handles and red Delete (x) button.  Hover highlighting comes from
  `SelectionBox.hit_test()` itself and the fills are rasterised inside the exact
  hit regions, so what the user sees is what the hit test grabs.
* Hold-to-Snap radial dwell ring around the cursor once
  `dwell_duration_sec > 0.15 s`.
* Predict-vs-Measured debug overlay (`state.show_debug_overlay`, hotkey `D`):
  raw measurement (red), Kalman prior (yellow), corrected output (cyan),
  innovation vector, short trails and tracker-mode / tracking-status badges.
* Bottom status bar, v2 help modal, capture countdown, shutter flash and toast.

The HUD never goes into the Clean Capture PNG: `run.py` draws it on the display
frame only, after `CleanCaptureExporter` has composed its own frame.
"""

from __future__ import annotations

from collections import deque
import math
from typing import Deque, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from src.contracts import (
    HAND_CONNECTIONS,
    INDEX_TIP,
    PALETTE,
    THUMB_TIP,
    AppStateSnapshot,
    HandTrackingFrame,
    PinchState,
    ResizeHandle,
    SelectionBox,
    ToolType,
    TrackerMode,
    TrackingStatus,
)

Color = Tuple[int, int, int]
Rect = Tuple[int, int, int, int]

FONT = cv2.FONT_HERSHEY_SIMPLEX
AA = cv2.LINE_AA

# --- Debug overlay series --------------------------------------------------
MEASURED_COLOR: Color = (40, 40, 240)      # red    - raw MediaPipe measurement
PREDICTED_COLOR: Color = (0, 220, 255)     # yellow - Kalman predicted prior
CORRECTED_COLOR: Color = (255, 230, 0)     # cyan   - corrected / filtered output
INNOVATION_COLOR: Color = (235, 235, 235)  # predicted -> measured residual

STATUS_COLORS: Dict[TrackingStatus, Color] = {
    TrackingStatus.MEASURED: (80, 200, 80),    # green
    TrackingStatus.COASTING: (0, 150, 255),    # orange
    TrackingStatus.GATED: (60, 60, 230),       # red
    TrackingStatus.LOST: (140, 140, 140),      # gray
}
MODE_COLORS: Dict[TrackerMode, Color] = {
    TrackerMode.KALMAN: (250, 165, 96),     # sky-400
    TrackerMode.ONE_EURO: (250, 139, 167),  # violet-400
    TrackerMode.RAW: (184, 163, 148),       # slate-400
}
MODE_NAMES: Dict[TrackerMode, str] = {
    TrackerMode.KALMAN: "Kalman",
    TrackerMode.ONE_EURO: "1-Euro",
    TrackerMode.RAW: "Raw",
}

# --- Theme (BGR): dark glass + one indigo accent (kept in sync with toolbar.py)
ACCENT: Color = (241, 102, 99)          # indigo-500
ACCENT_SOFT: Color = (252, 180, 165)    # indigo-300
SUCCESS: Color = (94, 197, 34)          # green-500
WARNING: Color = (11, 158, 245)         # amber-500
DANGER: Color = (94, 63, 244)           # rose-500

# --- Lasso / SelectionBox --------------------------------------------------
LASSO_COLOR: Color = ACCENT_SOFT
SELECTION_BORDER: Color = ACCENT
SELECTION_BORDER_HOVER: Color = ACCENT_SOFT
HANDLE_FILL: Color = (250, 250, 250)
HANDLE_HOVER: Color = ACCENT_SOFT
HANDLE_RING: Color = ACCENT
DELETE_FILL: Color = DANGER
DELETE_HOVER: Color = (133, 113, 251)   # rose-400
DELETE_GLYPH: Color = (255, 255, 255)

# --- General chrome --------------------------------------------------------
PANEL_BG: Color = (24, 19, 17)
PANEL_ALPHA = 0.74
PANEL_BORDER: Color = (72, 64, 60)
PANEL_RADIUS = 12
TEXT: Color = (240, 238, 236)
TEXT_DIM: Color = (165, 158, 152)
TEXT_FAINT: Color = (120, 113, 108)
TRACK: Color = (70, 62, 58)
DWELL_TRACK: Color = (200, 200, 200)
DWELL_ARC: Color = SUCCESS
ERASER_COLOR: Color = WARNING
SHADOW: Color = (20, 20, 20)
SKELETON_BONE: Color = (235, 232, 230)
SKELETON_JOINT: Color = (255, 255, 255)
STATUS_GOOD: Color = (172, 239, 134)   # green-300
STATUS_WARN: Color = (77, 211, 252)    # amber-300
STATUS_BAD: Color = (175, 164, 253)    # rose-300

STATUS_BAR_H = 32
DEFAULT_DWELL_RING_MIN_SEC = 0.15
DEFAULT_SNAP_DWELL_SEC = 0.55
DWELL_RING_RADIUS = 24

HELP_LINES: Tuple[str, ...] = (
    "AIRBLACKBOARD v2 - HELP",
    "",
    "GESTURES:",
    "  Pinch thumb + index: draw / press toolbar button",
    "  Pinch thumb + middle: instant eraser",
    "  Hold pinch still ~0.5 s: Hold-to-Snap shape",
    "  Lasso: drag handles to resize, inside to move, x to delete",
    "  Open palm, then fist: take a photo (3 s timer)",
    "  Open hand (5 fingers) swipe left / right: undo / redo",
    "",
    "KEYS:",
    "  1-8 Color   P Pen   E Eraser   L Lasso   +/- Size",
    "  Z / Y Undo / Redo   C Clear   S Save PNG (3 s timer)",
    "  A Auto-shape   F Face emoji   T View mode",
    "  M Tracker mode (Kalman / 1-Euro / Raw)",
    "  D Debug overlay   K Skeleton   H Help   Q / Esc Quit",
)


def _pt(xy: Sequence[float]) -> Tuple[int, int]:
    return int(round(float(xy[0]))), int(round(float(xy[1])))


def _blend_rect(frame: np.ndarray, rect: Rect, color: Color, alpha: float) -> None:
    """Alpha-fill `rect` with `color` in place, touching only its ROI."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = max(rect[0], 0), max(rect[1], 0), min(rect[2], w), min(rect[3], h)
    if x2 <= x1 or y2 <= y1:
        return
    roi = frame[y1:y2, x1:x2]
    fill = np.empty_like(roi)
    fill[:] = color
    cv2.addWeighted(fill, alpha, roi, 1.0 - alpha, 0.0, dst=roi)


def _rounded_rect(img: np.ndarray, rect: Rect, radius: int, color, thickness: int = -1,
                  line_type: int = AA) -> None:
    """Rounded rectangle with inclusive corners `rect=(x1, y1, x2, y2)`; thickness -1 fills."""
    x1, y1, x2, y2 = (int(v) for v in rect)
    if x2 <= x1 or y2 <= y1:
        return
    r = int(max(0, min(radius, (x2 - x1) // 2, (y2 - y1) // 2)))
    corners = ((x1 + r, y1 + r, 180.0), (x2 - r, y1 + r, 270.0), (x2 - r, y2 - r, 0.0), (x1 + r, y2 - r, 90.0))
    if thickness < 0:
        cv2.rectangle(img, (x1 + r, y1), (x2 - r, y2), color, -1)
        cv2.rectangle(img, (x1, y1 + r), (x2, y2 - r), color, -1)
        if r > 0:
            for cx, cy, _ in corners:
                cv2.circle(img, (cx, cy), r, color, -1, line_type)
        return
    cv2.line(img, (x1 + r, y1), (x2 - r, y1), color, thickness, line_type)
    cv2.line(img, (x1 + r, y2), (x2 - r, y2), color, thickness, line_type)
    cv2.line(img, (x1, y1 + r), (x1, y2 - r), color, thickness, line_type)
    cv2.line(img, (x2, y1 + r), (x2, y2 - r), color, thickness, line_type)
    if r > 0:
        for cx, cy, start in corners:
            cv2.ellipse(img, (cx, cy), (r, r), start, 0.0, 90.0, color, thickness, line_type)


def _blend_rounded(frame: np.ndarray, rect: Rect, radius: int, color: Color, alpha: float) -> None:
    """Alpha-fill a rounded rect (x2/y2 exclusive), touching only its clipped ROI.

    Weight maps and solid fills are cached per (size, clip, radius, alpha, color),
    so the per-frame cost is a single `cv2.blendLinear` call on the ROI.
    """
    h, w = frame.shape[:2]
    x1, y1 = max(int(rect[0]), 0), max(int(rect[1]), 0)
    x2, y2 = min(int(rect[2]), w), min(int(rect[3]), h)
    if x2 <= x1 or y2 <= y1 or alpha <= 0.0:
        return
    key = (int(rect[0]) - x1, int(rect[1]) - y1, int(rect[2]) - x1, int(rect[3]) - y1,
           x2 - x1, y2 - y1, int(radius), round(float(alpha), 3), tuple(int(c) for c in color))
    cached = _BLEND_CACHE.get(key)
    if cached is None:
        if len(_BLEND_CACHE) > 128:
            _BLEND_CACHE.clear()
        mask = np.zeros((y2 - y1, x2 - x1), np.uint8)
        _rounded_rect(mask, (key[0], key[1], key[2] - 1, key[3] - 1), radius, 255, -1)
        fg = mask.astype(np.float32) * (min(float(alpha), 1.0) / 255.0)
        solid = np.empty((y2 - y1, x2 - x1, 3), np.uint8)
        solid[:] = key[-1]
        cached = _BLEND_CACHE[key] = (1.0 - fg, fg, solid)
    w_bg, w_fg, solid = cached
    roi = frame[y1:y2, x1:x2]
    roi[:] = cv2.blendLinear(roi, solid, w_bg, w_fg)


_BLEND_CACHE: Dict[tuple, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}


def _panel(frame: np.ndarray, rect: Rect, alpha: float = PANEL_ALPHA, border: Color = PANEL_BORDER,
           radius: int = PANEL_RADIUS) -> None:
    """Rounded dark-glass card with a hairline border."""
    _blend_rounded(frame, rect, radius, PANEL_BG, alpha)
    _rounded_rect(frame, (rect[0], rect[1], rect[2] - 1, rect[3] - 1), radius, border, 1)


def _text(frame: np.ndarray, text: str, org: Tuple[int, int], scale: float, color: Color,
          thickness: int = 1) -> None:
    cv2.putText(frame, text, (int(org[0]), int(org[1])), FONT, scale, color, thickness, AA)


def _text_w(text: str, scale: float, thickness: int = 1) -> int:
    return cv2.getTextSize(text, FONT, scale, thickness)[0][0]


def _pretty(value: str) -> str:
    """'FULL_CANVAS' -> 'Full canvas'."""
    return value.replace("_", " ").capitalize()


def _dashed_polyline(
    frame: np.ndarray,
    points: Sequence[Sequence[float]],
    color: Color,
    closed: bool = True,
    dash: float = 10.0,
    gap: float = 7.0,
    thickness: int = 2,
) -> None:
    """Draw a dashed polyline whose dash pattern flows continuously across vertices."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(pts) < 2:
        return
    if closed:
        pts = np.vstack([pts, pts[:1]])
    period = dash + gap
    phase = 0.0  # distance already walked inside the current period
    for a, b in zip(pts[:-1], pts[1:]):
        seg = b - a
        length = float(np.hypot(seg[0], seg[1]))
        if length < 1e-9:
            continue
        unit = seg / length
        t = 0.0
        while t < length:
            if phase < dash:
                step = min(dash - phase, length - t)
                p1 = a + unit * t
                p2 = a + unit * (t + step)
                cv2.line(frame, _pt(p1), _pt(p2), color, thickness, AA)
            else:
                step = min(period - phase, length - t)
            t += step
            phase = (phase + step) % period


class HUDOverlay:
    """
    Stateless-by-contract HUD renderer.

    The only state kept here is view-local: `show_help`, `show_skeleton` and the
    short debug trails.  Everything else is read each frame from the
    `HandTrackingFrame` / `AppStateSnapshot` passed to `draw()`.
    """

    status_bar_height: int = STATUS_BAR_H

    def __init__(
        self,
        dwell_ring_min_sec: float = DEFAULT_DWELL_RING_MIN_SEC,
        snap_dwell_sec: float = DEFAULT_SNAP_DWELL_SEC,
        trail_length: int = 24,
    ) -> None:
        if snap_dwell_sec <= dwell_ring_min_sec:
            raise ValueError("snap_dwell_sec must be greater than dwell_ring_min_sec")
        self.dwell_ring_min_sec = float(dwell_ring_min_sec)
        self.snap_dwell_sec = float(snap_dwell_sec)
        self.show_help = False
        self.show_skeleton = True
        self._trails: Dict[str, Deque[Tuple[int, int]]] = {
            k: deque(maxlen=max(int(trail_length), 2)) for k in ("measured", "predicted", "corrected")
        }

    # ------------------------------------------------------------------ toggles
    def toggle_help(self) -> bool:
        self.show_help = not self.show_help
        return self.show_help

    def toggle_skeleton(self) -> bool:
        self.show_skeleton = not self.show_skeleton
        return self.show_skeleton

    def reset_trails(self) -> None:
        for trail in self._trails.values():
            trail.clear()

    # ------------------------------------------------------------------- layout
    @staticmethod
    def pinch_meter_rect(width: int, height: int, top_inset: int = 0) -> Rect:
        y1 = 12 + int(top_inset)
        return (width - 252, y1, width - 12, y1 + 74)

    def gimbal_rect(self, width: int, height: int, top_inset: int = 0) -> Rect:
        y2 = height - self.status_bar_height - 12
        return (12, y2 - 120, 252, y2)

    @staticmethod
    def debug_panel_rect(width: int, height: int, top_inset: int = 0) -> Rect:
        y1 = 12 + int(top_inset)
        return (12, y1, 312, y1 + 150)

    # ------------------------------------------------------------------ helpers
    def dwell_ring_progress(self, dwell_sec: float) -> float:
        """0 at `dwell_ring_min_sec`, 1 at `snap_dwell_sec` (the snap moment)."""
        span = self.snap_dwell_sec - self.dwell_ring_min_sec
        return float(min(max((dwell_sec - self.dwell_ring_min_sec) / span, 0.0), 1.0))

    @staticmethod
    def countdown_label(remaining_sec: float) -> str:
        """3.0..2.01 -> '3', 2.0..1.01 -> '2', 1.0..0 -> '1'."""
        return str(max(1, int(math.ceil(remaining_sec - 1e-9))))

    # --------------------------------------------------------------------- draw
    def draw(
        self,
        frame_bgr: np.ndarray,
        tracking: Optional[HandTrackingFrame],
        state: AppStateSnapshot,
        *,
        fps: float = 0.0,
        flash_alpha: float = 0.0,
        top_inset: int = 0,
    ) -> np.ndarray:
        """
        Render the full HUD onto `frame_bgr` in place and return it.

        `top_inset` is the height reserved at the top (e.g. the Air-Toolbar band)
        so the top-anchored panels sit below it.  `flash_alpha` comes from
        `CaptureController.flash_alpha(now)`.
        """
        h, w = frame_bgr.shape[:2]
        pose = tracking.pose if tracking is not None else None

        if pose is not None and self.show_skeleton:
            self.draw_skeleton(frame_bgr, pose)
        if state.lasso_points:
            self.draw_lasso(frame_bgr, state.lasso_points)
        if state.selection_box is not None:
            cursor = tracking.cursor_xy if tracking is not None else None
            self.draw_selection_box(frame_bgr, state.selection_box, cursor)
        if tracking is not None:
            self.draw_cursor(frame_bgr, tracking, state)
            self.draw_dwell_ring(frame_bgr, tracking)
            if pose is not None or tracking.cursor_xy is not None:
                self.draw_pinch_meter(frame_bgr, tracking, top_inset)
            if pose is not None:
                self.draw_gimbal(frame_bgr, pose)

        if state.show_debug_overlay and tracking is not None:
            self.draw_debug_overlay(frame_bgr, tracking, top_inset)
        else:
            self.reset_trails()

        self.draw_status_bar(frame_bgr, state, fps)
        if state.toast_message:
            self.draw_toast(frame_bgr, state.toast_message)
        if state.countdown_remaining_sec is not None:
            self.draw_countdown(frame_bgr, state.countdown_remaining_sec)
        if self.show_help:
            self.draw_help(frame_bgr)
        if flash_alpha > 0.0:
            self.draw_flash(frame_bgr, flash_alpha)
        return frame_bgr

    # ---------------------------------------------------------- hand telemetry
    def draw_skeleton(self, frame: np.ndarray, pose) -> None:
        pts = np.asarray(pose.landmarks_pixel, dtype=np.float64)
        z = np.asarray(pose.world_landmarks_3d, dtype=np.float64)[:, 2]
        pinch_chains = ((1, 2, 3, 4), (5, 6, 7, 8))
        pinch_bones = {(i, j) for ch in pinch_chains for i, j in zip(ch[:-1], ch[1:])}
        # Dark outline under every bone keeps the white skeleton legible on bright scenes.
        for i, j in HAND_CONNECTIONS:
            cv2.line(frame, _pt(pts[i]), _pt(pts[j]), SHADOW, 4, AA)
        for i, j in HAND_CONNECTIONS:
            if (i, j) not in pinch_bones and (j, i) not in pinch_bones:
                cv2.line(frame, _pt(pts[i]), _pt(pts[j]), SKELETON_BONE, 2, AA)
        for i, j in pinch_bones:  # pinch fingers in the accent colour
            cv2.line(frame, _pt(pts[i]), _pt(pts[j]), ACCENT, 3, AA)
        for i in range(len(pts)):
            radius = int(np.clip(3 - z[i] * 30, 2, 7))  # nearer joints draw larger
            c = _pt(pts[i])
            if i in (THUMB_TIP, INDEX_TIP):
                cv2.circle(frame, c, radius + 4, SKELETON_JOINT, 2, AA)
                cv2.circle(frame, c, radius + 2, ACCENT, -1, AA)
            else:
                cv2.circle(frame, c, radius + 1, SHADOW, -1, AA)
                cv2.circle(frame, c, radius, SKELETON_JOINT, -1, AA)

    def draw_gimbal(self, frame: np.ndarray, pose) -> None:
        """Isometric projection of the hand's local basis (X red, Y green, Z blue)."""
        fh, fw = frame.shape[:2]
        x1, y1, x2, y2 = self.gimbal_rect(fw, fh)
        _panel(frame, (x1, y1, x2, y2))
        _text(frame, "ORIENTATION", (x1 + 14, y1 + 22), 0.36, TEXT_DIM)
        ox, oy, axis_len = x1 + 62, y1 + 68, 36

        def proj(v) -> Tuple[int, int]:
            v = np.asarray(v, dtype=np.float64)
            return (int(ox + axis_len * (v[0] - 0.35 * v[2])),
                    int(oy + axis_len * (v[1] + 0.35 * v[2])))

        for vec, color, label in (
            (pose.basis_x, DANGER, "X"),
            (pose.basis_y, SUCCESS, "Y"),
            (pose.basis_z, MODE_COLORS[TrackerMode.KALMAN], "Z"),
        ):
            tip = proj(vec)
            cv2.arrowedLine(frame, (ox, oy), tip, color, 2, AA, tipLength=0.22)
            _text(frame, label, (tip[0] + 4, tip[1] + 4), 0.38, color)
        cv2.circle(frame, (ox, oy), 3, TEXT, -1, AA)

        tx, vx, ty = x1 + 128, x2 - 16, y1 + 50
        for k, (name, val) in enumerate(
            (("Pitch", pose.pitch_deg), ("Yaw", pose.yaw_deg), ("Roll", pose.roll_deg))
        ):
            y = ty + 22 * k
            _text(frame, name, (tx, y), 0.4, TEXT_DIM)
            value = f"{float(val):+.1f}"
            _text(frame, value, (vx - _text_w(value, 0.42), y), 0.42, TEXT)

    def draw_pinch_meter(self, frame: np.ndarray, tracking: HandTrackingFrame, top_inset: int = 0) -> None:
        fh, fw = frame.shape[:2]
        x1, y1, x2, y2 = self.pinch_meter_rect(fw, fh, top_inset)
        _panel(frame, (x1, y1, x2, y2))

        pinched = tracking.pinch_state in (PinchState.PINCH_START, PinchState.PINCHING)
        if pinched and tracking.is_eraser_gesture:
            text, color = "Erasing", ERASER_COLOR
        elif pinched:
            text, color = "Drawing", SUCCESS
        else:
            text, color = "Hover", TEXT_DIM
        cv2.circle(frame, (x1 + 20, y1 + 21), 5, color, -1, AA)
        _text(frame, text, (x1 + 32, y1 + 27), 0.5, TEXT)
        gap = f"{tracking.pinch_dist_3d_m * 100.0:.1f} cm"
        _text(frame, gap, (x2 - 16 - _text_w(gap, 0.42), y1 + 27), 0.42, TEXT_DIM)

        bx1, by1, bx2, by2 = x1 + 16, y1 + 40, x2 - 17, y1 + 46
        _rounded_rect(frame, (bx1, by1, bx2, by2), 3, TRACK, -1)
        fill = int((bx2 - bx1) * min(max(tracking.pinch_progress, 0.0), 1.0))
        if fill > 0:
            _rounded_rect(frame, (bx1, by1, bx1 + max(fill, 6), by2), 3, color if pinched else ACCENT_SOFT, -1)
        _text(frame, f"pinch ratio {tracking.pinch_ratio:.2f}", (x1 + 16, y1 + 63), 0.36, TEXT_FAINT)

    def draw_cursor(self, frame: np.ndarray, tracking: HandTrackingFrame, state: AppStateSnapshot) -> None:
        if tracking.cursor_xy is None:
            return
        c = _pt(tracking.cursor_xy)
        erasing = state.active_tool is ToolType.ERASER or tracking.is_eraser_gesture
        pinched = tracking.pinch_state in (PinchState.PINCH_START, PinchState.PINCHING)
        color = ERASER_COLOR if erasing else PALETTE.get(state.active_color_name, (255, 255, 255))

        if state.active_tool is ToolType.LASSO and not erasing:
            for col, th in ((SHADOW, 3), (LASSO_COLOR, 1)):  # dark halo keeps it visible on white
                cv2.circle(frame, c, 10, col, th, AA)
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    cv2.line(frame, (c[0] + 5 * dx, c[1] + 5 * dy), (c[0] + 15 * dx, c[1] + 15 * dy), col, th, AA)
            return
        if pinched:
            radius = max(int(state.eraser_size // 2 if erasing else state.brush_size), 2)
            cv2.circle(frame, c, radius + 4, SHADOW, 3, AA)
            cv2.circle(frame, c, radius + 4, SKELETON_JOINT, 1, AA)
            cv2.circle(frame, c, radius, color, 2 if erasing else -1, AA)
            return
        pose = tracking.pose
        if pose is not None:
            tip = pose.middle_tip_2d if erasing else pose.index_tip_2d
            cv2.line(frame, _pt(pose.thumb_tip_2d), _pt(tip), ACCENT_SOFT, 1, AA)
        cv2.circle(frame, c, 12, SHADOW, 4, AA)
        cv2.circle(frame, c, 12, SKELETON_JOINT, 2, AA)
        cv2.circle(frame, c, 5, SHADOW, -1, AA)
        cv2.circle(frame, c, 4, color, -1, AA)

    def draw_dwell_ring(self, frame: np.ndarray, tracking: HandTrackingFrame) -> None:
        """Hold-to-Snap feedback: radial arc filling from 0.15 s to the snap time."""
        if tracking.cursor_xy is None or tracking.dwell_duration_sec <= self.dwell_ring_min_sec:
            return
        progress = self.dwell_ring_progress(tracking.dwell_duration_sec)
        c = _pt(tracking.cursor_xy)
        r = DWELL_RING_RADIUS
        cv2.circle(frame, c, r, SHADOW, 3, AA)
        cv2.circle(frame, c, r, TRACK, 1, AA)
        if progress > 0.0:  # arc is wider than its track so it visibly grows
            cv2.ellipse(frame, c, (r, r), -90.0, 0.0, 360.0 * progress, DWELL_ARC, 5, AA)

    # ------------------------------------------------------ lasso & selection
    def draw_lasso(self, frame: np.ndarray, points: Sequence[Sequence[float]]) -> None:
        if len(points) >= 2:
            _dashed_polyline(frame, points, LASSO_COLOR, closed=True)

    def draw_selection_box(
        self,
        frame: np.ndarray,
        box: SelectionBox,
        cursor_xy: Optional[Sequence[float]],
    ) -> None:
        """
        Draw the SelectionBox with handles that agree pixel-for-pixel with
        `box.hit_test()`: every pixel painted with HANDLE_FILL / DELETE_FILL lies
        inside the matching hit region, and drawing order mirrors hit priority
        (DELETE on top of corners).
        """
        hovered = box.hit_test(cursor_xy) if cursor_xy is not None else ResizeHandle.NONE

        border = SELECTION_BORDER_HOVER if hovered is ResizeHandle.MOVE else SELECTION_BORDER
        cv2.rectangle(frame, _pt((box.x1, box.y1)), _pt((box.x2, box.y2)), border, 2, AA)

        # Corner handles. Hit region is a disc of radius r around the float center;
        # the fill disc (radius floor(r) - 2 around the rounded center) stays
        # inside it even with the +-0.5 px rounding of the center.
        r = box.handle_radius
        fill_r = max(int(math.floor(r)) - 2, 1)
        ring_r = max(int(math.floor(r)) - 1, 1)
        for handle, center in box.corner_handles().items():
            c = _pt(center)
            fill = HANDLE_HOVER if handle is hovered else HANDLE_FILL
            cv2.circle(frame, c, ring_r, HANDLE_RING, 2, AA)
            cv2.circle(frame, c, fill_r, fill, -1, cv2.LINE_8)

        # Delete button: fill exactly the integer pixels inside the float rect.
        dx1, dy1, dx2, dy2 = box.delete_button_rect()
        ix1, iy1 = int(math.ceil(dx1)), int(math.ceil(dy1))
        ix2, iy2 = int(math.floor(dx2)), int(math.floor(dy2))
        if ix2 >= ix1 and iy2 >= iy1:
            fill = DELETE_HOVER if hovered is ResizeHandle.DELETE else DELETE_FILL
            # Rounded, but LINE_8 so every painted pixel stays inside the hit rect.
            _rounded_rect(frame, (ix1, iy1, ix2, iy2), 3, fill, -1, cv2.LINE_8)
            m = max(int((ix2 - ix1) * 0.28), 3)
            cv2.line(frame, (ix1 + m, iy1 + m), (ix2 - m, iy2 - m), DELETE_GLYPH, 2, AA)
            cv2.line(frame, (ix2 - m, iy1 + m), (ix1 + m, iy2 - m), DELETE_GLYPH, 2, AA)

    # ------------------------------------------------- Predict-vs-Measured debug
    def draw_debug_overlay(self, frame: np.ndarray, tracking: HandTrackingFrame, top_inset: int = 0) -> None:
        series = (
            ("measured", tracking.measured_cursor_xy, MEASURED_COLOR),
            ("predicted", tracking.predicted_cursor_xy, PREDICTED_COLOR),
            ("corrected", tracking.cursor_xy, CORRECTED_COLOR),
        )
        for key, xy, _ in series:
            trail = self._trails[key]
            if xy is None:
                trail.clear()
            else:
                trail.append(_pt(xy))
        for key, _, color in series:
            trail = self._trails[key]
            if len(trail) >= 2:
                cv2.polylines(frame, [np.array(trail, dtype=np.int32)], False, color, 1, AA)

        meas, pred, corr = (s[1] for s in series)
        if meas is not None and pred is not None:
            length = math.hypot(meas[0] - pred[0], meas[1] - pred[1])
            if length > 1e-6:
                tip = min(0.35, 8.0 / length)
                cv2.arrowedLine(frame, _pt(pred), _pt(meas), INNOVATION_COLOR, 1, AA, tipLength=tip)
        if meas is not None and corr is not None:
            cv2.line(frame, _pt(corr), _pt(meas), MEASURED_COLOR, 1, AA)

        if meas is not None:  # raw: hollow-cross X marker over a dot
            m = _pt(meas)
            cv2.circle(frame, m, 4, MEASURED_COLOR, -1, cv2.LINE_8)
            cv2.line(frame, (m[0] - 7, m[1] - 7), (m[0] + 7, m[1] + 7), MEASURED_COLOR, 1, AA)
            cv2.line(frame, (m[0] - 7, m[1] + 7), (m[0] + 7, m[1] - 7), MEASURED_COLOR, 1, AA)
        if pred is not None:  # prior: diamond
            p = _pt(pred)
            diamond = np.array([(p[0], p[1] - 6), (p[0] + 6, p[1]), (p[0], p[1] + 6), (p[0] - 6, p[1])], np.int32)
            cv2.fillConvexPoly(frame, diamond, PREDICTED_COLOR, cv2.LINE_8)
        if corr is not None:  # corrected: ringed dot
            c = _pt(corr)
            cv2.circle(frame, c, 4, CORRECTED_COLOR, -1, cv2.LINE_8)
            cv2.circle(frame, c, 8, CORRECTED_COLOR, 1, AA)

        self._draw_debug_panel(frame, tracking, meas, pred, corr, top_inset)

    def _draw_debug_panel(self, frame, tracking, meas, pred, corr, top_inset: int) -> None:
        fh, fw = frame.shape[:2]
        x1, y1, x2, y2 = self.debug_panel_rect(fw, fh, top_inset)
        _panel(frame, (x1, y1, x2, y2), alpha=0.8)
        _text(frame, "PREDICT vs MEASURED", (x1 + 14, y1 + 22), 0.42, ACCENT_SOFT)
        _text(frame, "D", (x2 - 24, y1 + 22), 0.38, TEXT_FAINT)

        bx = x1 + 14
        bx += self._badge(frame, bx, y1 + 30, MODE_NAMES[tracking.tracker_mode], MODE_COLORS[tracking.tracker_mode]) + 6
        self._badge(frame, bx, y1 + 30, _pretty(tracking.tracking_status.value),
                    STATUS_COLORS[tracking.tracking_status])

        def dist(a, b) -> str:
            if a is None or b is None:
                return "--"
            return f"{math.hypot(a[0] - b[0], a[1] - b[1]):.1f} px"

        rows = (
            (MEASURED_COLOR, "Raw measured", meas),
            (PREDICTED_COLOR, "Kalman prior", pred),
            (CORRECTED_COLOR, "Corrected", corr),
        )
        ty = y1 + 72
        vx = x2 - 14
        for color, label, xy in rows:
            cv2.circle(frame, (x1 + 19, ty - 4), 4, color, -1, AA)
            _text(frame, label, (x1 + 30, ty), 0.38, TEXT_DIM)
            value = "--" if xy is None else f"{xy[0]:.0f}, {xy[1]:.0f}"
            _text(frame, value, (vx - _text_w(value, 0.38), ty), 0.38, TEXT)
            ty += 17
        for k, (label, value) in enumerate((("Innovation", dist(meas, pred)), ("Correction", dist(meas, corr)))):
            y = ty + 2 + 15 * k
            _text(frame, label, (x1 + 14, y), 0.36, TEXT_FAINT)
            _text(frame, value, (vx - _text_w(value, 0.36), y), 0.36, TEXT_DIM)

    @staticmethod
    def _badge(frame: np.ndarray, x: int, y: int, text: str, color: Color) -> int:
        """Filled pill badge at (x, y) top-left; returns its width."""
        (tw, th), _ = cv2.getTextSize(text, FONT, 0.4, 1)
        w, h = tw + 18, 22
        _rounded_rect(frame, (x, y, x + w, y + h), h // 2, color, -1)
        _text(frame, text, (x + 9, y + (h + th) // 2), 0.4, PANEL_BG)
        return w

    # ------------------------------------------------------------- status bar
    def draw_status_bar(self, frame: np.ndarray, state: AppStateSnapshot, fps: float = 0.0) -> None:
        """Glass bar: dim LABEL + bright value segments on the left, keycap hints on the right."""
        fh, fw = frame.shape[:2]
        bh = self.status_bar_height
        y1 = fh - bh
        _blend_rect(frame, (0, y1, fw, fh), PANEL_BG, 0.86)
        cv2.line(frame, (0, y1), (fw - 1, y1), PANEL_BORDER, 1)

        erasing = state.active_tool is ToolType.ERASER
        size = state.eraser_size if erasing else state.brush_size
        swatch = ERASER_COLOR if erasing else PALETTE.get(state.active_color_name, (255, 255, 255))
        if fps <= 0:
            fps_color = TEXT_FAINT
        elif fps >= 45:
            fps_color = STATUS_GOOD
        elif fps >= 30:
            fps_color = STATUS_WARN
        else:
            fps_color = STATUS_BAD

        def on_off(flag: bool) -> Tuple[str, Color]:
            return ("On", STATUS_GOOD) if flag else ("Off", TEXT_FAINT)

        segments: List[Tuple[str, str, Color, Optional[Color]]] = [
            ("FPS", f"{fps:.0f}" if fps > 0 else "--", fps_color, None),
            ("TOOL", _pretty(state.active_tool.value), TEXT, None),
            ("SIZE", f"{size}px", TEXT, swatch),
            ("VIEW", _pretty(state.canvas_mode.value), TEXT, None),
            ("TRACKER", MODE_NAMES.get(state.tracker_mode, state.tracker_mode.value),
             MODE_COLORS.get(state.tracker_mode, TEXT), None),
            ("SHAPE", *on_off(state.auto_shape_enabled), None),
            ("EMOJI", *on_off(state.face_emoji_enabled), None),
        ]
        hints = (("H", "Help"), ("D", "Debug"), ("Q", "Quit"))

        def widths(scale: float) -> Tuple[int, int, int]:
            ls, gap = scale * 0.78, int(22 * scale / 0.46)
            seg = sum(_text_w(lbl, ls) + 7 + (16 if sw else 0) + _text_w(val, scale) for lbl, val, _, sw in segments)
            seg += gap * (len(segments) - 1)
            hint = sum(_text_w(k, ls) + 12 + 5 + _text_w(word, ls) + 14 for k, word in hints)
            return seg, hint, gap

        scale, with_hint = 0.46, True
        while True:
            seg_w, hint_w, gap = widths(scale)
            if seg_w + 28 + (hint_w + gap if with_hint else 0) <= fw or scale <= 0.3:
                break
            if with_hint and scale <= 0.4:
                with_hint, scale = False, 0.46
                continue
            scale = round(scale - 0.02, 2)
        ls = scale * 0.78
        cy = y1 + bh // 2
        baseline = cy + cv2.getTextSize("Ag", FONT, scale, 1)[0][1] // 2

        x = 14
        for label, value, color, sw in segments:
            _text(frame, label, (x, baseline), ls, TEXT_FAINT)
            x += _text_w(label, ls) + 7
            if sw is not None:
                cv2.circle(frame, (x + 5, cy), 5, sw, -1, AA)
                if sum(sw) < 150:  # dark ink (black): light ring so it shows on the dark bar
                    cv2.circle(frame, (x + 5, cy), 6, TEXT_DIM, 1, AA)
                x += 16
            _text(frame, value, (x, baseline), scale, color)
            x += _text_w(value, scale) + gap

        if with_hint:
            x = fw - 14 - hint_w + 14
            cap_h = min(bh - 12, 20)
            for key, word in hints:
                cw = _text_w(key, ls) + 12
                _rounded_rect(frame, (x, cy - cap_h // 2, x + cw, cy + cap_h // 2), 4, TRACK, -1)
                _text(frame, key, (x + 6, baseline), ls, TEXT)
                x += cw + 5
                _text(frame, word, (x, baseline), ls, TEXT_DIM)
                x += _text_w(word, ls) + 14

    # ---------------------------------------------------------------- dialogs
    def draw_help(self, frame: np.ndarray) -> None:
        fh, fw = frame.shape[:2]
        scale, line_h, pad = 0.46, 24, 32
        title_scale = 0.8
        footer = "Press H to close"
        body = HELP_LINES[1:]
        text_w = max([_text_w(t, scale) for t in body] + [_text_w("AirBlackboard", title_scale, 2) + 80])
        w = text_w + 2 * pad
        h = pad + 30 + line_h * len(body) + 34 + pad // 2
        fit = min(1.0, (fw - 24) / w, (fh - self.status_bar_height - 24) / h)
        if fit < 1.0:
            scale, title_scale = scale * fit, title_scale * fit
            line_h, pad = max(int(line_h * fit), 10), max(int(pad * fit), 10)
            w = int(w * fit)
            h = pad + int(30 * fit) + line_h * len(body) + int(34 * fit) + pad // 2
        x1, y1 = (fw - w) // 2, max((fh - self.status_bar_height - h) // 2, 0)
        _panel(frame, (x1, y1, x1 + w, y1 + h), alpha=0.92, radius=18)

        ty = y1 + pad + int(14 * min(fit, 1.0))
        _text(frame, "AirBlackboard", (x1 + pad, ty), title_scale, TEXT, 2)
        tag_x = x1 + pad + _text_w("AirBlackboard", title_scale, 2) + 12
        _text(frame, "Help", (tag_x, ty), title_scale * 0.7, ACCENT_SOFT)
        ty += int(16 * min(fit, 1.0)) + line_h
        for line in body:
            if not line:
                ty += line_h // 2
                continue
            if line.endswith(":"):
                _text(frame, line[:-1].upper(), (x1 + pad, ty), scale * 0.8, ACCENT_SOFT)
            else:
                _text(frame, line.strip(), (x1 + pad + int(8 * min(fit, 1.0)), ty), scale, TEXT)
            ty += line_h
        _text(frame, footer, (x1 + w - pad - _text_w(footer, scale * 0.8), y1 + h - pad // 2 - 4),
              scale * 0.8, TEXT_FAINT)

    # -------------------------------------------------------- capture feedback
    def draw_countdown(self, frame: np.ndarray, remaining_sec: float) -> None:
        fh, fw = frame.shape[:2]
        label = self.countdown_label(remaining_sec)
        scale = max(min(fw, fh) / 720.0 * 3.4, 1.4)
        thick = max(int(scale * 2.2), 2)
        (tw, th), _ = cv2.getTextSize(label, FONT, scale, thick)
        cx, cy = fw // 2, (fh - self.status_bar_height) // 2
        radius = int(max(tw, th) * 1.05) + 16
        _blend_circle_dark(frame, (cx, cy), radius, alpha=0.7)
        ring_t = max(radius // 14, 4)
        cv2.circle(frame, (cx, cy), radius - ring_t, TRACK, ring_t, AA)
        frac = remaining_sec - math.floor(remaining_sec - 1e-9) if remaining_sec > 0 else 0.0
        cv2.ellipse(frame, (cx, cy), (radius - ring_t, radius - ring_t), -90.0, 0.0,
                    360.0 * min(frac, 1.0), ACCENT_SOFT, ring_t, AA)
        cv2.putText(frame, label, (cx - tw // 2, cy + th // 2), FONT, scale, (255, 255, 255), thick, AA)

    def draw_toast(self, frame: np.ndarray, message: str) -> None:
        """Pill-shaped toast above the status bar with a coloured status dot."""
        fh, fw = frame.shape[:2]
        scale = 0.5
        (tw, th), _ = cv2.getTextSize(message, FONT, scale, 1)
        while tw > fw - 90 and scale > 0.32:
            scale -= 0.03
            (tw, th), _ = cv2.getTextSize(message, FONT, scale, 1)
        h = th + 24
        w = tw + 56
        y2 = fh - self.status_bar_height - 18
        x1 = (fw - w) // 2
        _panel(frame, (x1, y2 - h, x1 + w, y2), alpha=0.9, radius=h // 2)
        lower = message.lower()
        dot = STATUS_GOOD if lower.startswith("saved") else (
            STATUS_BAD if ("fail" in lower or "unavailable" in lower or "error" in lower) else ACCENT_SOFT)
        cv2.circle(frame, (x1 + 24, y2 - h // 2), 5, dot, -1, AA)
        _text(frame, message, (x1 + 38, y2 - (h - th) // 2), scale, TEXT)

    @staticmethod
    def draw_flash(frame: np.ndarray, alpha: float) -> None:
        """Shutter flash: blend the whole frame toward white by `alpha` (0..1)."""
        a = float(min(max(alpha, 0.0), 1.0))
        if a <= 0.0:
            return
        white = np.full_like(frame, 255)
        cv2.addWeighted(white, a, frame, 1.0 - a, 0.0, dst=frame)


def _blend_circle_dark(frame: np.ndarray, center: Tuple[int, int], radius: int, alpha: float = 0.6) -> None:
    """Darken a disc behind the countdown digit, touching only its bounding ROI."""
    fh, fw = frame.shape[:2]
    cx, cy = center
    x1, y1 = max(cx - radius - 2, 0), max(cy - radius - 2, 0)
    x2, y2 = min(cx + radius + 3, fw), min(cy + radius + 3, fh)
    if x2 <= x1 or y2 <= y1:
        return
    roi = frame[y1:y2, x1:x2]
    mask = np.zeros(roi.shape[:2], dtype=np.uint8)
    cv2.circle(mask, (cx - x1, cy - y1), radius, 255, -1, AA)
    weight = (mask.astype(np.float32) * (alpha / 255.0))[..., None]
    dark = np.array(PANEL_BG, dtype=np.float32)
    roi[:] = (roi.astype(np.float32) * (1.0 - weight) + dark * weight + 0.5).astype(np.uint8)
