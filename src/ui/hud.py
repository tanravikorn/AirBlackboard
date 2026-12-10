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
    TrackerMode.KALMAN: (255, 170, 40),
    TrackerMode.ONE_EURO: (200, 110, 255),
    TrackerMode.RAW: (185, 185, 185),
}

# --- Lasso / SelectionBox --------------------------------------------------
LASSO_COLOR: Color = (255, 200, 80)
SELECTION_BORDER: Color = (255, 170, 40)
SELECTION_BORDER_HOVER: Color = (255, 220, 120)
HANDLE_FILL: Color = (250, 250, 250)
HANDLE_HOVER: Color = (0, 230, 255)
HANDLE_RING: Color = (255, 170, 40)
DELETE_FILL: Color = (50, 50, 210)
DELETE_HOVER: Color = (90, 90, 255)
DELETE_GLYPH: Color = (255, 255, 255)

# --- General chrome --------------------------------------------------------
PANEL_BG: Color = (20, 20, 25)
PANEL_BORDER: Color = (80, 80, 90)
TEXT: Color = (225, 225, 225)
TEXT_DIM: Color = (165, 165, 175)
ACCENT: Color = (0, 240, 255)
DWELL_TRACK: Color = (90, 90, 90)
DWELL_ARC: Color = (120, 255, 160)
ERASER_COLOR: Color = (0, 140, 255)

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
    "",
    "KEYS:",
    "  1-7 Color   E Eraser   L Lasso   +/- Size",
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


def _panel(frame: np.ndarray, rect: Rect, alpha: float = 0.78, border: Color = PANEL_BORDER) -> None:
    _blend_rect(frame, rect, PANEL_BG, alpha)
    cv2.rectangle(frame, (rect[0], rect[1]), (rect[2] - 1, rect[3] - 1), border, 1)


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
        for i, j in HAND_CONNECTIONS:
            cv2.line(frame, _pt(pts[i]), _pt(pts[j]), (200, 200, 200), 2, AA)
        for chain, color in (((1, 2, 3, 4), (255, 180, 50)), ((5, 6, 7, 8), (50, 220, 255))):
            for i, j in zip(chain[:-1], chain[1:]):
                cv2.line(frame, _pt(pts[i]), _pt(pts[j]), color, 3, AA)
        for i in range(len(pts)):
            radius = int(np.clip(4 - z[i] * 30, 2, 8))  # nearer joints draw larger
            if i in (THUMB_TIP, INDEX_TIP):
                cv2.circle(frame, _pt(pts[i]), radius + 2, (0, 255, 255), -1, AA)
                cv2.circle(frame, _pt(pts[i]), radius + 4, (255, 255, 255), 1, AA)
            else:
                cv2.circle(frame, _pt(pts[i]), radius, (80, 220, 100), -1, AA)

    def draw_gimbal(self, frame: np.ndarray, pose) -> None:
        """Isometric projection of the hand's local basis (X red, Y green, Z blue)."""
        fh, fw = frame.shape[:2]
        x1, y1, x2, y2 = self.gimbal_rect(fw, fh)
        _panel(frame, (x1, y1, x2, y2))
        cv2.putText(frame, "3D ORIENTATION", (x1 + 10, y1 + 18), FONT, 0.38, TEXT_DIM, 1, AA)
        ox, oy, axis_len = x1 + 62, y1 + 62, 40

        def proj(v) -> Tuple[int, int]:
            v = np.asarray(v, dtype=np.float64)
            return (int(ox + axis_len * (v[0] - 0.35 * v[2])),
                    int(oy + axis_len * (v[1] + 0.35 * v[2])))

        for vec, color, label in (
            (pose.basis_x, (50, 50, 240), "X"),
            (pose.basis_y, (50, 230, 80), "Y"),
            (pose.basis_z, (255, 180, 50), "Z"),
        ):
            tip = proj(vec)
            cv2.arrowedLine(frame, (ox, oy), tip, color, 2, AA, tipLength=0.25)
            cv2.putText(frame, label, (tip[0] + 4, tip[1]), FONT, 0.4, color, 1, AA)
        cv2.circle(frame, (ox, oy), 3, (255, 255, 255), -1, AA)

        tx, ty = x1 + 128, y1 + 42
        for k, (name, val) in enumerate(
            (("Pitch", pose.pitch_deg), ("Yaw", pose.yaw_deg), ("Roll", pose.roll_deg))
        ):
            cv2.putText(frame, f"{name:<5} {float(val):+6.1f}", (tx, ty + 24 * k), FONT, 0.42, TEXT, 1, AA)

    def draw_pinch_meter(self, frame: np.ndarray, tracking: HandTrackingFrame, top_inset: int = 0) -> None:
        fh, fw = frame.shape[:2]
        x1, y1, x2, y2 = self.pinch_meter_rect(fw, fh, top_inset)
        _panel(frame, (x1, y1, x2, y2))

        pinched = tracking.pinch_state in (PinchState.PINCH_START, PinchState.PINCHING)
        if pinched and tracking.is_eraser_gesture:
            text, color = "PINCH (ERASER)", ERASER_COLOR
        elif pinched:
            text, color = "PINCH (DRAW)", (50, 255, 100)
        else:
            text, color = "OPEN (HOVER)", (200, 200, 200)
        cv2.putText(frame, text, (x1 + 12, y1 + 22), FONT, 0.48, color, 1, AA)
        cv2.putText(
            frame,
            f"3D gap {tracking.pinch_dist_3d_m * 100.0:.1f} cm  ratio {tracking.pinch_ratio:.2f}",
            (x1 + 12, y1 + 42), FONT, 0.38, TEXT_DIM, 1, AA,
        )
        bx1, by1, bx2, by2 = x1 + 12, y1 + 52, x2 - 12, y1 + 62
        cv2.rectangle(frame, (bx1, by1), (bx2, by2), (55, 55, 60), -1)
        fill = int((bx2 - bx1) * min(max(tracking.pinch_progress, 0.0), 1.0))
        if fill > 0:
            cv2.rectangle(frame, (bx1, by1), (bx1 + fill, by2), color if pinched else (255, 180, 50), -1)

    def draw_cursor(self, frame: np.ndarray, tracking: HandTrackingFrame, state: AppStateSnapshot) -> None:
        if tracking.cursor_xy is None:
            return
        c = _pt(tracking.cursor_xy)
        erasing = state.active_tool is ToolType.ERASER or tracking.is_eraser_gesture
        pinched = tracking.pinch_state in (PinchState.PINCH_START, PinchState.PINCHING)
        color = ERASER_COLOR if erasing else PALETTE.get(state.active_color_name, (255, 255, 255))

        if state.active_tool is ToolType.LASSO and not erasing:
            cv2.circle(frame, c, 10, LASSO_COLOR, 1, AA)
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                cv2.line(frame, (c[0] + 5 * dx, c[1] + 5 * dy), (c[0] + 14 * dx, c[1] + 14 * dy), LASSO_COLOR, 1, AA)
            return
        if pinched:
            radius = max(int(state.eraser_size // 2 if erasing else state.brush_size), 2)
            cv2.circle(frame, c, radius + 4, (255, 255, 255), 1, AA)
            cv2.circle(frame, c, radius, color, 2 if erasing else -1, AA)
            return
        cv2.circle(frame, c, 12, (255, 255, 255), 1, AA)
        cv2.circle(frame, c, 4, color, -1, AA)
        pose = tracking.pose
        if pose is not None:
            tip = pose.middle_tip_2d if erasing else pose.index_tip_2d
            cv2.line(frame, _pt(pose.thumb_tip_2d), _pt(tip), (150, 200, 255), 1, AA)

    def draw_dwell_ring(self, frame: np.ndarray, tracking: HandTrackingFrame) -> None:
        """Hold-to-Snap feedback: radial arc filling from 0.15 s to the snap time."""
        if tracking.cursor_xy is None or tracking.dwell_duration_sec <= self.dwell_ring_min_sec:
            return
        progress = self.dwell_ring_progress(tracking.dwell_duration_sec)
        c = _pt(tracking.cursor_xy)
        r = DWELL_RING_RADIUS
        cv2.circle(frame, c, r, DWELL_TRACK, 1, AA)
        if progress > 0.0:
            cv2.ellipse(frame, c, (r, r), -90.0, 0.0, 360.0 * progress, DWELL_ARC, 3, AA)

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
            cv2.rectangle(frame, (ix1, iy1), (ix2, iy2), fill, -1, cv2.LINE_8)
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
        _panel(frame, (x1, y1, x2, y2), alpha=0.82)
        cv2.putText(frame, "PREDICT vs MEASURED  [D]", (x1 + 10, y1 + 20), FONT, 0.45, ACCENT, 1, AA)

        bx = x1 + 10
        bx += self._badge(frame, bx, y1 + 30, tracking.tracker_mode.value, MODE_COLORS[tracking.tracker_mode]) + 8
        self._badge(frame, bx, y1 + 30, tracking.tracking_status.value, STATUS_COLORS[tracking.tracking_status])

        def dist(a, b) -> str:
            if a is None or b is None:
                return "--"
            return f"{math.hypot(a[0] - b[0], a[1] - b[1]):.1f} px"

        rows = (
            (MEASURED_COLOR, "Raw measured", meas),
            (PREDICTED_COLOR, "Kalman prior", pred),
            (CORRECTED_COLOR, "Corrected", corr),
        )
        ty = y1 + 74
        for color, label, xy in rows:
            cv2.circle(frame, (x1 + 16, ty - 4), 5, color, -1, AA)
            value = "--" if xy is None else f"({xy[0]:.0f}, {xy[1]:.0f})"
            cv2.putText(frame, f"{label:<13}{value}", (x1 + 28, ty), FONT, 0.4, TEXT, 1, AA)
            ty += 18
        cv2.putText(frame, f"innovation |z-x-| {dist(meas, pred)}", (x1 + 10, ty + 2), FONT, 0.38, TEXT_DIM, 1, AA)
        cv2.putText(frame, f"correction |z-x+| {dist(meas, corr)}", (x1 + 10, ty + 18), FONT, 0.38, TEXT_DIM, 1, AA)

    @staticmethod
    def _badge(frame: np.ndarray, x: int, y: int, text: str, color: Color) -> int:
        """Filled pill badge at (x, y) top-left; returns its width."""
        (tw, th), _ = cv2.getTextSize(text, FONT, 0.42, 1)
        w, h = tw + 16, 22
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, -1, cv2.LINE_8)
        cv2.putText(frame, text, (x + 8, y + (h + th) // 2), FONT, 0.42, (20, 20, 20), 1, AA)
        return w

    # ------------------------------------------------------------- status bar
    def draw_status_bar(self, frame: np.ndarray, state: AppStateSnapshot, fps: float = 0.0) -> None:
        fh, fw = frame.shape[:2]
        y1 = fh - self.status_bar_height
        cv2.rectangle(frame, (0, y1), (fw - 1, fh - 1), (18, 18, 22), -1)

        size = state.eraser_size if state.active_tool is ToolType.ERASER else state.brush_size
        segments: List[Tuple[str, Color]] = [
            (f"FPS {fps:.0f}" if fps > 0 else "FPS --", (180, 255, 180)),
            (f"Tool {state.active_tool.value}", TEXT),
            (f"Size {size}px", TEXT),
            (f"View {state.canvas_mode.value}", (100, 220, 255)),
            (f"Tracker {state.tracker_mode.value}", MODE_COLORS.get(state.tracker_mode, TEXT)),
            (f"Shape {'ON' if state.auto_shape_enabled else 'OFF'}", TEXT_DIM),
            (f"Emoji {'ON' if state.face_emoji_enabled else 'OFF'}", TEXT_DIM),
        ]
        hint = "[H] Help  [D] Debug  [Q] Quit"
        swatch = 14

        def total_width(scale: float, with_hint: bool) -> int:
            gap = int(22 * scale / 0.46)
            tw = sum(cv2.getTextSize(t, FONT, scale, 1)[0][0] for t, _ in segments)
            tw += gap * len(segments) + swatch + 8 + 14
            if with_hint:
                tw += cv2.getTextSize(hint, FONT, scale * 0.92, 1)[0][0] + gap
            return tw

        scale, with_hint = 0.46, True
        while total_width(scale, with_hint) > fw and scale > 0.3:
            if with_hint and scale <= 0.4:
                with_hint = False
                scale = 0.46
                continue
            scale = round(scale - 0.02, 2)
        gap = int(22 * scale / 0.46)
        baseline = y1 + (self.status_bar_height + cv2.getTextSize("Ag", FONT, scale, 1)[0][1]) // 2

        x = 14
        for i, (text, color) in enumerate(segments):
            if i == 2:  # active colour swatch before the size readout
                swatch_color = ERASER_COLOR if state.active_tool is ToolType.ERASER else \
                    PALETTE.get(state.active_color_name, (255, 255, 255))
                cy = y1 + self.status_bar_height // 2
                cv2.rectangle(frame, (x, cy - swatch // 2), (x + swatch, cy + swatch // 2), swatch_color, -1)
                x += swatch + 8
            cv2.putText(frame, text, (x, baseline), FONT, scale, color, 1, AA)
            x += cv2.getTextSize(text, FONT, scale, 1)[0][0] + gap
        if with_hint:
            hw_ = cv2.getTextSize(hint, FONT, scale * 0.92, 1)[0][0]
            cv2.putText(frame, hint, (fw - hw_ - 14, baseline), FONT, scale * 0.92, TEXT_DIM, 1, AA)

    # ---------------------------------------------------------------- dialogs
    def draw_help(self, frame: np.ndarray) -> None:
        fh, fw = frame.shape[:2]
        scale = 0.46
        line_h = 22
        text_w = max(cv2.getTextSize(t, FONT, scale, 1)[0][0] for t in HELP_LINES)
        w, h = text_w + 48, line_h * len(HELP_LINES) + 30
        fit = min(1.0, (fw - 24) / w, (fh - self.status_bar_height - 24) / h)
        if fit < 1.0:
            scale, line_h = scale * fit, max(int(line_h * fit), 10)
            w, h = int(w * fit), line_h * len(HELP_LINES) + 30
        x1, y1 = (fw - w) // 2, max((fh - self.status_bar_height - h) // 2, 0)
        _panel(frame, (x1, y1, x1 + w, y1 + h), alpha=0.9, border=(120, 120, 140))
        ty = y1 + 26
        for k, line in enumerate(HELP_LINES):
            color = ACCENT if (k == 0 or line.endswith(":")) else TEXT
            cv2.putText(frame, line, (x1 + 24, ty), FONT, scale, color, 1, AA)
            ty += line_h

    # -------------------------------------------------------- capture feedback
    def draw_countdown(self, frame: np.ndarray, remaining_sec: float) -> None:
        fh, fw = frame.shape[:2]
        label = self.countdown_label(remaining_sec)
        scale = max(min(fw, fh) / 720.0 * 4.0, 1.5)
        thick = max(int(scale * 2.5), 2)
        (tw, th), _ = cv2.getTextSize(label, FONT, scale, thick)
        cx, cy = fw // 2, (fh - self.status_bar_height) // 2
        radius = int(max(tw, th) * 0.95) + 10
        _blend_circle_dark(frame, (cx, cy), radius)
        frac = remaining_sec - math.floor(remaining_sec - 1e-9) if remaining_sec > 0 else 0.0
        cv2.ellipse(frame, (cx, cy), (radius, radius), -90.0, 0.0, 360.0 * min(frac, 1.0), ACCENT, 3, AA)
        cv2.putText(frame, label, (cx - tw // 2, cy + th // 2), FONT, scale, (255, 255, 255), thick, AA)

    def draw_toast(self, frame: np.ndarray, message: str) -> None:
        fh, fw = frame.shape[:2]
        scale = 0.55
        (tw, th), _ = cv2.getTextSize(message, FONT, scale, 1)
        while tw > fw - 60 and scale > 0.32:
            scale -= 0.03
            (tw, th), _ = cv2.getTextSize(message, FONT, scale, 1)
        w, h = tw + 36, th + 22
        y2 = fh - self.status_bar_height - 16
        x1 = (fw - w) // 2
        _panel(frame, (x1, y2 - h, x1 + w, y2), alpha=0.85, border=ACCENT)
        cv2.putText(frame, message, (x1 + 18, y2 - (h - th) // 2), FONT, scale, (255, 255, 255), 1, AA)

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
