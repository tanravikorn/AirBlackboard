"""
snap_controller.py - [T15] GoodNotes Hold-to-Snap & Live Drag-Resize Controller.

Implements the stateful interaction bridge between Dev 1 (`HandTrackingFrame`),
Dev 3 (`ShapeRecognizerProtocol`), and Dev 2 (`SceneManagerProtocol`):

1. `IDLE` -> `TRACKING_STROKE` when drawing with `ToolType.PEN` (`enabled=True`).
2. `TRACKING_STROKE` -> `SNAPPED_ADJUSTING` within 1 frame once stationary pinch
   dwell (`frame.dwell_duration_sec`) reaches `hold_threshold_sec` (~0.55 s) and
   `recognizer.recognize(...)` returns a valid primitive (`fit.is_valid`). If
   recognition returns `ShapeType.NONE`, marks the stroke as checked so recognition
   is never re-run on subsequent frames of that stroke.
3. `SNAPPED_ADJUSTING`: while still `PINCHING`, dragging the cursor dynamically
   updates the live snapped preview losslessly from the immutable snap baseline:
   - `LINE`: pins the start vertex and moves the end vertex smoothly with the cursor.
   - `CIRCLE`, `ELLIPSE`, `TRIANGLE`, `RECTANGLE`: pins the shape center and scales
     proportionally to cursor distance from center.
4. `PINCH_STOP` (or hand loss): finalizes the snapped `ShapeElement` in
   `SceneManager` (when bound) and resets cleanly to `IDLE`.

Units
-----
- Pixel coordinates, radii, deadzones, and lengths: pixels (`px`)
- Dwell duration and hold thresholds: seconds (`s`)
- Orientation angles: degrees (`deg`)
- Scale factors and confidence scores: dimensionless
"""

from __future__ import annotations

from enum import Enum
import math
from typing import List, Optional, Sequence, Tuple

from src.contracts import (
    HandTrackingFrame,
    PinchState,
    SceneManagerProtocol,
    ShapeFitResult,
    ShapeRecognizerProtocol,
    ShapeType,
    ToolType,
    TrackingStatus,
)

from .debug_view import ShapeDebugInfo

_EPS: float = 1e-9
_MIN_CONIC_AXIS_PX: float = 4.0


class SnapState(Enum):
    """Lifecycle states of the GoodNotes Hold-to-Snap controller."""

    IDLE = "IDLE"
    TRACKING_STROKE = "TRACKING_STROKE"
    SNAPPED_ADJUSTING = "SNAPPED_ADJUSTING"


def _extract_finite_xy(pt: Optional[Tuple[float, float]]) -> Optional[Tuple[float, float]]:
    """Return validated finite `(x, y)` pixel coordinates (`px`), or `None`."""
    if pt is None or len(pt) != 2:
        return None
    x, y = float(pt[0]), float(pt[1])
    if not (math.isfinite(x) and math.isfinite(y)):
        return None
    return (x, y)


def _clone_fit(fit: ShapeFitResult) -> ShapeFitResult:
    """Create an isolated shallow-immutable copy of `ShapeFitResult`."""
    return ShapeFitResult(
        shape_type=fit.shape_type,
        confidence=float(fit.confidence),
        vertices=list(fit.vertices) if fit.vertices is not None else None,
        center=(float(fit.center[0]), float(fit.center[1])) if fit.center is not None else None,
        axes=(float(fit.axes[0]), float(fit.axes[1])) if fit.axes is not None else None,
        angle_deg=float(fit.angle_deg),
    )


class SnapController:
    """GoodNotes Hold-to-Snap state machine and lossless live drag-resize controller.

    Parameters
    ----------
    recognizer : Optional[ShapeRecognizerProtocol], default=None
        Geometric classifier conforming to `ShapeRecognizerProtocol`. Lazily
        instantiates `ShapeRecognizer()` when omitted.
    hold_threshold_sec : float, default=0.55
        Stationary pinch dwell duration in seconds (`s`) required to trigger
        auto-shape evaluation (`> 0.0`).
    enabled : bool, default=True
        Whether Auto-Shape Hold-to-Snap is initially active.
    drag_deadzone_px : float, default=4.0
        Post-snap cursor tremor deadzone in pixels (`px`, `>= 0.0`) before live
        drag-resize engages, preserving axis-snapped geometry during release.
    min_scale : float, default=0.15
        Minimum proportional scale factor during center-pinned drag-resize (`> 0.0`).
    max_scale : float, default=8.0
        Maximum proportional scale factor during center-pinned drag-resize (`> min_scale`).
    min_line_length_px : float, default=8.0
        Minimum clamped `LINE` length in pixels (`px`, `> 0.0`) during endpoint drag.
    max_stroke_points : int, default=4096
        Upper bound on internally buffered per-stroke cursor samples (`>= 16`).
    """

    def __init__(
        self,
        recognizer: Optional[ShapeRecognizerProtocol] = None,
        *,
        hold_threshold_sec: float = 0.55,
        enabled: bool = True,
        drag_deadzone_px: float = 4.0,
        min_scale: float = 0.15,
        max_scale: float = 8.0,
        min_line_length_px: float = 8.0,
        max_stroke_points: int = 4096,
        debug_enabled: bool = False,
    ) -> None:
        if isinstance(hold_threshold_sec, bool) or not (
            math.isfinite(float(hold_threshold_sec)) and float(hold_threshold_sec) > 0.0
        ):
            raise ValueError(
                f"hold_threshold_sec must be a finite float > 0, got {hold_threshold_sec!r}."
            )
        if isinstance(drag_deadzone_px, bool) or not (
            math.isfinite(float(drag_deadzone_px)) and float(drag_deadzone_px) >= 0.0
        ):
            raise ValueError(
                f"drag_deadzone_px must be a finite float >= 0, got {drag_deadzone_px!r}."
            )
        if (
            isinstance(min_scale, bool)
            or isinstance(max_scale, bool)
            or not (
                math.isfinite(float(min_scale))
                and math.isfinite(float(max_scale))
                and 0.0 < float(min_scale) < float(max_scale)
            )
        ):
            raise ValueError(
                f"Expected 0 < min_scale < max_scale, got ({min_scale!r}, {max_scale!r})."
            )
        if isinstance(min_line_length_px, bool) or not (
            math.isfinite(float(min_line_length_px)) and float(min_line_length_px) > 0.0
        ):
            raise ValueError(
                f"min_line_length_px must be a finite float > 0, got {min_line_length_px!r}."
            )
        if isinstance(max_stroke_points, bool) or int(max_stroke_points) < 16:
            raise ValueError(
                f"max_stroke_points must be an int >= 16, got {max_stroke_points!r}."
            )

        if recognizer is None:
            from .recognizer import ShapeRecognizer

            recognizer = ShapeRecognizer()
        elif not isinstance(recognizer, ShapeRecognizerProtocol):
            raise TypeError(
                "recognizer must satisfy ShapeRecognizerProtocol (provide .recognize(points))."
            )

        self._recognizer: ShapeRecognizerProtocol = recognizer
        self.hold_threshold_sec: float = float(hold_threshold_sec)
        self.drag_deadzone_px: float = float(drag_deadzone_px)
        self.min_scale: float = float(min_scale)
        self.max_scale: float = float(max_scale)
        self.min_line_length_px: float = float(min_line_length_px)
        self.max_stroke_points: int = int(max_stroke_points)

        self._enabled: bool = bool(enabled)
        self._debug_enabled: bool = bool(debug_enabled)
        self._last_debug: Optional[ShapeDebugInfo] = None
        self._debug_sequence: int = 0
        self._state: SnapState = SnapState.IDLE
        self._stroke_points: List[Tuple[float, float]] = []
        self._stroke_evaluated: bool = False
        self._eval_cursor_xy: Optional[Tuple[float, float]] = None
        self._cancelled_until_release: bool = False

        self._base_fit: Optional[ShapeFitResult] = None
        self._active_fit: Optional[ShapeFitResult] = None
        self._snap_cursor_xy: Optional[Tuple[float, float]] = None
        self._last_adjust_xy: Optional[Tuple[float, float]] = None
        self._drag_engaged: bool = False
        self._pinned_center: Tuple[float, float] = (0.0, 0.0)
        self._ref_radius_px: float = 1.0
        self._min_safe_scale: float = self.min_scale
        self._line_unit_dir: Tuple[float, float] = (1.0, 0.0)

    @property
    def enabled(self) -> bool:
        """Whether Hold-to-Snap recognition is currently active."""
        return self._enabled

    @enabled.setter
    def enabled(self, value: bool) -> None:
        new_enabled = bool(value)
        if not new_enabled and self._state != SnapState.IDLE:
            self._clear_active_stroke(cancel_until_release=True)
        self._enabled = new_enabled

    def set_enabled(self, enabled: bool) -> None:
        """Enable or disable Hold-to-Snap (`False` immediately aborts active tracking)."""
        self.enabled = enabled

    @property
    def debug_enabled(self) -> bool:
        """Whether detailed `ShapeDebugInfo` diagnostics are captured on Hold-to-Snap."""
        return self._debug_enabled

    @debug_enabled.setter
    def debug_enabled(self, value: bool) -> None:
        self._debug_enabled = bool(value)

    def set_debug_enabled(self, enabled: bool) -> None:
        """Enable or disable `ShapeDebugInfo` diagnostic capture on recognition triggers."""
        self._debug_enabled = bool(enabled)

    @property
    def last_debug(self) -> Optional[ShapeDebugInfo]:
        """Most recent `ShapeDebugInfo` snapshot (persists across strokes for inspection)."""
        return self._last_debug

    @property
    def debug_sequence(self) -> int:
        """Monotonic counter incremented each time `last_debug` is updated."""
        return self._debug_sequence

    def clear_debug(self) -> None:
        """Clear the stored `last_debug` diagnostic snapshot."""
        self._last_debug = None

    @property
    def recognizer(self) -> ShapeRecognizerProtocol:
        """Underlying `ShapeRecognizerProtocol` instance."""
        return self._recognizer

    @property
    def state(self) -> SnapState:
        """Current state machine phase (`IDLE`, `TRACKING_STROKE`, `SNAPPED_ADJUSTING`)."""
        return self._state

    @property
    def is_snapped(self) -> bool:
        """`True` while a snapped shape is being held or live-adjusted prior to release."""
        return self._state == SnapState.SNAPPED_ADJUSTING

    @property
    def stroke_evaluated(self) -> bool:
        """`True` once the active stroke has already been evaluated by `recognizer`."""
        return self._stroke_evaluated

    @property
    def active_fit(self) -> Optional[ShapeFitResult]:
        """Defensive copy of the active snapped/resized `ShapeFitResult`, or `None`."""
        return _clone_fit(self._active_fit) if self._active_fit is not None else None

    @property
    def stroke_points(self) -> List[Tuple[float, float]]:
        """Defensive copy of buffered raw cursor coordinates (`px`) for the current stroke."""
        return list(self._stroke_points)

    def reset(self) -> None:
        """Reset state machine and buffers completely back to `SnapState.IDLE`."""
        self._clear_active_stroke(cancel_until_release=False)

    def _clear_active_stroke(self, *, cancel_until_release: bool) -> None:
        """Internal state wipe transitioning back to `SnapState.IDLE`."""
        self._state = SnapState.IDLE
        self._stroke_points.clear()
        self._stroke_evaluated = False
        self._eval_cursor_xy = None
        self._cancelled_until_release = cancel_until_release
        self._base_fit = None
        self._active_fit = None
        self._snap_cursor_xy = None
        self._last_adjust_xy = None
        self._drag_engaged = False

    def update(
        self,
        frame: HandTrackingFrame,
        active_tool: ToolType = ToolType.PEN,
        *,
        raw_points: Optional[Sequence[Tuple[float, float]]] = None,
        scene: Optional[SceneManagerProtocol] = None,
    ) -> Optional[ShapeFitResult]:
        """Advance the Hold-to-Snap state machine by one `HandTrackingFrame`.

        Parameters
        ----------
        frame : HandTrackingFrame
            Per-frame tracking telemetry from Dev 1 (`TrackingPipeline`), providing
            `pinch_state`, `cursor_xy`, `dwell_duration_sec`, `is_eraser_gesture`,
            and `tracking_status`.
        active_tool : ToolType, default=ToolType.PEN
            Currently active UI tool. Snapping is strictly gated to `ToolType.PEN`.
        raw_points : Optional[Sequence[Tuple[float, float]]], default=None
            Optional explicit raw stroke coordinates (`px`, e.g.,
            `scene.active_stroke_points`). When omitted, `SnapController` uses the
            coordinates accumulated automatically from `frame.cursor_xy`.
        scene : Optional[SceneManagerProtocol], default=None
            Optional `SceneManager` target. When provided, `SnapController` calls
            `scene.replace_active_with_shape(fit)` automatically on snap and on
            every live drag-resize update, plus idempotent `scene.end_stroke()` on
            `PINCH_STOP` when finalizing a snapped shape.

        Returns
        -------
        Optional[ShapeFitResult]
            - Newly snapped `ShapeFitResult` on the exact frame Hold-to-Snap triggers,
            - Updated `ShapeFitResult` on frames where live drag-resize adjusts geometry,
            - `None` on all other frames (idle, tracking, rejected `NONE`, or finalized).
        """
        pinch = frame.pinch_state

        # 1. Release / Hover / Lost hand always terminates any active gesture cleanly.
        if pinch == PinchState.PINCH_STOP:
            was_snapped = self._state == SnapState.SNAPPED_ADJUSTING
            self._clear_active_stroke(cancel_until_release=False)
            if was_snapped and scene is not None:
                scene.end_stroke()
            return None

        if pinch == PinchState.HOVER or frame.tracking_status == TrackingStatus.LOST:
            self._clear_active_stroke(cancel_until_release=False)
            return None

        # 2. Strict feature & tool guard: only active when enabled, PEN tool, and not eraser gesture.
        if not self._enabled or active_tool != ToolType.PEN or frame.is_eraser_gesture:
            if self._state != SnapState.IDLE:
                self._clear_active_stroke(cancel_until_release=True)
            elif pinch in (PinchState.PINCH_START, PinchState.PINCHING):
                self._cancelled_until_release = True
            return None

        xy = _extract_finite_xy(frame.cursor_xy)

        # 3. New pen-down stroke lifecycle start.
        if pinch == PinchState.PINCH_START:
            self._clear_active_stroke(cancel_until_release=False)
            self._state = SnapState.TRACKING_STROKE
            if xy is not None:
                self._stroke_points.append(xy)
            return self._check_hold_trigger(frame, xy, raw_points=raw_points, scene=scene)

        # 4. Sustained pinch (`PinchState.PINCHING`).
        if pinch == PinchState.PINCHING:
            if self._cancelled_until_release:
                return None

            if self._state == SnapState.IDLE:
                self._state = SnapState.TRACKING_STROKE
                if xy is not None:
                    self._stroke_points.append(xy)
                return self._check_hold_trigger(frame, xy, raw_points=raw_points, scene=scene)

            if self._state == SnapState.TRACKING_STROKE:
                if xy is not None and len(self._stroke_points) < self.max_stroke_points:
                    self._stroke_points.append(xy)
                # If a prior mid-stroke pause returned NONE and the user genuinely moved
                # away (>= 20 px) to continue drawing, re-arm Hold-to-Snap for the final pause.
                if (
                    self._stroke_evaluated
                    and xy is not None
                    and self._eval_cursor_xy is not None
                    and float(frame.dwell_duration_sec) < 0.15
                ):
                    moved = math.hypot(
                        xy[0] - self._eval_cursor_xy[0],
                        xy[1] - self._eval_cursor_xy[1],
                    )
                    if moved >= 20.0:
                        self._stroke_evaluated = False
                        self._eval_cursor_xy = None
                return self._check_hold_trigger(frame, xy, raw_points=raw_points, scene=scene)

            if self._state == SnapState.SNAPPED_ADJUSTING:
                return self._update_live_resize(xy, scene=scene)

        return None

    def _check_hold_trigger(
        self,
        frame: HandTrackingFrame,
        xy: Optional[Tuple[float, float]],
        *,
        raw_points: Optional[Sequence[Tuple[float, float]]],
        scene: Optional[SceneManagerProtocol],
    ) -> Optional[ShapeFitResult]:
        """Evaluate Hold-to-Snap once when stationary dwell reaches `hold_threshold_sec`."""
        if self._stroke_evaluated:
            return None

        dwell = float(frame.dwell_duration_sec)
        if not math.isfinite(dwell) or dwell < self.hold_threshold_sec:
            return None

        if raw_points is not None:
            candidate_pts: List[Tuple[float, float]] = [
                (float(p[0]), float(p[1])) for p in raw_points
            ]
        else:
            candidate_pts = list(self._stroke_points)

        # Do not burn the stroke's evaluation if the user paused while aiming
        # before actually drawing (>= 5 samples and >= 25 px travel).
        if len(candidate_pts) < 5:
            return None
        travel_px = 0.0
        prev_x, prev_y = candidate_pts[0]
        for cx, cy in candidate_pts[1:]:
            travel_px += math.hypot(cx - prev_x, cy - prev_y)
            prev_x, prev_y = cx, cy
            if travel_px >= 25.0:
                break
        if travel_px < 25.0:
            return None

        # Mark evaluated BEFORE calling recognize so ShapeType.NONE is never re-checked
        # across consecutive stationary frames of the same hold.
        self._stroke_evaluated = True
        self._eval_cursor_xy = xy

        if self._debug_enabled and hasattr(self._recognizer, "recognize_with_debug"):
            fit, dbg_info = getattr(self._recognizer, "recognize_with_debug")(candidate_pts)
            self._last_debug = dbg_info
            self._debug_sequence += 1
        else:
            fit = self._recognizer.recognize(candidate_pts)
        if not isinstance(fit, ShapeFitResult) or not fit.is_valid:
            return None

        anchor_xy = xy
        if anchor_xy is None and candidate_pts:
            anchor_xy = _extract_finite_xy(candidate_pts[-1])

        self._enter_snapped_adjusting(fit, anchor_xy)
        out_fit = _clone_fit(fit)
        if scene is not None:
            scene.replace_active_with_shape(out_fit)
        return out_fit

    def _enter_snapped_adjusting(
        self,
        fit: ShapeFitResult,
        anchor_xy: Optional[Tuple[float, float]],
    ) -> None:
        """Initialize immutable baseline geometry for lossless `SNAPPED_ADJUSTING` scaling."""
        base = _clone_fit(fit)
        self._state = SnapState.SNAPPED_ADJUSTING
        self._base_fit = base
        self._active_fit = _clone_fit(base)
        self._drag_engaged = False

        if base.shape_type == ShapeType.LINE and base.vertices and len(base.vertices) == 2:
            v0 = base.vertices[0]
            v1 = base.vertices[1]
            dx = v1[0] - v0[0]
            dy = v1[1] - v0[1]
            length = math.hypot(dx, dy)
            if length > _EPS:
                self._line_unit_dir = (dx / length, dy / length)
            else:
                self._line_unit_dir = (1.0, 0.0)
            eff_anchor = anchor_xy if anchor_xy is not None else v1
            self._snap_cursor_xy = eff_anchor
            self._last_adjust_xy = eff_anchor
            return

        if base.shape_type in (ShapeType.CIRCLE, ShapeType.ELLIPSE) and base.center and base.axes:
            cx, cy = base.center
            rx, ry = base.axes
            self._pinned_center = (cx, cy)
            geom_r = math.sqrt(max(_EPS, rx * ry))
            min_axis = max(_EPS, min(rx, ry))
            self._min_safe_scale = max(self.min_scale, _MIN_CONIC_AXIS_PX / min_axis)
        elif base.vertices and len(base.vertices) >= 3:
            k = float(len(base.vertices))
            cx = sum(v[0] for v in base.vertices) / k
            cy = sum(v[1] for v in base.vertices) / k
            self._pinned_center = (cx, cy)
            dists = [math.hypot(v[0] - cx, v[1] - cy) for v in base.vertices]
            geom_r = sum(dists) / k
            min_vert_r = max(_EPS, min(dists))
            self._min_safe_scale = max(self.min_scale, 4.0 / min_vert_r)
        else:
            self._pinned_center = (0.0, 0.0)
            geom_r = 32.0
            self._min_safe_scale = self.min_scale

        if anchor_xy is not None:
            eff_anchor = anchor_xy
            raw_r0 = math.hypot(anchor_xy[0] - self._pinned_center[0], anchor_xy[1] - self._pinned_center[1])
        else:
            eff_anchor = (self._pinned_center[0] + geom_r, self._pinned_center[1])
            raw_r0 = geom_r

        self._snap_cursor_xy = eff_anchor
        self._last_adjust_xy = eff_anchor
        self._ref_radius_px = max(raw_r0, 0.25 * geom_r, 8.0)

    def _update_live_resize(
        self,
        xy: Optional[Tuple[float, float]],
        *,
        scene: Optional[SceneManagerProtocol],
    ) -> Optional[ShapeFitResult]:
        """Compute updated `ShapeFitResult` when cursor drags while `SNAPPED_ADJUSTING`."""
        if xy is None or self._base_fit is None:
            return None

        if not self._drag_engaged:
            if self._snap_cursor_xy is None:
                self._snap_cursor_xy = xy
            drift = math.hypot(
                xy[0] - self._snap_cursor_xy[0],
                xy[1] - self._snap_cursor_xy[1],
            )
            if drift <= self.drag_deadzone_px:
                return None
            self._drag_engaged = True

        if (
            self._last_adjust_xy is not None
            and abs(xy[0] - self._last_adjust_xy[0]) <= 1e-6
            and abs(xy[1] - self._last_adjust_xy[1]) <= 1e-6
        ):
            return None

        self._last_adjust_xy = xy
        resized = self._compute_resized_fit(self._base_fit, xy)
        self._active_fit = resized
        out_fit = _clone_fit(resized)
        if scene is not None:
            scene.replace_active_with_shape(out_fit)
        return out_fit

    def _compute_resized_fit(
        self,
        base: ShapeFitResult,
        cursor_xy: Tuple[float, float],
    ) -> ShapeFitResult:
        """Transform immutable `base` fit according to `cursor_xy` (`px`)."""
        # 1. LINE: pin start vertex V0, move end vertex V1 smoothly with cursor.
        if base.shape_type == ShapeType.LINE and base.vertices and len(base.vertices) == 2:
            x0, y0 = base.vertices[0]
            dx = cursor_xy[0] - x0
            dy = cursor_xy[1] - y0
            dist = math.hypot(dx, dy)
            if dist >= self.min_line_length_px:
                x1, y1 = cursor_xy[0], cursor_xy[1]
                self._line_unit_dir = (dx / dist, dy / dist)
            elif dist > _EPS:
                ux, uy = dx / dist, dy / dist
                self._line_unit_dir = (ux, uy)
                x1 = x0 + self.min_line_length_px * ux
                y1 = y0 + self.min_line_length_px * uy
            else:
                ux, uy = self._line_unit_dir
                x1 = x0 + self.min_line_length_px * ux
                y1 = y0 + self.min_line_length_px * uy

            angle_deg = math.degrees(math.atan2(y1 - y0, x1 - x0))
            return ShapeFitResult(
                shape_type=ShapeType.LINE,
                confidence=base.confidence,
                vertices=[(x0, y0), (x1, y1)],
                angle_deg=angle_deg,
            )

        # 2. Closed primitives: pin center and scale proportionally to radial distance.
        cx, cy = self._pinned_center
        curr_r = math.hypot(cursor_xy[0] - cx, cursor_xy[1] - cy)
        raw_scale = curr_r / max(self._ref_radius_px, _EPS)
        upper = max(self._min_safe_scale, self.max_scale)
        scale = max(self._min_safe_scale, min(upper, raw_scale))

        if base.shape_type in (ShapeType.CIRCLE, ShapeType.ELLIPSE) and base.axes:
            rx0, ry0 = base.axes
            if base.shape_type == ShapeType.CIRCLE:
                r_scaled = rx0 * scale
                scaled_axes = (r_scaled, r_scaled)
            else:
                scaled_axes = (rx0 * scale, ry0 * scale)
            return ShapeFitResult(
                shape_type=base.shape_type,
                confidence=base.confidence,
                center=(cx, cy),
                axes=scaled_axes,
                angle_deg=base.angle_deg,
            )

        if base.vertices:
            scaled_verts = [
                (cx + scale * (vx - cx), cy + scale * (vy - cy))
                for vx, vy in base.vertices
            ]
            return ShapeFitResult(
                shape_type=base.shape_type,
                confidence=base.confidence,
                vertices=scaled_verts,
                angle_deg=base.angle_deg,
            )

        return _clone_fit(base)
