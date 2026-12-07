"""
demo.py - [T17/T18] No-webcam mouse sandbox for the Air-Toolbar v2 + HUD (Dev 4).

Run:  python -m src.ui.demo [--width 1280 --height 720]

Mouse stands in for the tracked hand:
- Move            -> hover (hold still ~0.7 s on a button to dwell-activate)
- Left press      -> PINCH_START (instant tap), hold -> PINCHING, release -> PINCH_STOP
- Pen: press-drag to draw (demo-only ink, not Dev 2's SceneManager); Eraser: drag over strokes
- Z / Y undo / redo, C clear, E eraser, P pen (toolbar buttons work too)
- Hold still while pressed -> Hold-to-Snap dwell ring
- Lasso tool: drag a loop -> SelectionBox; hover handles; click the red x to delete
- D debug overlay (noisy simulated measurement, prior, corrected; spikes get GATED)
- M cycle tracker mode, H help, K skeleton-off, S 3 s capture countdown
- Window size keys: 1 = 1280x720, 2 = 960x540, 3 = 640x360
- Q / Esc         -> quit

Emitted UIActions are printed and applied to a local AppStateSnapshot so the
toolbar's highlight / toggle / disabled states can be checked by eye.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import time
import math
from typing import List, Optional, Tuple

import cv2
import numpy as np

from src.contracts import (
    AppStateSnapshot,
    PALETTE,
    CanvasMode,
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
from src.capture import CaptureController, alpha_over
from src.ui.hud import HUDOverlay
from src.ui.toolbar import AirToolbar

WINDOW = "AirToolbar v2 + HUD sandbox"
_TRACKER_MODES = list(TrackerMode)
_SIZES = {ord("1"): (1280, 720), ord("2"): (960, 540), ord("3"): (640, 360)}
_MODES = list(CanvasMode)


def apply_action(state: AppStateSnapshot, action: UIAction) -> AppStateSnapshot:
    """Apply a UIAction to a sandbox state (stand-in for run.py's dispatcher)."""
    t = action.action_type
    if t == UIActionType.SET_COLOR:
        return replace(state, active_color_name=action.value)
    if t == UIActionType.SET_TOOL:
        return replace(state, active_tool=action.value)
    if t == UIActionType.BRUSH_INC:
        return replace(state, brush_size=min(40, state.brush_size + 2))
    if t == UIActionType.BRUSH_DEC:
        return replace(state, brush_size=max(1, state.brush_size - 2))
    if t == UIActionType.TOGGLE_AUTO_SHAPE:
        return replace(state, auto_shape_enabled=not state.auto_shape_enabled)
    if t == UIActionType.TOGGLE_FACE_EMOJI:
        return replace(state, face_emoji_enabled=not state.face_emoji_enabled)
    if t == UIActionType.TOGGLE_CANVAS_MODE:
        nxt = _MODES[(_MODES.index(state.canvas_mode) + 1) % len(_MODES)]
        return replace(state, canvas_mode=nxt)
    if t == UIActionType.UNDO:
        return replace(state, can_undo=False, can_redo=True)
    if t == UIActionType.REDO:
        return replace(state, can_undo=True, can_redo=False)
    if t == UIActionType.CLEAR:
        return replace(state, can_undo=False, can_redo=False, selection_box=None)
    if t == UIActionType.CYCLE_TRACKER_MODE:
        nxt = _TRACKER_MODES[(_TRACKER_MODES.index(state.tracker_mode) + 1) % len(_TRACKER_MODES)]
        return replace(state, tracker_mode=nxt)
    if t == UIActionType.TOGGLE_DEBUG_OVERLAY:
        return replace(state, show_debug_overlay=not state.show_debug_overlay)
    return state  # CAPTURE_SAVE etc.: nothing to change in the sandbox


class _Mouse:
    """Translates OpenCV mouse events into cursor + PinchState."""

    def __init__(self) -> None:
        self.xy: Optional[Tuple[float, float]] = None
        self.down = False
        self._pending: Optional[PinchState] = None

    def on_event(self, event: int, x: int, y: int, flags: int, param: object) -> None:
        self.xy = (float(x), float(y))
        if event == cv2.EVENT_LBUTTONDOWN:
            self.down, self._pending = True, PinchState.PINCH_START
        elif event == cv2.EVENT_LBUTTONUP:
            self.down, self._pending = False, PinchState.PINCH_STOP

    def pinch_state(self) -> PinchState:
        if self._pending is not None:
            state, self._pending = self._pending, None
            return state
        return PinchState.PINCHING if self.down else PinchState.HOVER


class _SimTracker:
    """
    Fake Predict-Correct tracker so the debug overlay has something to show:
    measurement = mouse + Gaussian noise (+ a 70 px spike every ~2.5 s),
    prior = constant-velocity prediction, gate at 45 px of innovation.
    """

    GATE_PX = 45.0
    MAX_GATED = 3  # consecutive rejections before re-acquiring on the measurement

    def __init__(self, seed: int = 0) -> None:
        self._rng = np.random.default_rng(seed)
        self._x: Optional[np.ndarray] = None
        self._v = np.zeros(2)
        self._t = 0.0
        self._next_spike = 2.5
        self._gated = 0

    def step(self, mouse_xy, now: float, mode: TrackerMode):
        if mouse_xy is None:
            self._x = None
            return None, None, None, TrackingStatus.LOST
        z = np.asarray(mouse_xy, dtype=np.float64) + self._rng.normal(0.0, 2.5, 2)
        if now >= self._next_spike:
            z = z + self._rng.choice([-1.0, 1.0], 2) * 50.0
            self._next_spike = now + 2.5
        if self._x is None:
            self._x, self._t = z, now
            return tuple(z), None, tuple(z), TrackingStatus.MEASURED
        dt = min(max(now - self._t, 1e-3), 0.1)
        self._t = now
        if mode is TrackerMode.RAW:
            self._x = z
            return tuple(z), None, tuple(z), TrackingStatus.MEASURED
        if mode is TrackerMode.ONE_EURO:
            self._x = self._x + 0.5 * (z - self._x)
            return tuple(z), None, tuple(self._x), TrackingStatus.MEASURED
        prior = self._x + self._v * dt
        innovation = z - prior
        if math.hypot(*innovation) > self.GATE_PX:
            self._gated += 1
            if self._gated > self.MAX_GATED:  # real motion, not a spike: re-acquire
                self._x, self._v, self._gated = z, np.zeros(2), 0
                return tuple(z), tuple(prior), tuple(z), TrackingStatus.MEASURED
            self._x = prior
            return tuple(z), tuple(prior), tuple(prior), TrackingStatus.GATED
        self._gated = 0
        post = prior + 0.45 * innovation
        self._v = 0.7 * self._v + 0.3 * (post - self._x) / dt
        self._x = post
        return tuple(z), tuple(prior), tuple(post), TrackingStatus.MEASURED


Stroke = Tuple[Tuple[Tuple[float, float], ...], Tuple[int, int, int], int]


class _DemoInk:
    """
    Throw-away stroke store so the sandbox can be drawn in. It only stands in for
    Dev 2's SceneManager (no vectors, shapes or partial erase): whole strokes are
    kept as point tuples, erasing removes any stroke the eraser touches, and
    undo/redo restore snapshots of the stroke list.
    """

    def __init__(self) -> None:
        self.strokes: List[Stroke] = []
        self._active: Optional[List[Tuple[float, float]]] = None
        self._style: Tuple[Tuple[int, int, int], int] = ((255, 255, 255), 5)
        self._undo: List[List[Stroke]] = []
        self._redo: List[List[Stroke]] = []

    @property
    def can_undo(self) -> bool:
        return bool(self._undo)

    @property
    def can_redo(self) -> bool:
        return bool(self._redo)

    @property
    def drawing(self) -> bool:
        return self._active is not None

    def _checkpoint(self) -> None:
        self._undo.append(list(self.strokes))
        self._redo.clear()

    def begin(self, pt: Tuple[float, float], color: Tuple[int, int, int], thickness: int) -> None:
        self._active, self._style = [pt], (color, max(int(thickness), 1))

    def extend(self, pt: Tuple[float, float]) -> None:
        if self._active is not None and math.dist(self._active[-1], pt) >= 1.0:
            self._active.append(pt)

    def end(self) -> None:
        if self._active:
            self._checkpoint()
            self.strokes.append((tuple(self._active), *self._style))
        self._active = None

    def erase_at(self, pt: Tuple[float, float], radius: float) -> bool:
        keep = [s for s in self.strokes
                if min(math.dist(p, pt) for p in s[0]) > radius + s[2] / 2]
        if len(keep) == len(self.strokes):
            return False
        self._checkpoint()
        self.strokes = keep
        return True

    def undo(self) -> None:
        if self._undo:
            self._redo.append(list(self.strokes))
            self.strokes = self._undo.pop()

    def redo(self) -> None:
        if self._redo:
            self._undo.append(list(self.strokes))
            self.strokes = self._redo.pop()

    def clear(self) -> None:
        if self.strokes:
            self._checkpoint()
            self.strokes = []

    def render_bgra(self, width: int, height: int) -> np.ndarray:
        """Drawing layer in the BGRA format CleanCaptureExporter expects."""
        layer = np.zeros((height, width, 4), dtype=np.uint8)
        items = list(self.strokes)
        if self._active:
            items.append((tuple(self._active), *self._style))
        for pts, color, thickness in items:
            arr = np.round(np.asarray(pts)).astype(np.int32)
            if len(arr) == 1:
                cv2.circle(layer, tuple(int(v) for v in arr[0]), max(thickness // 2, 1), (*color, 255), -1, cv2.LINE_AA)
            else:
                cv2.polylines(layer, [arr], False, (*color, 255), thickness, cv2.LINE_AA)
        return layer


def _background(width: int, height: int) -> np.ndarray:
    yy, xx = np.mgrid[0:height, 0:width]
    return np.dstack([xx * 120 // width + 40, yy * 120 // height + 60,
                      np.full_like(xx, 90)]).astype(np.uint8)


_KEY_ACTIONS = {
    ord("z"): UIAction(UIActionType.UNDO), ord("Z"): UIAction(UIActionType.UNDO),
    ord("y"): UIAction(UIActionType.REDO), ord("Y"): UIAction(UIActionType.REDO),
    ord("c"): UIAction(UIActionType.CLEAR), ord("C"): UIAction(UIActionType.CLEAR),
    ord("e"): UIAction(UIActionType.SET_TOOL, ToolType.ERASER),
    ord("E"): UIAction(UIActionType.SET_TOOL, ToolType.ERASER),
    ord("p"): UIAction(UIActionType.SET_TOOL, ToolType.PEN),
    ord("P"): UIAction(UIActionType.SET_TOOL, ToolType.PEN),
}


def _apply_ink(ink: _DemoInk, action: UIAction) -> None:
    t = action.action_type
    if t is UIActionType.UNDO:
        ink.undo()
    elif t is UIActionType.REDO:
        ink.redo()
    elif t is UIActionType.CLEAR:
        ink.clear()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    args = parser.parse_args()

    width, height = args.width, args.height
    toolbar = AirToolbar(width, height)
    hud = HUDOverlay()
    capture = CaptureController()
    tracker = _SimTracker()
    state = AppStateSnapshot()
    ink = _DemoInk()
    mouse = _Mouse()
    bg = _background(width, height)
    lasso: List[Tuple[float, float]] = []
    dwell_anchor: Optional[Tuple[Tuple[float, float], float]] = None
    last_t = time.monotonic()
    fps = 0.0

    cv2.namedWindow(WINDOW)
    cv2.setMouseCallback(WINDOW, mouse.on_event)
    print(__doc__)

    while True:
        now = time.monotonic()
        fps = 0.9 * fps + 0.1 / max(now - last_t, 1e-3) if fps else 1.0 / max(now - last_t, 1e-3)
        last_t = now
        pinch = mouse.pinch_state()
        action = toolbar.update(mouse.xy, pinch, now)
        if action is not None:
            if action.action_type is UIActionType.CAPTURE_SAVE:
                capture.request(now)
            _apply_ink(ink, action)
            state = apply_action(state, action)
            value = getattr(action.value, "name", action.value)
            print(f"[{now:9.2f}] {action.action_type.name}" + (f"({value})" if value is not None else ""))

        measured, predicted, cursor, status = tracker.step(mouse.xy, now, state.tracker_mode)

        # Hold-to-Snap dwell (Dev 1 computes this in the real pipeline): time spent
        # pressed with the mouse within 6 px of where it settled.
        dwell = 0.0
        if mouse.down and mouse.xy is not None:
            if dwell_anchor is None or math.dist(dwell_anchor[0], mouse.xy) > 6.0:
                dwell_anchor = (mouse.xy, now)
            dwell = now - dwell_anchor[1]
        else:
            dwell_anchor = None

        # Ink and lasso follow the mouse itself: a mouse can teleport, and the fake
        # tracker's outlier gate would otherwise start strokes at a stale position.
        pen = mouse.xy

        # Lasso stand-in for SceneManager: drag a loop -> SelectionBox.
        over_toolbar = toolbar.is_cursor_over_toolbar
        if state.active_tool is ToolType.LASSO and pen is not None and not over_toolbar:
            box = state.selection_box
            if pinch is PinchState.PINCH_START:
                hit = box.hit_test(pen) if box is not None else ResizeHandle.NONE
                if hit is ResizeHandle.DELETE:
                    state = replace(state, selection_box=None)
                elif hit is ResizeHandle.NONE:
                    state = replace(state, selection_box=None)
                    lasso = [pen]
            elif pinch is PinchState.PINCHING and lasso:
                lasso.append(pen)
            elif pinch is PinchState.PINCH_STOP and lasso:
                xs, ys = [p[0] for p in lasso], [p[1] for p in lasso]
                if len(lasso) > 3 and max(xs) - min(xs) > 10 and max(ys) - min(ys) > 10:
                    state = replace(state, selection_box=SelectionBox(["demo"], min(xs), min(ys), max(xs), max(ys)))
                lasso = []
        elif state.active_tool is not ToolType.LASSO:
            lasso = []

        # Demo-only ink (stand-in for SceneManager): pen draws, eraser removes strokes.
        if pen is None or pinch in (PinchState.PINCH_STOP, PinchState.HOVER):
            ink.end()
        elif state.active_tool is ToolType.PEN:
            if pinch is PinchState.PINCH_START and not over_toolbar:
                ink.begin(pen, PALETTE[state.active_color_name], state.brush_size)
            elif pinch is PinchState.PINCHING and ink.drawing:
                ink.extend(pen)
        elif state.active_tool is ToolType.ERASER and not over_toolbar:
            ink.erase_at(pen, state.eraser_size / 2)
        drawing_bgra = ink.render_bgra(width, height)

        if capture.poll(now):
            capture.capture(bg, drawing_bgra, None, now)

        state = replace(
            state,
            lasso_points=list(lasso),
            can_undo=ink.can_undo,
            can_redo=ink.can_redo,
            countdown_remaining_sec=capture.countdown_remaining(now),
            toast_message=capture.toast_message(now),
        )
        tracking = HandTrackingFrame(
            timestamp=now,
            pose=None,
            pinch_state=pinch,
            cursor_xy=cursor,
            pinch_progress=1.0 if mouse.down else 0.0,
            is_eraser_gesture=False,
            tracking_status=status,
            tracker_mode=state.tracker_mode,
            predicted_cursor_xy=predicted,
            measured_cursor_xy=measured,
            dwell_duration_sec=dwell,
        )

        frame = alpha_over(bg, drawing_bgra)
        toolbar.draw(frame, state)
        hud.draw(frame, tracking, state, fps=fps, flash_alpha=capture.flash_alpha(now),
                 top_inset=toolbar.toolbar_rect[3])
        cv2.imshow(WINDOW, frame)

        key = cv2.waitKey(16) & 0xFF
        if key in (27, ord("q"), ord("Q")):
            break
        if key in _SIZES:
            width, height = _SIZES[key]
            bg = _background(width, height)
            state = replace(state, selection_box=None)
        elif key in (ord("d"), ord("D")):
            state = apply_action(state, UIAction(UIActionType.TOGGLE_DEBUG_OVERLAY))
        elif key in (ord("m"), ord("M")):
            state = apply_action(state, UIAction(UIActionType.CYCLE_TRACKER_MODE))
        elif key in (ord("h"), ord("H")):
            hud.toggle_help()
        elif key in (ord("k"), ord("K")):
            hud.toggle_skeleton()
        elif key in (ord("l"), ord("L")):
            state = apply_action(state, UIAction(UIActionType.SET_TOOL, ToolType.LASSO))
        elif key in (ord("s"), ord("S")):
            capture.request(now)
        elif key in _KEY_ACTIONS:
            action = _KEY_ACTIONS[key]
            _apply_ink(ink, action)
            state = apply_action(state, action)
        if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
