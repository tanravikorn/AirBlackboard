"""
demo.py - [T17] No-webcam mouse sandbox for the Air-Toolbar v2 (Dev 4).

Run:  python -m src.ui.demo [--width 1280 --height 720]

Mouse stands in for the tracked hand:
- Move            -> hover (hold still ~0.7 s on a button to dwell-activate)
- Left press      -> PINCH_START (instant tap), hold -> PINCHING, release -> PINCH_STOP
- Window resize keys: 1 = 1280x720, 2 = 960x540, 3 = 640x360
- Q / Esc         -> quit

Emitted UIActions are printed and applied to a local AppStateSnapshot so the
toolbar's highlight / toggle / disabled states can be checked by eye.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import time
from typing import Optional, Tuple

import cv2
import numpy as np

from src.contracts import (
    COLOR_ORDER,
    PALETTE,
    AppStateSnapshot,
    CanvasMode,
    PinchState,
    UIAction,
    UIActionType,
)
from src.ui.toolbar import AirToolbar

WINDOW = "AirToolbar v2 sandbox"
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
        return replace(state, can_undo=False, can_redo=False)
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


def _background(width: int, height: int) -> np.ndarray:
    yy, xx = np.mgrid[0:height, 0:width]
    return np.dstack([xx * 120 // width + 40, yy * 120 // height + 60,
                      np.full_like(xx, 90)]).astype(np.uint8)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    args = parser.parse_args()

    width, height = args.width, args.height
    toolbar = AirToolbar(width, height)
    state = AppStateSnapshot(can_undo=True)
    mouse = _Mouse()
    bg = _background(width, height)
    last_msg = "Hover 0.7 s or click a button"

    cv2.namedWindow(WINDOW)
    cv2.setMouseCallback(WINDOW, mouse.on_event)
    print(__doc__)

    while True:
        now = time.monotonic()
        pinch = mouse.pinch_state()
        action = toolbar.update(mouse.xy, pinch, now)
        if action is not None:
            state = apply_action(state, action)
            value = getattr(action.value, "name", action.value)
            last_msg = f"{action.action_type.name}" + (f"({value})" if value is not None else "")
            print(f"[{now:9.2f}] {last_msg}")

        frame = bg.copy()
        toolbar.draw(frame, state)

        if mouse.xy is not None:
            color = (0, 0, 255) if toolbar.is_cursor_over_toolbar else PALETTE[state.active_color_name]
            cv2.circle(frame, (int(mouse.xy[0]), int(mouse.xy[1])), 8, color, 2, cv2.LINE_AA)

        info = (f"last: {last_msg} | tool={state.active_tool.name} color={state.active_color_name} "
                f"brush={state.brush_size} mode={state.canvas_mode.name} "
                f"over_toolbar={toolbar.is_cursor_over_toolbar}")
        cv2.putText(frame, info, (10, height - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imshow(WINDOW, frame)

        key = cv2.waitKey(16) & 0xFF
        if key in (27, ord("q"), ord("Q")):
            break
        if key in _SIZES:
            width, height = _SIZES[key]
            bg = _background(width, height)
        if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
