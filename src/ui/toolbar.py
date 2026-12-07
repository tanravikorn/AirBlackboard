"""
toolbar.py - [T17] Touchless Air-Toolbar v2 (Dev 4).

Communicates strictly through `src.contracts`: it reads an `AppStateSnapshot`
to render and emits `UIAction`s; it never touches SceneManager, tracking, or
legacy modules. `run.py` applies the emitted actions.

Interaction (all times in seconds, from the caller's `timestamp`):
- Hover dwell: keep the cursor still on a button for `dwell_sec` (~0.7 s) while
  NOT pinching. Dwell is ignored while pinching so dragging a stroke into the
  toolbar cannot trigger buttons.
- Pinch-tap: `PinchState.PINCH_START` on a button fires instantly.
- A global `cooldown_sec` (~0.35 s) debounce applies after any fire.
- After a button fires, dwell on it is latched until the cursor leaves it, so
  hovering never double-fires; deliberate repeated pinch-taps still work.
- Undo/Redo drawn as disabled (from the last `draw()` state) never fire.

Typical wiring in run.py ([T19]):

    action = toolbar.update(frame.cursor_xy, frame.pinch_state, now)
    if action is not None:
        apply(action)
    drawing_allowed = not toolbar.is_cursor_over_toolbar
    ...
    toolbar.draw(display_bgr, state_snapshot)
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from src.contracts import (
    COLOR_ORDER,
    PALETTE,
    AppStateSnapshot,
    PinchState,
    ToolType,
    UIAction,
    UIActionType,
)

Rect = Tuple[int, int, int, int]  # (x1, y1, x2, y2) px, x2/y2 exclusive

FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_THICKNESS = 1
DEFAULT_DWELL_SEC = 0.7
DEFAULT_COOLDOWN_SEC = 0.35
_TIME_EPS = 1e-6

# Font scales tried from largest to smallest when fitting the layout. Below
# _MIN_ONE_ROW_FONT_SCALE buttons get too small to hit by hand, so the toolbar
# wraps into two rows instead of shrinking further.
_MAX_FONT_SCALE = 0.5
_MIN_ONE_ROW_FONT_SCALE = 0.4
_MIN_FONT_SCALE = 0.3
_FONT_STEP = 0.02
_MAX_BAND_FRACTION = 0.22  # toolbar may use at most this share of frame height

# Palette (BGR)
_BAND_BG = (22, 22, 26)
_BAND_ALPHA = 0.6
_BTN_BG = (48, 48, 56)
_BTN_BORDER = (100, 100, 112)
_BTN_TEXT = (230, 230, 230)
_ACTIVE_BG = (78, 78, 90)
_ACTIVE_BORDER = (0, 255, 255)
_TOGGLE_ON_BG = (60, 140, 60)
_TOGGLE_ON_TEXT = (255, 255, 255)
_DISABLED_BG = (30, 30, 34)
_DISABLED_TEXT = (85, 85, 90)
_DISABLED_BORDER = (55, 55, 60)
_CLEAR_BG = (52, 52, 120)
_SAVE_BG = (40, 110, 150)
_PROGRESS = (0, 255, 200)


@dataclass
class ToolbarButton:
    """One toolbar button. `rect` is in pixels; `label` is empty for color swatches."""

    key: str
    label: str
    action: UIAction
    rect: Rect = (0, 0, 0, 0)
    swatch_bgr: Optional[Tuple[int, int, int]] = None

    def contains(self, pt: Tuple[float, float]) -> bool:
        x1, y1, x2, y2 = self.rect
        return x1 <= pt[0] < x2 and y1 <= pt[1] < y2


def _build_groups() -> List[List[ToolbarButton]]:
    """Buttons in display order, split into visual groups."""
    colors = [
        ToolbarButton(f"color_{name}", "", UIAction(UIActionType.SET_COLOR, name),
                      swatch_bgr=PALETTE[name])
        for name in COLOR_ORDER
    ]
    tools = [
        ToolbarButton("tool_pen", "Pen", UIAction(UIActionType.SET_TOOL, ToolType.PEN)),
        ToolbarButton("tool_eraser", "Eraser", UIAction(UIActionType.SET_TOOL, ToolType.ERASER)),
        ToolbarButton("tool_lasso", "Lasso", UIAction(UIActionType.SET_TOOL, ToolType.LASSO)),
    ]
    size = [
        ToolbarButton("brush_dec", "-", UIAction(UIActionType.BRUSH_DEC)),
        ToolbarButton("brush_inc", "+", UIAction(UIActionType.BRUSH_INC)),
    ]
    toggles = [
        ToolbarButton("toggle_shape", "Shape", UIAction(UIActionType.TOGGLE_AUTO_SHAPE)),
        ToolbarButton("toggle_emoji", "Emoji", UIAction(UIActionType.TOGGLE_FACE_EMOJI)),
    ]
    actions = [
        ToolbarButton("undo", "Undo", UIAction(UIActionType.UNDO)),
        ToolbarButton("redo", "Redo", UIAction(UIActionType.REDO)),
        ToolbarButton("clear", "Clear", UIAction(UIActionType.CLEAR)),
        ToolbarButton("save", "Save", UIAction(UIActionType.CAPTURE_SAVE)),
        ToolbarButton("mode", "Mode", UIAction(UIActionType.TOGGLE_CANVAS_MODE)),
    ]
    return [colors, tools, size, toggles, actions]


@dataclass
class _Metrics:
    """Pixel sizes derived from a font scale."""

    font_scale: float
    btn_h: int
    pad: int
    gap: int
    group_gap: int
    margin: int

    @classmethod
    def for_scale(cls, fs: float) -> "_Metrics":
        gap = max(3, round(fs * 10))
        return cls(
            font_scale=fs,
            btn_h=round(fs * 80),
            pad=max(5, round(fs * 18)),
            gap=gap,
            group_gap=gap * 3,
            margin=max(6, round(fs * 24)),
        )

    def button_width(self, btn: ToolbarButton) -> int:
        if not btn.label:
            return self.btn_h
        (tw, _), _ = cv2.getTextSize(btn.label, FONT, self.font_scale, FONT_THICKNESS)
        return max(self.btn_h, tw + 2 * self.pad)

    def band_height(self, n_rows: int) -> int:
        """Total toolbar band height in px for `n_rows` rows of buttons."""
        return self.margin + n_rows * self.btn_h + (n_rows - 1) * self.gap + self.margin // 2

    def row_width(self, groups: Sequence[Sequence[ToolbarButton]]) -> int:
        total = 0
        for gi, group in enumerate(groups):
            if gi:
                total += self.group_gap
            total += sum(self.button_width(b) for b in group)
            total += self.gap * (len(group) - 1)
        return total


class AirToolbar:
    """
    Touchless top-bar toolbar that maps cursor + pinch input to `UIAction`s.

    Args:
        width: Frame width in pixels.
        height: Frame height in pixels.
        dwell_sec: Hover time (s) needed to activate a button.
        cooldown_sec: Debounce (s) after any activation.
    """

    def __init__(
        self,
        width: int = 1280,
        height: int = 720,
        dwell_sec: float = DEFAULT_DWELL_SEC,
        cooldown_sec: float = DEFAULT_COOLDOWN_SEC,
    ) -> None:
        if dwell_sec <= 0:
            raise ValueError(f"dwell_sec must be > 0, got {dwell_sec}")
        self.dwell_sec = float(dwell_sec)
        self.cooldown_sec = float(cooldown_sec)

        self._groups = _build_groups()
        self.buttons: List[ToolbarButton] = [b for g in self._groups for b in g]
        self._by_key: Dict[str, ToolbarButton] = {b.key: b for b in self.buttons}

        self.width = 0
        self.height = 0
        self.font_scale = _MAX_FONT_SCALE
        self.toolbar_rect: Rect = (0, 0, 0, 0)

        self._hover_key: Optional[str] = None
        self._hover_start = 0.0
        self._latched_key: Optional[str] = None
        self._cooldown_until = float("-inf")
        self._last_time = 0.0
        self._over_toolbar = False
        self._disabled: set = set()

        self.resize(width, height)

    # ------------------------------------------------------------------
    # Layout
    # ------------------------------------------------------------------

    def resize(self, width: int, height: int) -> None:
        """Re-layout for a new frame size (px). Keeps interaction state."""
        self.width, self.height = int(width), int(height)

        scales = []
        fs = _MAX_FONT_SCALE
        while fs >= _MIN_FONT_SCALE - 1e-9:
            scales.append(round(fs, 2))
            fs -= _FONT_STEP

        # Prefer one row at the largest font that fits; otherwise wrap into two
        # rows (colors + tools / size + toggles + actions).
        one_row = [self._groups]
        two_rows = [self._groups[:2], self._groups[2:]]
        for rows, min_fs in ((one_row, _MIN_ONE_ROW_FONT_SCALE), (two_rows, _MIN_FONT_SCALE)):
            for fs in scales:
                if fs < min_fs - 1e-9:
                    break
                m = _Metrics.for_scale(fs)
                fits_width = max(m.row_width(r) for r in rows) <= self.width - 2 * m.margin
                fits_height = m.band_height(len(rows)) <= _MAX_BAND_FRACTION * self.height
                if fits_width and fits_height:
                    self._apply_layout(rows, m)
                    return
        # Extremely narrow frame: best effort with the smallest two-row layout.
        self._apply_layout(two_rows, _Metrics.for_scale(scales[-1]))

    def _apply_layout(self, rows: Sequence[Sequence[Sequence[ToolbarButton]]], m: _Metrics) -> None:
        self.font_scale = m.font_scale
        y = m.margin
        for groups in rows:
            x = max(m.margin, (self.width - m.row_width(groups)) // 2)
            for gi, group in enumerate(groups):
                if gi:
                    x += m.group_gap
                for bi, btn in enumerate(group):
                    if bi:
                        x += m.gap
                    w = m.button_width(btn)
                    btn.rect = (x, y, x + w, y + m.btn_h)
                    x += w
            y += m.btn_h + m.gap
        band_bottom = m.band_height(len(rows))
        self.toolbar_rect = (0, 0, self.width, min(band_bottom, self.height))

    def button(self, key: str) -> ToolbarButton:
        """Look up a button by key, e.g. `"save"` or `"color_cyan"`."""
        return self._by_key[key]

    def hit_test(self, pt: Tuple[float, float]) -> Optional[ToolbarButton]:
        """Return the button under `pt` (px), or None."""
        for btn in self.buttons:
            if btn.contains(pt):
                return btn
        return None

    # ------------------------------------------------------------------
    # Interaction
    # ------------------------------------------------------------------

    @property
    def is_cursor_over_toolbar(self) -> bool:
        """True if the last `update()` cursor was inside the toolbar band (suppress drawing)."""
        return self._over_toolbar

    @property
    def hover_progress(self) -> float:
        """Dwell progress of the hovered button in [0.0, 1.0] (0.0 if none or latched)."""
        if self._hover_key is None or self._hover_key == self._latched_key:
            return 0.0
        return min(1.0, max(0.0, (self._last_time - self._hover_start) / self.dwell_sec))

    def update(
        self,
        cursor_xy: Optional[Tuple[float, float]],
        pinch_state: PinchState,
        timestamp: float,
    ) -> Optional[UIAction]:
        """
        Advance the interaction state with this frame's cursor (px), pinch state
        and timestamp (s). Returns a new `UIAction` when a button fires, else None.
        """
        self._last_time = timestamp

        if cursor_xy is None:
            self._over_toolbar = False
            self._reset_hover()
            return None

        x1, y1, x2, y2 = self.toolbar_rect
        self._over_toolbar = x1 <= cursor_xy[0] < x2 and y1 <= cursor_xy[1] < y2

        btn = self.hit_test(cursor_xy)
        if btn is None or btn.key in self._disabled:
            self._reset_hover()
            return None

        if btn.key != self._hover_key:
            self._hover_key = btn.key
            self._hover_start = timestamp
            self._latched_key = None

        pinching = pinch_state in (PinchState.PINCH_START, PinchState.PINCHING)
        if pinching:
            self._hover_start = timestamp  # dwell only counts while hovering

        if timestamp + _TIME_EPS < self._cooldown_until:
            return None

        if pinch_state == PinchState.PINCH_START:
            return self._fire(btn, timestamp)

        dwelled = timestamp - self._hover_start + _TIME_EPS >= self.dwell_sec
        if not pinching and btn.key != self._latched_key and dwelled:
            return self._fire(btn, timestamp)
        return None

    def _fire(self, btn: ToolbarButton, timestamp: float) -> UIAction:
        self._latched_key = btn.key
        self._hover_start = timestamp
        self._cooldown_until = timestamp + self.cooldown_sec
        return replace(btn.action)

    def _reset_hover(self) -> None:
        self._hover_key = None
        self._latched_key = None

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------

    def draw(self, frame_bgr: np.ndarray, state: AppStateSnapshot) -> np.ndarray:
        """
        Draw the toolbar in place onto the display frame and return it.

        Only pixels inside `toolbar_rect` are modified. Relayouts automatically
        if the frame size changed. Also records which buttons are disabled
        (Undo/Redo) so `update()` ignores them.
        """
        h, w = frame_bgr.shape[:2]
        if (w, h) != (self.width, self.height):
            self.resize(w, h)

        self._disabled = set()
        if not state.can_undo:
            self._disabled.add("undo")
        if not state.can_redo:
            self._disabled.add("redo")

        x1, y1, x2, y2 = self.toolbar_rect
        band = frame_bgr[y1:y2, x1:x2]
        overlay = np.empty_like(band)
        overlay[:] = _BAND_BG
        cv2.addWeighted(overlay, _BAND_ALPHA, band, 1.0 - _BAND_ALPHA, 0.0, dst=band)

        progress = self.hover_progress
        for btn in self.buttons:
            self._draw_button(frame_bgr, btn, state)
            if progress > 0.0 and btn.key == self._hover_key:
                self._draw_progress(frame_bgr, btn.rect, progress)
        return frame_bgr

    def _draw_button(self, frame: np.ndarray, btn: ToolbarButton, state: AppStateSnapshot) -> None:
        x1, y1, x2, y2 = btn.rect
        p1, p2 = (x1, y1), (x2 - 1, y2 - 1)
        bg, border, text, thick = _BTN_BG, _BTN_BORDER, _BTN_TEXT, 1

        if btn.key in self._disabled:
            bg, border, text = _DISABLED_BG, _DISABLED_BORDER, _DISABLED_TEXT
        elif self._is_active(btn, state):
            bg, border, thick = _ACTIVE_BG, _ACTIVE_BORDER, 2
        elif btn.key == "toggle_shape" and state.auto_shape_enabled:
            bg, text = _TOGGLE_ON_BG, _TOGGLE_ON_TEXT
        elif btn.key == "toggle_emoji" and state.face_emoji_enabled:
            bg, text = _TOGGLE_ON_BG, _TOGGLE_ON_TEXT
        elif btn.key == "clear":
            bg = _CLEAR_BG
        elif btn.key == "save":
            bg = _SAVE_BG

        cv2.rectangle(frame, p1, p2, bg, -1)

        if btn.swatch_bgr is not None:
            inset = max(3, (y2 - y1) // 6)
            cv2.rectangle(frame, (x1 + inset, y1 + inset), (x2 - 1 - inset, y2 - 1 - inset),
                          btn.swatch_bgr, -1)
        else:
            (tw, th), _ = cv2.getTextSize(btn.label, FONT, self.font_scale, FONT_THICKNESS)
            tx = x1 + (x2 - x1 - tw) // 2
            ty = y1 + (y2 - y1 + th) // 2
            cv2.putText(frame, btn.label, (tx, ty), FONT, self.font_scale, text,
                        FONT_THICKNESS, cv2.LINE_AA)

        # Inset border so thick outlines never spill outside the button rect.
        off = thick // 2
        cv2.rectangle(frame, (x1 + off, y1 + off), (x2 - 1 - off, y2 - 1 - off), border, thick)

    @staticmethod
    def _is_active(btn: ToolbarButton, state: AppStateSnapshot) -> bool:
        action = btn.action
        if action.action_type == UIActionType.SET_TOOL:
            return action.value == state.active_tool
        if action.action_type == UIActionType.SET_COLOR:
            return action.value == state.active_color_name
        return False

    @staticmethod
    def _draw_progress(frame: np.ndarray, rect: Rect, progress: float) -> None:
        x1, y1, x2, y2 = rect
        bar_h = max(3, (y2 - y1) // 10)
        fill_x = x1 + int(round((x2 - x1) * progress))
        if fill_x > x1:
            cv2.rectangle(frame, (x1, y2 - bar_h), (fill_x - 1, y2 - 1), _PROGRESS, -1)
