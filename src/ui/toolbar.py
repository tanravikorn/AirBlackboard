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

# Theme (BGR) - dark glass dock with a single indigo accent (kept in sync with hud.py).
_ACCENT = (241, 102, 99)          # indigo-500
_ACCENT_SOFT = (252, 180, 165)    # indigo-300, text on tinted chips
_SUCCESS = (94, 197, 34)          # green-500
_SUCCESS_SOFT = (172, 239, 134)   # green-300
_DANGER_SOFT = (133, 113, 251)    # rose-400
_DOCK_BG = (24, 19, 17)
_DOCK_ALPHA = 0.78
_DOCK_BORDER = (72, 64, 60)
_SHADE_ALPHA = 0.38               # top-of-frame shade behind the dock
_TEXT = (240, 238, 236)
_TEXT_DISABLED = (100, 96, 94)
_HOVER_FILL = (255, 255, 255)
_HOVER_ALPHA = 0.10
_TINT_ALPHA = 0.26
_DIVIDER = (78, 70, 66)
_SWATCH_RING = (255, 255, 255)
_SWATCH_EDGE = (60, 54, 50)
_SWATCH_EDGE_LIGHT = (150, 144, 140)
_HINT_TEXT = (170, 162, 156)          # shortcut hint under labels
_HINT_TEXT_ON_ACCENT = (250, 218, 210)
_HINT_SCALE = 0.8                     # hint font scale relative to the label
_MIN_HINT_BTN_H = 34                  # px; below this buttons are too short for a hint line  # outline for dark inks (black) on the dark dock


@dataclass
class ToolbarButton:
    """
    One toolbar button. `rect` is in pixels; `label` is empty for color swatches.
    `hint` is the keyboard shortcut shown small under the label / swatch.
    """

    key: str
    label: str
    action: UIAction
    rect: Rect = (0, 0, 0, 0)
    swatch_bgr: Optional[Tuple[int, int, int]] = None
    hint: str = ""

    def contains(self, pt: Tuple[float, float]) -> bool:
        x1, y1, x2, y2 = self.rect
        return x1 <= pt[0] < x2 and y1 <= pt[1] < y2


def _build_groups() -> List[List[ToolbarButton]]:
    """Buttons in display order, split into visual groups."""
    colors = [
        ToolbarButton(f"color_{name}", "", UIAction(UIActionType.SET_COLOR, name),
                      swatch_bgr=PALETTE[name], hint=str(i + 1))
        for i, name in enumerate(COLOR_ORDER)
    ]
    tools = [
        ToolbarButton("tool_pen", "Pen", UIAction(UIActionType.SET_TOOL, ToolType.PEN), hint="P"),
        ToolbarButton("tool_eraser", "Eraser", UIAction(UIActionType.SET_TOOL, ToolType.ERASER), hint="E"),
        ToolbarButton("tool_lasso", "Lasso", UIAction(UIActionType.SET_TOOL, ToolType.LASSO), hint="L"),
    ]
    size = [
        ToolbarButton("brush_dec", "-", UIAction(UIActionType.BRUSH_DEC)),
        ToolbarButton("brush_inc", "+", UIAction(UIActionType.BRUSH_INC)),
    ]
    toggles = [
        ToolbarButton("toggle_shape", "Shape", UIAction(UIActionType.TOGGLE_AUTO_SHAPE), hint="A"),
        ToolbarButton("toggle_emoji", "Emoji", UIAction(UIActionType.TOGGLE_FACE_EMOJI), hint="F"),
    ]
    actions = [
        ToolbarButton("undo", "Undo", UIAction(UIActionType.UNDO), hint="Z"),
        ToolbarButton("redo", "Redo", UIAction(UIActionType.REDO), hint="Y"),
        ToolbarButton("clear", "Clear", UIAction(UIActionType.CLEAR), hint="C"),
        ToolbarButton("save", "Save", UIAction(UIActionType.CAPTURE_SAVE), hint="S"),
        ToolbarButton("mode", "Mode", UIAction(UIActionType.TOGGLE_CANVAS_MODE), hint="T"),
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
            btn_h=round(fs * 92),  # tall enough for the label + shortcut hint line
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
        self._mouse_key: Optional[str] = None  # button under the mouse pointer (desktop input)
        self._hover_start = 0.0
        self._latched_key: Optional[str] = None
        self._cooldown_until = float("-inf")
        self._last_time = 0.0
        self._over_toolbar = False
        self._disabled: set = set()
        self._shade: Optional[np.ndarray] = None  # cached top-shade weights per band height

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

    # ------------------------------------------------------------------
    # Mouse (desktop input)
    # ------------------------------------------------------------------

    def mouse_move(self, pt: Optional[Tuple[float, float]]) -> None:
        """Track the mouse pointer (px) for hover highlighting; None when it leaves the window."""
        btn = self.hit_test(pt) if pt is not None else None
        self._mouse_key = btn.key if btn is not None and btn.key not in self._disabled else None

    def click(self, pt: Tuple[float, float]) -> Optional[UIAction]:
        """
        Mouse click at `pt` (px). Returns the button's `UIAction` immediately, or None
        when nothing (or a disabled Undo/Redo) is under the pointer. Clicks are
        deliberate, so the hand dwell/cooldown logic does not apply.
        """
        btn = self.hit_test(pt)
        if btn is None or btn.key in self._disabled:
            return None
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
        if y2 <= y1 or x2 <= x1:
            return frame_bgr
        self._draw_shade(frame_bgr[y1:y2, x1:x2])

        # One floating glass dock around all buttons (spans both rows when wrapped).
        radius = self._corner_radius()
        pad = max(4, radius // 2)
        rows = self._row_extents()
        dock = (max(min(r[0] for r in rows) - pad, x1), max(min(r[1] for r in rows) - pad, y1),
                min(max(r[2] for r in rows) + pad, x2), min(max(r[3] for r in rows) + pad, y2 - 1))
        # (bottom kept 1 px inside the band so the AA border never bleeds below it)
        _blend_rounded(frame_bgr, dock, radius + pad, _DOCK_BG, _DOCK_ALPHA)
        _rounded_rect(frame_bgr, (dock[0], dock[1], dock[2] - 1, dock[3] - 1), radius + pad, _DOCK_BORDER, 1)

        self._draw_dividers(frame_bgr)
        progress = self.hover_progress
        for btn in self.buttons:
            self._draw_button(frame_bgr, btn, state)
            if progress > 0.0 and btn.key == self._hover_key:
                self._draw_progress(frame_bgr, btn.rect, progress)
        return frame_bgr

    # --------------------------------------------------------- render helpers
    def _corner_radius(self) -> int:
        h = max(b.rect[3] - b.rect[1] for b in self.buttons)
        return max(4, int(h * 0.28))

    def _row_extents(self) -> List[Rect]:
        rows: Dict[int, List[ToolbarButton]] = {}
        for b in self.buttons:
            rows.setdefault(b.rect[1], []).append(b)
        return [
            (min(b.rect[0] for b in bs), min(b.rect[1] for b in bs),
             max(b.rect[2] for b in bs), max(b.rect[3] for b in bs))
            for _, bs in sorted(rows.items())
        ]

    def _draw_shade(self, band: np.ndarray) -> None:
        """Soft dark gradient (strong at the top edge) so the dock reads on any camera feed."""
        if self._shade is None or self._shade.shape != band.shape:
            ramp = np.linspace(1.0, 0.0, band.shape[0], dtype=np.float32) ** 1.6 * _SHADE_ALPHA
            scale = np.round(255.0 * (1.0 - ramp)).astype(np.uint8)[:, None, None]
            self._shade = np.ascontiguousarray(np.broadcast_to(scale, band.shape))
        band[:] = cv2.multiply(band, self._shade, scale=1.0 / 255.0)

    def _draw_dividers(self, frame: np.ndarray) -> None:
        """Hairlines between button groups on the same row."""
        for prev, nxt in zip(self._groups[:-1], self._groups[1:]):
            a, b = prev[-1].rect, nxt[0].rect
            if a[1] != b[1]:
                continue  # groups wrapped onto different rows
            x = (a[2] + b[0]) // 2
            inset = (a[3] - a[1]) // 4
            cv2.line(frame, (x, a[1] + inset), (x, a[3] - 1 - inset), _DIVIDER, 1, cv2.LINE_AA)

    def _draw_button(self, frame: np.ndarray, btn: ToolbarButton, state: AppStateSnapshot) -> None:
        x1, y1, x2, y2 = btn.rect
        radius = self._corner_radius()
        inner = (x1, y1, x2 - 1, y2 - 1)
        hovered = btn.key in (self._hover_key, self._mouse_key) and btn.key not in self._disabled

        if btn.swatch_bgr is not None:
            self._draw_swatch(frame, btn, state, hovered)
            return
        active = False

        text = _TEXT
        if btn.key in self._disabled:
            text = _TEXT_DISABLED
        elif self._is_active(btn, state):
            _rounded_rect(frame, inner, radius, _ACCENT, -1)
            active = True
        elif (btn.key == "toggle_shape" and state.auto_shape_enabled) or (
            btn.key == "toggle_emoji" and state.face_emoji_enabled
        ):
            _blend_rounded(frame, (x1, y1, x2, y2), radius, _ACCENT, _TINT_ALPHA + (0.1 if hovered else 0.0))
            text = _ACCENT_SOFT
        elif btn.key == "save":
            _blend_rounded(frame, (x1, y1, x2, y2), radius, _SUCCESS, _TINT_ALPHA + (0.1 if hovered else 0.0))
            text = _SUCCESS_SOFT
        else:
            if btn.key == "clear":
                text = _DANGER_SOFT
            if hovered:
                _blend_rounded(frame, (x1, y1, x2, y2), radius, _HOVER_FILL, _HOVER_ALPHA)

        (tw, th), _ = cv2.getTextSize(btn.label, FONT, self.font_scale, FONT_THICKNESS)
        tx = x1 + (x2 - x1 - tw) // 2
        hint = btn.hint if self.show_hints else ""
        if not hint:
            ty = y1 + (y2 - y1 + th) // 2
        else:
            hs, hh, gap = self._hint_metrics()
            ty = y1 + (y2 - y1 - (th + gap + hh)) // 2 + th  # label + hint centred as one block
            hw = cv2.getTextSize(hint, FONT, hs, FONT_THICKNESS)[0][0]
            if btn.key in self._disabled:
                hint_color = _TEXT_DISABLED
            else:
                hint_color = _HINT_TEXT_ON_ACCENT if active else _HINT_TEXT
            cv2.putText(frame, hint, (x1 + (x2 - x1 - hw) // 2, ty + gap + hh), FONT, hs, hint_color,
                        FONT_THICKNESS, cv2.LINE_AA)
        cv2.putText(frame, btn.label, (tx, ty), FONT, self.font_scale, text,
                    FONT_THICKNESS, cv2.LINE_AA)

    @property
    def show_hints(self) -> bool:
        """Shortcut hints are drawn only when buttons are tall enough to fit them."""
        return min(b.rect[3] - b.rect[1] for b in self.buttons) >= _MIN_HINT_BTN_H

    def _hint_metrics(self) -> Tuple[float, int, int]:
        """(font scale, text height px, gap px above the hint) for shortcut hints."""
        hs = self.font_scale * _HINT_SCALE
        hh = cv2.getTextSize("8", FONT, hs, FONT_THICKNESS)[0][1]
        return hs, hh, max(4, int(round(self.font_scale * 12)))

    def _draw_swatch(self, frame: np.ndarray, btn: ToolbarButton, state: AppStateSnapshot, hovered: bool) -> None:
        x1, y1, x2, y2 = btn.rect
        hint_space = 0
        if btn.hint and self.show_hints:
            hs, hh, gap = self._hint_metrics()
            hint_space = hh + gap
            hw = cv2.getTextSize(btn.hint, FONT, hs, FONT_THICKNESS)[0][0]
            cv2.putText(frame, btn.hint, (x1 + (x2 - x1 - hw) // 2, y2 - 1 - max(2, gap // 2)), FONT, hs,
                        _HINT_TEXT, FONT_THICKNESS, cv2.LINE_AA)
        c = ((x1 + x2 - 1) // 2, (y1 + y2 - 1 - hint_space) // 2)
        half = min(x2 - x1, y2 - y1 - hint_space) // 2
        r = max(int(half * 0.62), 4)
        active = btn.action.value == state.active_color_name
        if active:
            cv2.circle(frame, c, min(r + 5, half - 1), _SWATCH_RING, 2, cv2.LINE_AA)
        elif hovered:
            cv2.circle(frame, c, min(r + 5, half - 1), _DIVIDER, 2, cv2.LINE_AA)
        cv2.circle(frame, c, r, btn.swatch_bgr, -1, cv2.LINE_AA)
        dark = sum(btn.swatch_bgr) < 150
        cv2.circle(frame, c, r, _SWATCH_EDGE_LIGHT if dark else _SWATCH_EDGE, 1, cv2.LINE_AA)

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
        """Dwell progress: a rounded accent underline growing from the left."""
        x1, y1, x2, y2 = rect
        inset = max(4, (x2 - x1) // 8)
        bar_h = max(3, (y2 - y1) // 12)
        bx1, bx2 = x1 + inset, x2 - 1 - inset
        by = y2 - 1 - bar_h - max(1, (y2 - y1) // 20)
        fill_x = bx1 + int(round((bx2 - bx1) * progress))
        if fill_x > bx1:
            _rounded_rect(frame, (bx1, by, max(fill_x, bx1 + bar_h), by + bar_h), bar_h // 2 + 1,
                          _ACCENT_SOFT, -1)


# ---------------------------------------------------------------------------
# Drawing primitives (rounded shapes; AA edges)
# ---------------------------------------------------------------------------

def _rounded_rect(img: np.ndarray, rect: Rect, radius: int, color, thickness: int = -1) -> None:
    """Rounded rectangle with inclusive corners `rect=(x1, y1, x2, y2)`; thickness -1 fills."""
    x1, y1, x2, y2 = (int(v) for v in rect)
    r = int(max(0, min(radius, (x2 - x1) // 2, (y2 - y1) // 2)))
    if x2 <= x1 or y2 <= y1:
        return
    corners = ((x1 + r, y1 + r, 180.0), (x2 - r, y1 + r, 270.0), (x2 - r, y2 - r, 0.0), (x1 + r, y2 - r, 90.0))
    if thickness < 0:
        cv2.rectangle(img, (x1 + r, y1), (x2 - r, y2), color, -1)
        cv2.rectangle(img, (x1, y1 + r), (x2, y2 - r), color, -1)
        if r > 0:
            for cx, cy, _ in corners:
                cv2.circle(img, (cx, cy), r, color, -1, cv2.LINE_AA)
        return
    cv2.line(img, (x1 + r, y1), (x2 - r, y1), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x1 + r, y2), (x2 - r, y2), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x1, y1 + r), (x1, y2 - r), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x2, y1 + r), (x2, y2 - r), color, thickness, cv2.LINE_AA)
    if r > 0:
        for cx, cy, start in corners:
            cv2.ellipse(img, (cx, cy), (r, r), start, 0.0, 90.0, color, thickness, cv2.LINE_AA)


def _blend_rounded(frame: np.ndarray, rect: Rect, radius: int, color, alpha: float) -> None:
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