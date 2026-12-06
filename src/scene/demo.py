"""
demo.py - Camera-free mouse-driven sandbox for Dev 2 (`python -m src.scene.demo`).
"""

from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np

from src.contracts import COLOR_ORDER, CanvasMode, PALETTE, PinchState, ShapeFitResult, ShapeType, ToolType
from src.scene.scene_manager import SceneManager


class SceneDemoApp:
    """Interactive OpenCV mouse sandbox for testing Pen, Partial Eraser, Undo/Redo, and CanvasModes.

    Controls:
        Left-drag: Pinch (`PINCH_START` / `PINCHING` / `PINCH_STOP`)
        `P` / `E` / `L`: Pen / Eraser / Lasso tool
        `1`–`7`: Select palette color
        `S`: Insert sample snapped shape (cycles Triangle / Circle / Rectangle)
        `T`: Cycle `CanvasMode` (`OVERLAY` / `SPLIT` / `FULL_CANVAS`)
        `+` / `-`: Increase / decrease brush and eraser size
        `Z` / `Y` / `C`: Undo / Redo / Clear
        `Q` / `ESC`: Quit

    Attributes:
        width (int): Sandbox frame width in pixels (`px`).
        height (int): Sandbox frame height in pixels (`px`).
        scene (SceneManager): Backing vector scene manager.
        tool (ToolType): Active interaction tool.
        color_name (str): Active color key in `PALETTE`.
        brush_size (int): Pen stroke width in pixels (`px`).
        eraser_radius (float): Eraser hit radius in pixels (`px`).
        canvas_mode (CanvasMode): Active display composition mode.
        cursor_xy (Optional[Tuple[float, float]]): Latest mouse pointer `(x, y)` (`px`).
    """

    def __init__(self, width: int = 1280, height: int = 720) -> None:
        """Initialize the mouse sandbox state and scene manager."""
        self.width: int = int(width)
        self.height: int = int(height)
        self.scene: SceneManager = SceneManager(width=self.width, height=self.height)
        self.tool: ToolType = ToolType.PEN
        self.color_name: str = "cyan"
        self.brush_size: int = 5
        self.eraser_radius: float = 24.0
        self.canvas_mode: CanvasMode = CanvasMode.FULL_CANVAS
        self.cursor_xy: Optional[Tuple[float, float]] = None
        self._dragging: bool = False
        self._sample_shape_idx: int = 0
        self._backdrop: np.ndarray = self._make_backdrop(self.width, self.height)

    @staticmethod
    def _make_backdrop(width: int, height: int) -> np.ndarray:
        """Create a subtle synthetic camera-placeholder gradient for OVERLAY/SPLIT testing."""
        bg = np.full((height, width, 3), (38, 42, 52), dtype=np.uint8)
        cv2.putText(
            bg,
            "SYNTHETIC CAMERA FEED",
            (max(20, width // 2 - 140), height // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (75, 82, 95),
            2,
            cv2.LINE_AA,
        )
        return bg

    def handle_mouse(
        self,
        event: int,
        x: int,
        y: int,
        flags: int = 0,
        param: object = None,
    ) -> None:
        """Translate OpenCV mouse events into Pinch states and drive `SceneManager`."""
        pt = (float(x), float(y))
        self.cursor_xy = pt

        if event == cv2.EVENT_LBUTTONDOWN:
            self._dragging = True
            self._dispatch(pt, PinchState.PINCH_START)
        elif event == cv2.EVENT_MOUSEMOVE and self._dragging:
            self._dispatch(pt, PinchState.PINCHING)
        elif event == cv2.EVENT_LBUTTONUP and self._dragging:
            self._dragging = False
            self._dispatch(pt, PinchState.PINCH_STOP)

    def _dispatch(self, pt: Tuple[float, float], state: PinchState) -> None:
        """Route one pointer sample `(pt, state)` to the active tool handler."""
        if self.tool == ToolType.PEN:
            if state == PinchState.PINCH_START:
                self.scene.start_stroke(pt, PALETTE[self.color_name], self.brush_size)
            elif state == PinchState.PINCHING:
                self.scene.continue_stroke(pt)
            elif state == PinchState.PINCH_STOP:
                self.scene.end_stroke()
            return

        if self.tool == ToolType.ERASER:
            if state == PinchState.PINCH_START:
                self.scene.begin_erase_gesture()
                self.scene.erase_at(pt, self.eraser_radius)
            elif state == PinchState.PINCHING:
                self.scene.erase_at(pt, self.eraser_radius)
            elif state == PinchState.PINCH_STOP:
                self.scene.end_erase_gesture()
            return

        if self.tool == ToolType.LASSO:
            self.scene.handle_lasso(pt, state)

    def handle_key(self, key: int) -> bool:
        """Process a keypress (`cv2.waitKey(1) & 0xFF`); returns `False` to quit."""
        if key in (27, ord("q"), ord("Q")):
            return False
        if key in (ord("p"), ord("P"), ord("e"), ord("E"), ord("l"), ord("L")):
            if self._dragging:
                self._dragging = False
                self.scene.end_stroke()
                self.scene.end_erase_gesture()
            if key in (ord("p"), ord("P")):
                self.tool = ToolType.PEN
                self.scene.clear_selection()
            elif key in (ord("e"), ord("E")):
                self.tool = ToolType.ERASER
                self.scene.clear_selection()
            else:
                self.tool = ToolType.LASSO
        elif key in (ord("z"), ord("Z")):
            self.scene.undo()
        elif key in (ord("y"), ord("Y")):
            self.scene.redo()
        elif key in (ord("c"), ord("C")):
            self.scene.clear()
        elif key in (ord("t"), ord("T")):
            modes = (CanvasMode.OVERLAY, CanvasMode.SPLIT, CanvasMode.FULL_CANVAS)
            self.canvas_mode = modes[(modes.index(self.canvas_mode) + 1) % len(modes)]
        elif key in (ord("+"), ord("=")):
            self.brush_size = min(30, self.brush_size + 2)
            self.eraser_radius = min(80.0, self.eraser_radius + 4.0)
        elif key in (ord("-"), ord("_")):
            self.brush_size = max(1, self.brush_size - 2)
            self.eraser_radius = max(8.0, self.eraser_radius - 4.0)
        elif key in (ord("s"), ord("S")):
            self._insert_sample_shape()
        elif ord("1") <= key <= ord("7"):
            self.color_name = COLOR_ORDER[key - ord("1")]
            if self.tool == ToolType.ERASER:
                self.tool = ToolType.PEN
        return True

    def _insert_sample_shape(self) -> None:
        """Insert a sample snapped geometric primitive near cursor or canvas center."""
        cx, cy = self.cursor_xy or (self.width * 0.5, self.height * 0.5)
        samples = (
            ShapeFitResult(
                ShapeType.TRIANGLE,
                0.98,
                vertices=[(cx, cy - 60.0), (cx + 70.0, cy + 50.0), (cx - 70.0, cy + 50.0)],
            ),
            ShapeFitResult(ShapeType.CIRCLE, 0.98, center=(cx, cy), axes=(60.0, 60.0)),
            ShapeFitResult(
                ShapeType.RECTANGLE,
                0.98,
                vertices=[(cx - 75.0, cy - 50.0), (cx + 75.0, cy - 50.0), (cx + 75.0, cy + 50.0), (cx - 75.0, cy + 50.0)],
            ),
        )
        fit = samples[self._sample_shape_idx % len(samples)]
        self._sample_shape_idx += 1
        self.scene.start_stroke((cx, cy), PALETTE[self.color_name], self.brush_size)
        self.scene.replace_active_with_shape(fit)
        self.scene.end_stroke()

    def render_frame(self) -> np.ndarray:
        """Render the current scene plus minimal sandbox status HUD, cursor, and Lasso overlay."""
        frame = self.scene.compose(self._backdrop, self.canvas_mode)
        if self.tool == ToolType.ERASER and self.cursor_xy is not None:
            cx, cy = int(round(self.cursor_xy[0])), int(round(self.cursor_xy[1]))
            cv2.circle(frame, (cx, cy), int(round(self.eraser_radius)), (0, 140, 255), 1, lineType=cv2.LINE_AA)

        lasso_pts = self.scene.lasso_points
        if len(lasso_pts) >= 2:
            pts_i = np.round(np.asarray(lasso_pts, dtype=np.float64)).astype(np.int32).reshape((-1, 1, 2))
            cv2.polylines(frame, [pts_i], isClosed=False, color=(0, 230, 255), thickness=2, lineType=cv2.LINE_AA)

        box = self.scene.selection_box
        if box is not None:
            cv2.rectangle(
                frame,
                (int(round(box.x1)), int(round(box.y1))),
                (int(round(box.x2)), int(round(box.y2))),
                (0, 240, 255),
                2,
                lineType=cv2.LINE_AA,
            )
            for hx, hy in box.corner_handles().values():
                ci = (int(round(hx)), int(round(hy)))
                cv2.circle(frame, ci, 7, (0, 240, 255), -1, lineType=cv2.LINE_AA)
                cv2.circle(frame, ci, 7, (255, 255, 255), 1, lineType=cv2.LINE_AA)

            dx1, dy1, dx2, dy2 = [int(round(v)) for v in box.delete_button_rect()]
            cv2.rectangle(frame, (dx1, dy1), (dx2, dy2), (40, 40, 235), -1)
            cv2.rectangle(frame, (dx1, dy1), (dx2, dy2), (255, 255, 255), 1)
            pad = max(4, (dx2 - dx1) // 4)
            cv2.line(frame, (dx1 + pad, dy1 + pad), (dx2 - pad, dy2 - pad), (255, 255, 255), 2, lineType=cv2.LINE_AA)
            cv2.line(frame, (dx1 + pad, dy2 - pad), (dx2 - pad, dy1 + pad), (255, 255, 255), 2, lineType=cv2.LINE_AA)

        status = (
            f"Tool: {self.tool.value} | Color: {self.color_name} | "
            f"Mode: {self.canvas_mode.value} | Elements: {len(self.scene.elements)} | "
            "[P]en [E]rase [L]asso [S]hape [Z]Undo [Y]Redo [C]lear [T]Mode [Q]uit"
        )
        cv2.rectangle(frame, (0, 0), (self.width, 32), (18, 18, 22), -1)
        cv2.putText(frame, status, (12, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 230, 235), 1, cv2.LINE_AA)
        return frame


def main() -> None:
    """Launch the interactive camera-free mouse sandbox window."""
    app = SceneDemoApp()
    win = "AirBlackboard v2 - Dev 2 Scene Sandbox"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(win, app.handle_mouse)

    try:
        while True:
            cv2.imshow(win, app.render_frame())
            if not app.handle_key(cv2.waitKey(16) & 0xFF):
                break
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
