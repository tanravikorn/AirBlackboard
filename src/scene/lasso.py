"""
lasso.py - GoodNotes-style Lasso polygon selection and 1-hand manipulation.
"""

from __future__ import annotations

from enum import Enum
from typing import TYPE_CHECKING, List, Optional, Set, Tuple

import cv2
import numpy as np

from src.contracts import PinchState, ResizeHandle, SelectionBox
from src.scene.elements import SceneElement

if TYPE_CHECKING:
    from src.scene.scene_manager import SceneManager

_MIN_LOOP_STEP_SQ: float = 9.0
_MIN_LOOP_SPAN_PX: float = 5.0


class LassoState(Enum):
    """Finite state machine states for `LassoController`."""

    IDLE = "IDLE"
    DRAWING_LOOP = "DRAWING_LOOP"
    SELECTED = "SELECTED"
    DRAGGING_MOVE = "DRAGGING_MOVE"


class LassoController:
    """State machine managing Lasso loop selection, `SelectionBox`, and 1-hand move.

    Attributes:
        box_padding (float): Margin added around selected elements' union `bbox()` (`px`).
        min_inside_ratio (float): Fraction of sampled `hit_points()` required inside the
            lasso loop (`0.0` = GoodNotes touch-to-select `>= 1` point; `0.5` = `>= 50%`).
        min_resize_px (float): Minimum allowed width/height (`px`) reserved for `[T11]`.
        state (LassoState): Active controller state.
        lasso_points (List[Tuple[float, float]]): In-progress selection polygon vertices (`px`).
        selection_box (Optional[SelectionBox]): Active selection bounds and handles, or `None`.
    """

    def __init__(
        self,
        box_padding: float = 12.0,
        min_inside_ratio: float = 0.0,
        min_resize_px: float = 24.0,
    ) -> None:
        """Initialize the Lasso controller.

        Args:
            box_padding: Padding around selected element union box in pixels (`px`).
            min_inside_ratio: Minimum ratio of points inside loop (`0.0` = any touch).
            min_resize_px: Minimum box dimension in pixels (`px`) during resize.
        """
        self.box_padding: float = max(0.0, float(box_padding))
        self.min_inside_ratio: float = max(0.0, min(1.0, float(min_inside_ratio)))
        self.min_resize_px: float = max(4.0, float(min_resize_px))

        self.state: LassoState = LassoState.IDLE
        self.lasso_points: List[Tuple[float, float]] = []
        self.selection_box: Optional[SelectionBox] = None
        self._last_drag_pt: Optional[Tuple[float, float]] = None
        self._move_snapshot_taken: bool = False

    def reset(self) -> None:
        """Clear selection loop, active `SelectionBox`, and drag state back to `IDLE`."""
        self.state = LassoState.IDLE
        self.lasso_points.clear()
        self.selection_box = None
        self._last_drag_pt = None
        self._move_snapshot_taken = False

    def handle_input(
        self,
        pt: Tuple[float, float],
        pinch_state: PinchState,
        scene: SceneManager,
    ) -> Optional[SelectionBox]:
        """Advance the Lasso state machine for one pointer sample `(pt, pinch_state)`.

        Args:
            pt: Cursor coordinate `(x, y)` in pixels (`px`).
            pinch_state: Current pinch transition state (`HOVER`, `PINCH_START`,
                `PINCHING`, or `PINCH_STOP`).
            scene: Owning `SceneManager` providing `elements` and Undo history.

        Returns:
            Active `SelectionBox` if elements are selected, or `None`.
        """
        x, y = float(pt[0]), float(pt[1])

        if self.state == LassoState.IDLE:
            if pinch_state == PinchState.PINCH_START:
                self._start_loop((x, y))
            return self.selection_box

        if self.state == LassoState.DRAWING_LOOP:
            if pinch_state in (PinchState.PINCH_START, PinchState.PINCHING):
                if self.lasso_points:
                    lx, ly = self.lasso_points[-1]
                    if (x - lx) ** 2 + (y - ly) ** 2 >= _MIN_LOOP_STEP_SQ:
                        self.lasso_points.append((x, y))
                else:
                    self.lasso_points.append((x, y))
            elif pinch_state in (PinchState.PINCH_STOP, PinchState.HOVER):
                self._finalize_loop(scene)
            return self.selection_box

        if self.state == LassoState.SELECTED:
            if self.selection_box is None:
                self.reset()
                return None
            if pinch_state == PinchState.PINCH_START:
                handle = self.selection_box.hit_test((x, y))
                if handle == ResizeHandle.MOVE:
                    self._last_drag_pt = (x, y)
                    self._move_snapshot_taken = False
                    self.state = LassoState.DRAGGING_MOVE
                elif handle == ResizeHandle.NONE:
                    self._start_loop((x, y))
            return self.selection_box

        if self.state == LassoState.DRAGGING_MOVE:
            if pinch_state == PinchState.PINCHING:
                self._apply_move_delta(x, y, scene)
            elif pinch_state in (PinchState.PINCH_STOP, PinchState.HOVER):
                if pinch_state == PinchState.PINCH_STOP:
                    self._apply_move_delta(x, y, scene)
                self._last_drag_pt = None
                self._move_snapshot_taken = False
                self.state = LassoState.SELECTED if self.selection_box is not None else LassoState.IDLE
            return self.selection_box

        return self.selection_box

    def _apply_move_delta(self, x: float, y: float, scene: SceneManager) -> None:
        """Translate selected elements and `selection_box` by delta from `_last_drag_pt`."""
        if self.selection_box is None or self._last_drag_pt is None:
            self._last_drag_pt = (x, y)
            return
        dx = x - self._last_drag_pt[0]
        dy = y - self._last_drag_pt[1]
        if dx != 0.0 or dy != 0.0:
            if not self._move_snapshot_taken:
                scene.push_undo_snapshot()
                self._move_snapshot_taken = True
            selected_ids: Set[str] = set(self.selection_box.element_ids)
            for el in scene.elements:
                if el.element_id in selected_ids:
                    el.translate(dx, dy)
            self.selection_box.x1 += dx
            self.selection_box.y1 += dy
            self.selection_box.x2 += dx
            self.selection_box.y2 += dy
            scene.mark_dirty()
        self._last_drag_pt = (x, y)

    def _start_loop(self, pt: Tuple[float, float]) -> None:
        """Clear any prior selection and start a fresh lasso polygon loop."""
        self.selection_box = None
        self._last_drag_pt = None
        self._move_snapshot_taken = False
        self.lasso_points = [pt]
        self.state = LassoState.DRAWING_LOOP

    def _finalize_loop(self, scene: SceneManager) -> None:
        """Close the drawn lasso loop, hit-test elements, and create a `SelectionBox`."""
        pts = list(self.lasso_points)
        self.lasso_points.clear()

        if len(pts) < 3:
            self.selection_box = None
            self.state = LassoState.IDLE
            return

        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        lx1, ly1, lx2, ly2 = min(xs), min(ys), max(xs), max(ys)
        if (lx2 - lx1) < _MIN_LOOP_SPAN_PX and (ly2 - ly1) < _MIN_LOOP_SPAN_PX:
            self.selection_box = None
            self.state = LassoState.IDLE
            return

        contour = np.asarray(pts, dtype=np.float32).reshape((-1, 1, 2))
        matched: List[SceneElement] = []

        for el in scene.elements:
            bx1, by1, bx2, by2 = el.bbox()
            if bx2 < lx1 or bx1 > lx2 or by2 < ly1 or by1 > ly2:
                continue
            sample_pts = el.hit_points()
            if not sample_pts:
                continue

            if self.min_inside_ratio <= 0.0 or len(sample_pts) <= 4:
                is_hit = any(cv2.pointPolygonTest(contour, sp, False) >= 0.0 for sp in sample_pts)
            else:
                inside = sum(
                    1 for sp in sample_pts if cv2.pointPolygonTest(contour, sp, False) >= 0.0
                )
                is_hit = (inside / len(sample_pts)) >= self.min_inside_ratio

            if is_hit:
                matched.append(el)

        if not matched:
            self.selection_box = None
            self.state = LassoState.IDLE
            return

        boxes = [el.bbox() for el in matched]
        ux1 = min(b[0] for b in boxes) - self.box_padding
        uy1 = min(b[1] for b in boxes) - self.box_padding
        ux2 = max(b[2] for b in boxes) + self.box_padding
        uy2 = max(b[3] for b in boxes) + self.box_padding

        self.selection_box = SelectionBox(
            element_ids=[el.element_id for el in matched],
            x1=ux1,
            y1=uy1,
            x2=ux2,
            y2=uy2,
        )
        self.state = LassoState.SELECTED
