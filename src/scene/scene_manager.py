"""
scene_manager.py - Vector scene graph, Undo/Redo history, and fast uint8 compositing.
"""

from __future__ import annotations

from collections import deque
from typing import Deque, List, Optional, Tuple

import cv2
import numpy as np

from src.contracts import CanvasMode, PinchState, SelectionBox, ShapeFitResult
from src.scene.elements import SceneElement, ShapeElement, StrokeElement
from src.scene.eraser import PartialEraser
from src.scene.lasso import LassoController

_DARK_BG_BGR: Tuple[int, int, int] = (25, 25, 30)
_LIGHT_BG_BGR: Tuple[int, int, int] = (245, 245, 248)
_MIN_STROKE_STEP_SQ: float = 4.0
_ALPHA_THRESHOLD: int = 127


class SceneManager:
    """Vector scene controller implementing `SceneManagerProtocol`.

    Manages committed `SceneElement`s, live freehand/snapped-shape previews,
    bounded Undo/Redo snapshots, lazy dirty-flagged BGRA/theme caches, and
    sub-2 ms uint8 compositing across `OVERLAY`, `SPLIT`, and `FULL_CANVAS`.

    Attributes:
        width (int): Canvas width in pixels (`px`).
        height (int): Canvas height in pixels (`px`).
        dark_canvas (bool): Uses dark blackboard background when `True`, light otherwise.
        max_history (int): Maximum Undo snapshot stack depth (`>= 1`).
        elements (List[SceneElement]): Committed vector elements in draw order.
        active_stroke (Optional[StrokeElement]): In-progress freehand stroke, or `None`.
        preview_shape (Optional[ShapeElement]): Live snapped shape preview, or `None`.
    """

    def __init__(
        self,
        width: int = 1280,
        height: int = 720,
        dark_canvas: bool = True,
        max_history: int = 50,
    ) -> None:
        """Initialize the scene manager and allocate cached uint8 buffers.

        Args:
            width: Initial canvas width in pixels (`px`, `>= 1`).
            height: Initial canvas height in pixels (`px`, `>= 1`).
            dark_canvas: Dark blackboard theme flag (`True`) vs. whiteboard (`False`).
            max_history: Maximum Undo/Redo snapshot history length (`>= 1`).

        Raises:
            ValueError: If `width < 1`, `height < 1`, or `max_history < 1`.
        """
        if width < 1 or height < 1:
            raise ValueError(f"Canvas dimensions must be >= 1, got ({width}, {height}).")
        if max_history < 1:
            raise ValueError(f"max_history must be >= 1, got {max_history}.")

        self.width: int = int(width)
        self.height: int = int(height)
        self.dark_canvas: bool = bool(dark_canvas)
        self.max_history: int = int(max_history)

        self.elements: List[SceneElement] = []
        self.active_stroke: Optional[StrokeElement] = None
        self.preview_shape: Optional[ShapeElement] = None

        self._undo_stack: Deque[List[SceneElement]] = deque(maxlen=self.max_history)
        self._redo_stack: Deque[List[SceneElement]] = deque(maxlen=self.max_history)
        self._eraser: PartialEraser = PartialEraser()
        self._erase_gesture_active: bool = False
        self._erase_snapshot_taken: bool = False
        self.lasso: LassoController = LassoController()

        self._dirty_bgra: bool = True
        self._dirty_full: bool = True
        self._dirty_split: bool = True
        self._cached_dark: Optional[bool] = None
        self._cached_split_right: Optional[np.ndarray] = None
        self._allocate_buffers(self.width, self.height)

    @property
    def can_undo(self) -> bool:
        """Whether at least one Undo snapshot is available."""
        return len(self._undo_stack) > 0

    @property
    def can_redo(self) -> bool:
        """Whether at least one Redo snapshot is available."""
        return len(self._redo_stack) > 0

    @property
    def active_stroke_points(self) -> List[Tuple[float, float]]:
        """Copy of points in the active stroke (`px`), or empty list if none."""
        if self.active_stroke is None:
            return []
        return list(self.active_stroke.points)

    @property
    def selection_box(self) -> Optional[SelectionBox]:
        """Current Lasso `SelectionBox`, or `None` when nothing is selected."""
        return self.lasso.selection_box

    @property
    def lasso_points(self) -> List[Tuple[float, float]]:
        """Copy of active Lasso polygon loop vertices (`px`)."""
        return list(self.lasso.lasso_points)

    def handle_lasso(self, pt: Tuple[float, float], pinch_state: PinchState) -> Optional[SelectionBox]:
        """Route a pointer sample `(pt, pinch_state)` through `LassoController`."""
        return self.lasso.handle_input(pt, pinch_state, self)

    def clear_selection(self) -> None:
        """Reset any active Lasso loop or `SelectionBox`."""
        self.lasso.reset()

    def start_stroke(
        self,
        pt: Tuple[float, float],
        color_bgr: Tuple[int, int, int],
        thickness: int,
    ) -> None:
        """Begin a new active freehand stroke at `(x, y)` (`px`)."""
        self.end_erase_gesture()
        self.lasso.reset()
        self.preview_shape = None
        self.active_stroke = StrokeElement(
            points=[(float(pt[0]), float(pt[1]))],
            color_bgr=color_bgr,
            thickness=thickness,
        )

    def continue_stroke(self, pt: Tuple[float, float]) -> None:
        """Append `(x, y)` (`px`) to the active stroke if moved `>= 2 px`."""
        if self.active_stroke is None:
            return
        x, y = float(pt[0]), float(pt[1])
        if self.active_stroke.points:
            px, py = self.active_stroke.points[-1]
            if (x - px) ** 2 + (y - py) ** 2 < _MIN_STROKE_STEP_SQ:
                return
        self.active_stroke.add_point((x, y))

    def end_stroke(self) -> None:
        """Commit the active snapped shape or freehand stroke with one Undo snapshot."""
        committed: Optional[SceneElement] = self.preview_shape
        if committed is None and self.active_stroke is not None and self.active_stroke.points:
            committed = self.active_stroke

        if committed is not None:
            self.push_undo_snapshot()
            self.elements.append(committed)
            self.mark_dirty()

        self.active_stroke = None
        self.preview_shape = None

    def replace_active_with_shape(self, fit: ShapeFitResult) -> bool:
        """Replace the active stroke (or last committed element) with a snapped shape.

        Supports repeated live updates while a shape preview is dragged/resized
        prior to `end_stroke()`.

        Args:
            fit: Geometric classification output from Dev 3 (`ShapeRecognizer`).

        Returns:
            `True` if a valid shape preview or replacement was applied, `False` otherwise.
        """
        if not isinstance(fit, ShapeFitResult) or not fit.is_valid:
            return False

        source = self.preview_shape or self.active_stroke
        target = source or (self.elements[-1] if self.elements else None)
        if target is None:
            return False

        try:
            snapped = ShapeElement.from_fit_result(
                fit,
                color_bgr=target.color_bgr,
                thickness=target.thickness,
            )
        except ValueError:
            return False

        if source is not None:
            self.preview_shape = snapped
            return True

        self.push_undo_snapshot()
        self.elements[-1] = snapped
        self.mark_dirty()
        return True

    def begin_erase_gesture(self) -> None:
        """Start a continuous eraser drag so all hits collapse into 1 Undo snapshot."""
        self._erase_gesture_active = True
        self._erase_snapshot_taken = False

    def end_erase_gesture(self) -> None:
        """End the current continuous eraser drag."""
        self._erase_gesture_active = False
        self._erase_snapshot_taken = False

    def erase_at(self, pt: Tuple[float, float], radius: float) -> bool:
        """Erase stroke segments or shapes intersecting `(pt, radius)` (`px`).

        Records 1 Undo snapshot on the first intersecting call during a
        `begin_erase_gesture()`..`end_erase_gesture()` drag, or per mutating
        standalone call.

        Args:
            pt: Eraser center `(ex, ey)` in pixels (`px`).
            radius: Eraser hit radius in pixels (`px`).

        Returns:
            `True` if any stroke was split/removed or shape was deleted.
        """
        if not self.elements or radius <= 0.0:
            return False

        next_elements, modified = self._eraser.apply(self.elements, pt, float(radius))
        if not modified:
            return False

        if not self._erase_gesture_active or not self._erase_snapshot_taken:
            self.push_undo_snapshot()
            if self._erase_gesture_active:
                self._erase_snapshot_taken = True

        self.elements = next_elements
        self.lasso.reset()
        self.mark_dirty()
        return True

    def push_undo_snapshot(self) -> None:
        """Save a deep snapshot of `elements` to Undo history and clear Redo history."""
        self._undo_stack.append([el.clone() for el in self.elements])
        self._redo_stack.clear()

    def undo(self) -> bool:
        """Restore the previous scene snapshot (`True` if applied, `False` if empty)."""
        return self._restore_snapshot(self._undo_stack, self._redo_stack)

    def redo(self) -> bool:
        """Re-apply the most recently undone snapshot (`True` if applied, `False` if empty)."""
        return self._restore_snapshot(self._redo_stack, self._undo_stack)

    def clear(self) -> None:
        """Clear all committed elements (recording 1 Undo snapshot when non-empty)."""
        self.end_erase_gesture()
        self.lasso.reset()
        self.active_stroke = None
        self.preview_shape = None
        if not self.elements:
            return
        self.push_undo_snapshot()
        self.elements.clear()
        self.mark_dirty()

    def mark_dirty(self) -> None:
        """Invalidate cached drawing buffers so the next render redraws committed elements."""
        self._dirty_bgra = True
        self._dirty_full = True
        self._dirty_split = True

    def render_drawing_layer(self) -> np.ndarray:
        """Return a clean `(H, W, 4)` uint8 BGRA buffer containing only drawings/shapes."""
        self._ensure_bgra_cache()
        layer = self._committed_layer.copy()
        active = self.preview_shape or self.active_stroke
        if active is not None:
            active.render(layer)
        return layer

    def compose(self, camera_bgr: np.ndarray, mode: CanvasMode) -> np.ndarray:
        """Composite vector drawings onto `camera_bgr` using fast uint8 operations.

        Args:
            camera_bgr: Mirrored camera BGR image `(H, W, 3)` uint8.
            mode: Target `CanvasMode` (`OVERLAY`, `SPLIT`, or `FULL_CANVAS`).

        Returns:
            Composited `(H, W, 3)` uint8 BGR display frame.

        Raises:
            ValueError: If `camera_bgr` is invalid or `mode` is unsupported.
        """
        if (
            camera_bgr.ndim != 3
            or camera_bgr.shape[2] != 3
            or camera_bgr.shape[0] < 1
            or camera_bgr.shape[1] < 1
        ):
            raise ValueError(f"camera_bgr must have shape (H>=1, W>=1, 3), got {camera_bgr.shape}.")

        fh, fw = camera_bgr.shape[:2]
        if fw != self.width or fh != self.height:
            self._allocate_buffers(fw, fh)

        active = self.preview_shape or self.active_stroke

        if mode == CanvasMode.OVERLAY:
            self._ensure_bgra_cache()
            out = camera_bgr.copy()
            if self.elements:
                cv2.copyTo(self._committed_bgr, self._committed_mask, out)
            if active is not None:
                active.render(out)
            return out

        if mode == CanvasMode.FULL_CANVAS:
            self._ensure_full_cache()
            out = self._cached_full.copy()
            if active is not None:
                active.render(out)
            return out

        if mode == CanvasMode.SPLIT:
            half_w = fw // 2
            right_w = fw - half_w
            if active is None:
                self._ensure_split_right(right_w, fh)
                assert self._cached_split_right is not None
                right_half = self._cached_split_right
            else:
                self._ensure_full_cache()
                full = self._cached_full.copy()
                active.render(full)
                right_half = cv2.resize(full, (right_w, fh), interpolation=cv2.INTER_NEAREST)

            if half_w == 0:
                return right_half.copy()

            cv2.resize(camera_bgr, (half_w, fh), dst=self._split_cam_half, interpolation=cv2.INTER_NEAREST)
            out = cv2.hconcat([self._split_cam_half, right_half])
            cv2.line(out, (half_w, 0), (half_w, fh), (100, 100, 100), 2)
            return out

        raise ValueError(f"Unsupported CanvasMode: {mode!r}.")

    def _restore_snapshot(
        self,
        source_stack: Deque[List[SceneElement]],
        target_stack: Deque[List[SceneElement]],
    ) -> bool:
        """Pop snapshot from `source_stack`, push current clone to `target_stack`, and mark dirty."""
        if not source_stack:
            return False
        self.end_erase_gesture()
        self.lasso.reset()
        target_stack.append([el.clone() for el in self.elements])
        self.elements = source_stack.pop()
        self.active_stroke = None
        self.preview_shape = None
        self.mark_dirty()
        return True

    def _allocate_buffers(self, width: int, height: int) -> None:
        """Allocate or resize cached `(H, W, *)` uint8 drawing buffers."""
        self.width = width
        self.height = height
        self._committed_layer = np.zeros((height, width, 4), dtype=np.uint8)
        self._committed_bgr = np.zeros((height, width, 3), dtype=np.uint8)
        self._committed_alpha = np.zeros((height, width), dtype=np.uint8)
        self._committed_mask = np.zeros((height, width), dtype=np.uint8)
        self._cached_full = np.empty((height, width, 3), dtype=np.uint8)
        self._split_cam_half = np.empty((height, max(1, width // 2), 3), dtype=np.uint8)
        self._cached_dark = None
        self.mark_dirty()

    def _ensure_bgra_cache(self) -> None:
        """Rebuild cached BGRA layer and contiguous BGR/mask only when `_dirty_bgra` is set."""
        if not self._dirty_bgra:
            return
        self._committed_layer.fill(0)
        if self.elements:
            for el in self.elements:
                el.render(self._committed_layer)
            cv2.mixChannels(
                [self._committed_layer],
                [self._committed_bgr, self._committed_alpha],
                [0, 0, 1, 1, 2, 2, 3, 3],
            )
            cv2.threshold(
                self._committed_alpha,
                _ALPHA_THRESHOLD,
                255,
                cv2.THRESH_BINARY,
                dst=self._committed_mask,
            )
        else:
            self._committed_bgr.fill(0)
            self._committed_mask.fill(0)
        self._dirty_bgra = False

    def _ensure_full_cache(self) -> None:
        """Rebuild cached FULL_CANVAS BGR buffer only when dirty or theme changed."""
        if not self._dirty_full and self._cached_dark == self.dark_canvas:
            return
        bg = _DARK_BG_BGR if self.dark_canvas else _LIGHT_BG_BGR
        self._cached_full[:, :] = bg
        for el in self.elements:
            el.render(self._cached_full)
        self._cached_dark = self.dark_canvas
        self._dirty_full = False
        self._dirty_split = True

    def _ensure_split_right(self, right_w: int, height: int) -> None:
        """Cache the resized right-half FULL_CANVAS view for sub-1.2 ms SPLIT mode."""
        self._ensure_full_cache()
        if (
            not self._dirty_split
            and self._cached_split_right is not None
            and self._cached_split_right.shape[:2] == (height, right_w)
        ):
            return
        self._cached_split_right = cv2.resize(
            self._cached_full, (right_w, height), interpolation=cv2.INTER_LINEAR
        )
        self._dirty_split = False
