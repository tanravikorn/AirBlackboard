"""
stroke.py - Freehand vector polyline stroke element (`StrokeElement`).
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from src.scene.elements.base import (
    DEFAULT_HIT_STEP_PX,
    SceneElement,
    _sample_polyline,
    _scale_point,
)


class StrokeElement(SceneElement):
    """Freehand polyline stroke stored in floating-point pixel coordinates.

    Attributes:
        element_id (str): Unique element identifier.
        color_bgr (Tuple[int, int, int]): OpenCV `(B, G, R)` stroke color.
        thickness (int): Stroke width in pixels (`px`, `>= 1`).
        points (List[Tuple[float, float]]): Ordered `(x, y)` stroke vertices (`px`).
    """

    def __init__(
        self,
        points: Optional[Sequence[Tuple[float, float]]] = None,
        color_bgr: Tuple[int, int, int] = (255, 230, 0),
        thickness: int = 5,
        element_id: Optional[str] = None,
    ) -> None:
        """Create a freehand stroke from optional `(x, y)` points (`px`).

        Args:
            points: Initial polyline coordinates (`px`); empty stroke if `None`.
            color_bgr: OpenCV `(B, G, R)` color tuple (default cyan).
            thickness: Stroke width in pixels (`px`, default `5`).
            element_id: Optional explicit ID (UUID4 hex if `None`).
        """
        super().__init__(color_bgr=color_bgr, thickness=thickness, element_id=element_id)
        self.points: List[Tuple[float, float]] = [
            (float(x), float(y)) for x, y in (points or ())
        ]

    def add_point(self, pt: Tuple[float, float]) -> None:
        """Append one `(x, y)` coordinate (`px`) to the stroke."""
        self.points.append((float(pt[0]), float(pt[1])))

    def translate(self, dx: float, dy: float) -> None:
        """Shift all stroke points in-place by `(dx, dy)` pixels (`px`)."""
        self.points = [(x + dx, y + dy) for x, y in self.points]

    def scale(self, sx: float, sy: float, anchor: Tuple[float, float]) -> None:
        """Scale all points around `anchor` (`px`) while keeping `thickness` fixed."""
        self.points = [_scale_point(pt, sx, sy, anchor) for pt in self.points]

    def bbox(self) -> Tuple[float, float, float, float]:
        """Return `(x1, y1, x2, y2)` (`px`) padded by half thickness, or zeros if empty."""
        if not self.points:
            return (0.0, 0.0, 0.0, 0.0)
        xs = [pt[0] for pt in self.points]
        ys = [pt[1] for pt in self.points]
        pad = max(1.0, self.thickness * 0.5)
        return (min(xs) - pad, min(ys) - pad, max(xs) + pad, max(ys) + pad)

    def hit_points(self, max_step_px: float = DEFAULT_HIT_STEP_PX) -> List[Tuple[float, float]]:
        """Sample densified `(x, y)` points (`px`) along the open stroke polyline."""
        return _sample_polyline(self.points, closed=False, max_step_px=max_step_px)

    def clone(self) -> StrokeElement:
        """Return an independent copy of this stroke preserving `element_id`."""
        return StrokeElement(
            points=list(self.points),
            color_bgr=self.color_bgr,
            thickness=self.thickness,
            element_id=self.element_id,
        )

    def render(self, bgra_layer: np.ndarray) -> None:
        """Draw the stroke anti-aliased onto `(H, W, 4)` uint8 `bgra_layer` with `alpha=255`."""
        if not self.points:
            return
        color = self._bgra_color()
        if len(self.points) == 1:
            pt_i = (int(round(self.points[0][0])), int(round(self.points[0][1])))
            cv2.circle(bgra_layer, pt_i, max(1, self.thickness // 2), color, -1, lineType=cv2.LINE_AA)
            return

        pts_arr = np.round(np.asarray(self.points, dtype=np.float64)).astype(np.int32)
        cv2.polylines(
            bgra_layer,
            [pts_arr.reshape((-1, 1, 2))],
            isClosed=False,
            color=color,
            thickness=self.thickness,
            lineType=cv2.LINE_AA,
        )
        if self.thickness >= 3:
            cap_r = max(1, self.thickness // 2)
            cv2.circle(bgra_layer, (int(pts_arr[0, 0]), int(pts_arr[0, 1])), cap_r, color, -1, lineType=cv2.LINE_AA)
            cv2.circle(bgra_layer, (int(pts_arr[-1, 0]), int(pts_arr[-1, 1])), cap_r, color, -1, lineType=cv2.LINE_AA)
