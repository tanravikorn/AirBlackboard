"""
shape.py - Geometric vector shape element (`ShapeElement`) for snapped primitives.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from src.contracts import ShapeFitResult, ShapeType
from src.scene.elements.base import (
    DEFAULT_HIT_STEP_PX,
    MAX_HIT_POINTS,
    MIN_ELLIPSE_HIT_POINTS,
    SceneElement,
    _sample_polyline,
    _scale_point,
)

_ANGLE_EPS: float = 1e-9
_SCALE_UNIFORM_EPS: float = 1e-6
_POLYGON_VERTEX_COUNTS: Dict[ShapeType, int] = {
    ShapeType.LINE: 2,
    ShapeType.TRIANGLE: 3,
    ShapeType.RECTANGLE: 4,
}


def _transform_rotated_ellipse(
    rx: float,
    ry: float,
    angle_deg: float,
    sx: float,
    sy: float,
) -> Tuple[float, float, float]:
    """Compute exact `(new_rx, new_ry, new_angle_deg)` after scaling by `diag(sx, sy)`.

    Uses fast paths at `0°`/`90°` and closed-form 2x2 eigen-decomposition of
    `A A^T` for arbitrary rotation angles so resizing stays screen-aligned.
    """
    norm_angle = angle_deg % 180.0
    abs_sx, abs_sy = abs(sx), abs(sy)
    if norm_angle < _ANGLE_EPS or abs(norm_angle - 180.0) < _ANGLE_EPS:
        return (rx * abs_sx, ry * abs_sy, 0.0)
    if abs(norm_angle - 90.0) < _ANGLE_EPS:
        return (rx * abs_sy, ry * abs_sx, 90.0)

    theta = math.radians(norm_angle)
    cos_t, sin_t = math.cos(theta), math.sin(theta)
    ux, uy = sx * rx * cos_t, sy * rx * sin_t
    vx, vy = -sx * ry * sin_t, sy * ry * cos_t

    a = ux * ux + vx * vx
    b = ux * uy + vx * vy
    d = uy * uy + vy * vy
    trace, diff = a + d, a - d
    disc = math.hypot(diff, 2.0 * b)

    new_rx = math.sqrt(max(0.0, 0.5 * (trace + disc)))
    new_ry = math.sqrt(max(0.0, 0.5 * (trace - disc)))
    new_angle = 0.0 if disc < 1e-12 else (0.5 * math.degrees(math.atan2(2.0 * b, diff))) % 180.0
    return (new_rx, new_ry, new_angle)


class ShapeElement(SceneElement):
    """Crisp vector primitive (`LINE`, `TRIANGLE`, `RECTANGLE`, `CIRCLE`, `ELLIPSE`).

    Attributes:
        element_id (str): Unique element identifier.
        color_bgr (Tuple[int, int, int]): OpenCV `(B, G, R)` outline color.
        thickness (int): Outline width in pixels (`px`, `>= 1`).
        shape_type (ShapeType): Primitive kind (promotes `CIRCLE` -> `ELLIPSE` if `sx != sy`).
        vertices (Optional[List[Tuple[float, float]]]): Polygon vertices (`px`), or `None`.
        center (Optional[Tuple[float, float]]): Conic center `(cx, cy)` (`px`), or `None`.
        axes (Optional[Tuple[float, float]]): Positive conic semi-axes `(rx, ry)` (`px`), or `None`.
        angle_deg (float): Ellipse orientation in degrees (`[0.0, 180.0)`), `0.0` otherwise.
    """

    def __init__(
        self,
        shape_type: ShapeType,
        color_bgr: Tuple[int, int, int] = (255, 230, 0),
        thickness: int = 5,
        vertices: Optional[Sequence[Tuple[float, float]]] = None,
        center: Optional[Tuple[float, float]] = None,
        axes: Optional[Tuple[float, float]] = None,
        angle_deg: float = 0.0,
        element_id: Optional[str] = None,
    ) -> None:
        """Construct and validate a polygonal or conic `ShapeElement`.

        Args:
            shape_type: Primitive enum (`LINE`, `TRIANGLE`, `RECTANGLE`, `CIRCLE`, `ELLIPSE`).
            color_bgr: OpenCV `(B, G, R)` color tuple (default cyan).
            thickness: Outline width in pixels (`px`, default `5`).
            vertices: Exact vertex list (`px`) for `LINE` (2), `TRIANGLE` (3), `RECTANGLE` (4).
            center: Center `(cx, cy)` (`px`) for `CIRCLE`/`ELLIPSE`.
            axes: Positive semi-axes `(rx, ry)` (`px`) for `CIRCLE`/`ELLIPSE`.
            angle_deg: Orientation angle in degrees (`ELLIPSE` only, default `0.0`).
            element_id: Optional explicit ID (UUID4 hex if `None`).

        Raises:
            ValueError: If `shape_type` is `NONE`, vertices mismatch, or conic fields are invalid.
        """
        super().__init__(color_bgr=color_bgr, thickness=thickness, element_id=element_id)
        if not isinstance(shape_type, ShapeType) or shape_type == ShapeType.NONE:
            raise ValueError(f"Unsupported shape_type: {shape_type!r}.")

        self.shape_type: ShapeType = shape_type
        self.vertices: Optional[List[Tuple[float, float]]] = None
        self.center: Optional[Tuple[float, float]] = None
        self.axes: Optional[Tuple[float, float]] = None
        self.angle_deg: float = 0.0

        if shape_type in _POLYGON_VERTEX_COUNTS:
            expected = _POLYGON_VERTEX_COUNTS[shape_type]
            if vertices is None or len(vertices) != expected:
                raise ValueError(f"{shape_type.value} requires {expected} vertices.")
            self.vertices = [(float(x), float(y)) for x, y in vertices]
            return

        if center is None or axes is None or len(axes) != 2:
            raise ValueError(f"{shape_type.value} requires center and 2-tuple axes=(rx, ry).")
        rx, ry = float(axes[0]), float(axes[1])
        if not (math.isfinite(rx) and math.isfinite(ry) and rx > 0.0 and ry > 0.0):
            raise ValueError(f"axes must be finite and > 0, got ({rx}, {ry}).")
        self.center = (float(center[0]), float(center[1]))

        if shape_type == ShapeType.CIRCLE:
            if abs(rx - ry) > _SCALE_UNIFORM_EPS:
                raise ValueError(f"CIRCLE requires equal axes, got ({rx}, {ry}).")
            r = 0.5 * (rx + ry)
            self.axes = (r, r)
        else:
            self.axes = (rx, ry)
            self.angle_deg = float(angle_deg) % 180.0

    @classmethod
    def from_fit_result(
        cls,
        fit: ShapeFitResult,
        color_bgr: Tuple[int, int, int] = (255, 230, 0),
        thickness: int = 5,
        element_id: Optional[str] = None,
    ) -> ShapeElement:
        """Build a `ShapeElement` from Dev 3's `ShapeFitResult`, normalizing circle radii.

        Args:
            fit: Valid geometric match produced by `ShapeRecognizer`.
            color_bgr: OpenCV `(B, G, R)` color tuple.
            thickness: Outline width in pixels (`px`).
            element_id: Optional explicit ID.

        Returns:
            Validated `ShapeElement` instance ready for `SceneManager`.

        Raises:
            ValueError: If `fit` is invalid (`NONE`/zero confidence) or lacks geometry.
        """
        if not isinstance(fit, ShapeFitResult) or not fit.is_valid:
            raise ValueError(f"Invalid ShapeFitResult: {fit!r}.")

        axes = fit.axes
        angle = fit.angle_deg
        if fit.shape_type == ShapeType.CIRCLE:
            if axes is None or len(axes) != 2 or axes[0] <= 0.0 or axes[1] <= 0.0:
                raise ValueError(f"CIRCLE fit requires positive axes, got {axes!r}.")
            r = 0.5 * (float(axes[0]) + float(axes[1]))
            axes, angle = (r, r), 0.0

        return cls(
            shape_type=fit.shape_type,
            color_bgr=color_bgr,
            thickness=thickness,
            vertices=fit.vertices,
            center=fit.center,
            axes=axes,
            angle_deg=angle,
            element_id=element_id,
        )

    def translate(self, dx: float, dy: float) -> None:
        """Shift the shape in-place by `(dx, dy)` pixels (`px`)."""
        if self.vertices is not None:
            self.vertices = [(x + dx, y + dy) for x, y in self.vertices]
        elif self.center is not None:
            self.center = (self.center[0] + dx, self.center[1] + dy)

    def scale(self, sx: float, sy: float, anchor: Tuple[float, float]) -> None:
        """Scale shape around `anchor` (`px`), promoting `CIRCLE` -> `ELLIPSE` if `sx != sy`.

        Raises:
            ValueError: If `sx == 0` or `sy == 0` for `CIRCLE`/`ELLIPSE`.
        """
        if self.vertices is not None:
            self.vertices = [_scale_point(pt, sx, sy, anchor) for pt in self.vertices]
            return
        if sx == 0.0 or sy == 0.0:
            raise ValueError(f"Conic scaling requires non-zero sx/sy, got ({sx}, {sy}).")

        assert self.center is not None and self.axes is not None
        self.center = _scale_point(self.center, sx, sy, anchor)
        rx, ry = self.axes

        if self.shape_type == ShapeType.CIRCLE:
            abs_sx, abs_sy = abs(sx), abs(sy)
            if abs(abs_sx - abs_sy) > _SCALE_UNIFORM_EPS:
                self.shape_type = ShapeType.ELLIPSE
                self.axes = (rx * abs_sx, ry * abs_sy)
                self.angle_deg = 0.0
            else:
                self.axes = (rx * abs_sx, rx * abs_sx)
            return

        new_rx, new_ry, new_angle = _transform_rotated_ellipse(rx, ry, self.angle_deg, sx, sy)
        self.axes = (new_rx, new_ry)
        self.angle_deg = new_angle

    def bbox(self) -> Tuple[float, float, float, float]:
        """Return exact axis-aligned bounding box `(x1, y1, x2, y2)` padded by half thickness (`px`)."""
        pad = max(1.0, self.thickness * 0.5)
        if self.vertices is not None:
            xs = [pt[0] for pt in self.vertices]
            ys = [pt[1] for pt in self.vertices]
            return (min(xs) - pad, min(ys) - pad, max(xs) + pad, max(ys) + pad)

        assert self.center is not None and self.axes is not None
        cx, cy = self.center
        rx, ry = self.axes
        if self.shape_type == ShapeType.CIRCLE:
            ex, ey = rx, ry
        else:
            theta = math.radians(self.angle_deg)
            cos_t, sin_t = math.cos(theta), math.sin(theta)
            ex = math.hypot(rx * cos_t, ry * sin_t)
            ey = math.hypot(rx * sin_t, ry * cos_t)
        return (cx - ex - pad, cy - ey - pad, cx + ex + pad, cy + ey + pad)

    def hit_points(self, max_step_px: float = DEFAULT_HIT_STEP_PX) -> List[Tuple[float, float]]:
        """Sample densified `(x, y)` outline points (`px`) along polygon edges or ellipse perimeter."""
        if max_step_px <= 0.0 or not math.isfinite(max_step_px):
            raise ValueError(f"max_step_px must be > 0 and finite, got {max_step_px}.")
        if self.shape_type == ShapeType.LINE:
            assert self.vertices is not None
            return _sample_polyline(self.vertices, closed=False, max_step_px=max_step_px)
        if self.shape_type in (ShapeType.TRIANGLE, ShapeType.RECTANGLE):
            assert self.vertices is not None
            return _sample_polyline(self.vertices, closed=True, max_step_px=max_step_px)

        assert self.center is not None and self.axes is not None
        cx, cy = self.center
        rx, ry = self.axes
        perim = math.pi * (3.0 * (rx + ry) - math.sqrt(max(0.0, (3.0 * rx + ry) * (rx + 3.0 * ry))))
        n_pts = max(MIN_ELLIPSE_HIT_POINTS, min(MAX_HIT_POINTS, int(math.ceil(perim / max_step_px))))
        theta = math.radians(self.angle_deg)
        cos_t, sin_t = math.cos(theta), math.sin(theta)
        return [
            (
                cx + (rx * math.cos(t)) * cos_t - (ry * math.sin(t)) * sin_t,
                cy + (rx * math.cos(t)) * sin_t + (ry * math.sin(t)) * cos_t,
            )
            for t in ((2.0 * math.pi * i) / n_pts for i in range(n_pts))
        ]

    def clone(self) -> ShapeElement:
        """Return an independent deep copy preserving `element_id`."""
        return ShapeElement(
            shape_type=self.shape_type,
            color_bgr=self.color_bgr,
            thickness=self.thickness,
            vertices=list(self.vertices) if self.vertices is not None else None,
            center=self.center,
            axes=self.axes,
            angle_deg=self.angle_deg,
            element_id=self.element_id,
        )

    def render(self, bgra_layer: np.ndarray) -> None:
        """Render the shape anti-aliased onto `(H, W, 4)` uint8 `bgra_layer` with `alpha=255`."""
        color = self._bgra_color()
        if self.shape_type == ShapeType.LINE:
            assert self.vertices is not None
            p1 = (int(round(self.vertices[0][0])), int(round(self.vertices[0][1])))
            p2 = (int(round(self.vertices[1][0])), int(round(self.vertices[1][1])))
            cv2.line(bgra_layer, p1, p2, color, self.thickness, lineType=cv2.LINE_AA)
        elif self.shape_type in (ShapeType.TRIANGLE, ShapeType.RECTANGLE):
            assert self.vertices is not None
            pts_cv = np.round(np.asarray(self.vertices, dtype=np.float64)).astype(np.int32).reshape((-1, 1, 2))
            cv2.polylines(bgra_layer, [pts_cv], isClosed=True, color=color, thickness=self.thickness, lineType=cv2.LINE_AA)
        elif self.shape_type == ShapeType.CIRCLE:
            assert self.center is not None and self.axes is not None
            c_i = (int(round(self.center[0])), int(round(self.center[1])))
            cv2.circle(bgra_layer, c_i, max(1, int(round(self.axes[0]))), color, self.thickness, lineType=cv2.LINE_AA)
        else:
            assert self.center is not None and self.axes is not None
            c_i = (int(round(self.center[0])), int(round(self.center[1])))
            axes_i = (max(1, int(round(self.axes[0]))), max(1, int(round(self.axes[1]))))
            cv2.ellipse(bgra_layer, c_i, axes_i, float(self.angle_deg), 0.0, 360.0, color, self.thickness, lineType=cv2.LINE_AA)
