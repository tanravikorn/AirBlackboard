"""
eraser.py - Geometry-aware Partial Segment Eraser for AirBlackboard v2.
"""

from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

from src.contracts import ShapeType
from src.scene.elements import SceneElement, ShapeElement, StrokeElement

_TANGENT_EPS: float = 1e-6


def _point_to_segment_dist_sq(
    px: float,
    py: float,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
) -> float:
    """Return squared Euclidean distance from point `(px, py)` to segment `(x1, y1)-(x2, y2)`."""
    dx = x2 - x1
    dy = y2 - y1
    len_sq = dx * dx + dy * dy
    if len_sq == 0.0:
        return (px - x1) ** 2 + (py - y1) ** 2
    t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / len_sq))
    return (px - (x1 + t * dx)) ** 2 + (py - (y1 + t * dy)) ** 2


def _segment_circle_clip(
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    ex: float,
    ey: float,
    hit_r_sq: float,
) -> Tuple[Optional[Tuple[float, float]], Optional[Tuple[float, float]], bool]:
    """Compute exact entry/exit points where segment `(p1, p2)` crosses circle `(ex, ey, hit_r)`.

    Returns:
        `(cut_in, cut_out, erased_any)` where:
        - `cut_in` is the point where the segment enters the eraser (only if `p1` is outside).
        - `cut_out` is the point where the segment exits the eraser (only if `p2` is outside).
        - `erased_any` is `True` when a non-zero interior span of the segment lies inside the circle.
    """
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    a = dx * dx + dy * dy
    if a == 0.0:
        inside = (p1[0] - ex) ** 2 + (p1[1] - ey) ** 2 <= hit_r_sq
        return (None, None, inside)

    fx = p1[0] - ex
    fy = p1[1] - ey
    b = 2.0 * (fx * dx + fy * dy)
    c = fx * fx + fy * fy - hit_r_sq
    disc = b * b - 4.0 * a * c
    if disc <= 0.0:
        return (None, None, False)

    sqrt_disc = math.sqrt(disc)
    inv_2a = 0.5 / a
    t_enter = max(0.0, (-b - sqrt_disc) * inv_2a)
    t_exit = min(1.0, (-b + sqrt_disc) * inv_2a)
    if t_exit - t_enter <= _TANGENT_EPS:
        return (None, None, False)

    cut_in = (p1[0] + dx * t_enter, p1[1] + dy * t_enter) if t_enter > _TANGENT_EPS else None
    cut_out = (p1[0] + dx * t_exit, p1[1] + dy * t_exit) if t_exit < 1.0 - _TANGENT_EPS else None
    return (cut_in, cut_out, True)


class PartialEraser:
    """Splits intersected `StrokeElement`s into independent fragments and removes hit `ShapeElement`s.

    Attributes:
        min_fragment_points (int): Minimum surviving points required to keep a
            split stroke fragment (default `2`, avoiding 1-point crumbs).
    """

    def __init__(self, min_fragment_points: int = 2) -> None:
        """Configure fragment retention threshold.

        Args:
            min_fragment_points: Minimum vertices (`>= 1`) per kept sub-stroke.
        """
        self.min_fragment_points: int = max(1, int(min_fragment_points))

    def erase_stroke(
        self,
        stroke: StrokeElement,
        center: Tuple[float, float],
        radius: float,
    ) -> Tuple[List[StrokeElement], bool]:
        """Split a `StrokeElement` analytically around eraser circle `(center, radius)` (`px`).

        Uses exact segment-circle intersection so fast sparse strokes split cleanly
        with minimal vertices and zero stray connectors, while leaving untouched
        strokes completely unchanged (preserving original `element_id`).

        Args:
            stroke: Candidate `StrokeElement`.
            center: Eraser center `(ex, ey)` in pixels (`px`).
            radius: Eraser radius in pixels (`px`, `> 0`).

        Returns:
            `(fragments, was_modified)` where `fragments` replaces `stroke` and
            `was_modified` is `True` only if a non-zero span was erased.
        """
        if radius <= 0.0 or not stroke.points:
            return ([stroke], False)

        ex, ey = float(center[0]), float(center[1])
        bx1, by1, bx2, by2 = stroke.bbox()
        if ex < bx1 - radius or ex > bx2 + radius or ey < by1 - radius or ey > by2 + radius:
            return ([stroke], False)

        hit_r = radius + stroke.thickness * 0.5
        hit_r_sq = hit_r * hit_r

        if len(stroke.points) == 1:
            px, py = stroke.points[0]
            if (px - ex) ** 2 + (py - ey) ** 2 <= hit_r_sq:
                return ([], True)
            return ([stroke], False)

        seg_dists = [
            _point_to_segment_dist_sq(ex, ey, p1[0], p1[1], p2[0], p2[1])
            for p1, p2 in zip(stroke.points, stroke.points[1:])
        ]
        if all(d > hit_r_sq for d in seg_dists):
            return ([stroke], False)

        runs: List[List[Tuple[float, float]]] = []
        current_run: List[Tuple[float, float]] = []
        erased_any = False

        for (p1, p2), d_sq in zip(zip(stroke.points, stroke.points[1:]), seg_dists):
            if d_sq > hit_r_sq:
                if not current_run or current_run[-1] != p1:
                    current_run.append(p1)
                if current_run[-1] != p2:
                    current_run.append(p2)
                continue

            cut_in, cut_out, seg_erased = _segment_circle_clip(p1, p2, ex, ey, hit_r_sq)
            if not seg_erased:
                if not current_run or current_run[-1] != p1:
                    current_run.append(p1)
                if current_run[-1] != p2:
                    current_run.append(p2)
                continue

            erased_any = True
            if cut_in is not None:
                if not current_run or current_run[-1] != p1:
                    current_run.append(p1)
                if current_run[-1] != cut_in:
                    current_run.append(cut_in)

            if len(current_run) >= self.min_fragment_points:
                runs.append(current_run)
            current_run = []

            if cut_out is not None:
                current_run.append(cut_out)
                if cut_out != p2:
                    current_run.append(p2)

        if not erased_any:
            return ([stroke], False)

        if len(current_run) >= self.min_fragment_points:
            runs.append(current_run)

        fragments = [
            StrokeElement(points=run, color_bgr=stroke.color_bgr, thickness=stroke.thickness)
            for run in runs
        ]
        return (fragments, True)

    def erase_shape(
        self,
        shape: ShapeElement,
        center: Tuple[float, float],
        radius: float,
    ) -> bool:
        """Return `True` if eraser circle `(center, radius)` (`px`) intersects `shape`'s outline."""
        if radius <= 0.0:
            return False

        ex, ey = float(center[0]), float(center[1])
        bx1, by1, bx2, by2 = shape.bbox()
        if ex < bx1 - radius or ex > bx2 + radius or ey < by1 - radius or ey > by2 + radius:
            return False

        hit_r = radius + shape.thickness * 0.5
        hit_r_sq = hit_r * hit_r

        if shape.shape_type == ShapeType.CIRCLE:
            assert shape.center is not None and shape.axes is not None
            dist_center = math.hypot(ex - shape.center[0], ey - shape.center[1])
            return abs(dist_center - shape.axes[0]) <= hit_r

        if shape.shape_type == ShapeType.LINE:
            assert shape.vertices is not None
            p1, p2 = shape.vertices
            return _point_to_segment_dist_sq(ex, ey, p1[0], p1[1], p2[0], p2[1]) <= hit_r_sq

        verts = shape.vertices if shape.vertices is not None else shape.hit_points(max_step_px=4.0)
        n = len(verts)
        return any(
            _point_to_segment_dist_sq(
                ex, ey, verts[i][0], verts[i][1], verts[(i + 1) % n][0], verts[(i + 1) % n][1]
            )
            <= hit_r_sq
            for i in range(n)
        )

    def apply(
        self,
        elements: Sequence[SceneElement],
        center: Tuple[float, float],
        radius: float,
    ) -> Tuple[List[SceneElement], bool]:
        """Apply partial erasing across all `elements`, preserving draw order.

        Args:
            elements: Ordered list of committed `SceneElement`s.
            center: Eraser center `(ex, ey)` in pixels (`px`).
            radius: Eraser radius in pixels (`px`).

        Returns:
            `(next_elements, any_modified)` where `any_modified` is `True` if at
            least one stroke split/erased or shape removed.
        """
        if radius <= 0.0:
            return (list(elements), False)

        next_elements: List[SceneElement] = []
        any_modified = False

        for el in elements:
            if isinstance(el, StrokeElement):
                frags, hit = self.erase_stroke(el, center, radius)
                next_elements.extend(frags)
                any_modified = any_modified or hit
            elif isinstance(el, ShapeElement):
                if self.erase_shape(el, center, radius):
                    any_modified = True
                else:
                    next_elements.append(el)
            else:
                next_elements.append(el)

        return (next_elements, any_modified)
