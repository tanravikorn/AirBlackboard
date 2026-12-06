"""
base.py - Abstract vector scene element contract and shared polyline helpers.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import math
from typing import List, Optional, Sequence, Tuple
import uuid

import numpy as np

DEFAULT_HIT_STEP_PX: float = 8.0
MAX_HIT_POINTS: int = 256
MIN_ELLIPSE_HIT_POINTS: int = 32


def _scale_point(
    pt: Tuple[float, float],
    sx: float,
    sy: float,
    anchor: Tuple[float, float],
) -> Tuple[float, float]:
    """Scale `(x, y)` around `anchor` by `(sx, sy)` in float pixel space."""
    ax, ay = anchor
    return (ax + (pt[0] - ax) * sx, ay + (pt[1] - ay) * sy)


def _sample_polyline(
    points: Sequence[Tuple[float, float]],
    closed: bool,
    max_step_px: float = DEFAULT_HIT_STEP_PX,
    max_points: int = MAX_HIT_POINTS,
) -> List[Tuple[float, float]]:
    """Densify a polyline or closed polygon to spacing `<= max_step_px` (bounded by `max_points`).

    Args:
        points: Ordered `(x, y)` vertices in pixels (`px`).
        closed: Whether to sample the closing edge `(points[-1], points[0])`.
        max_step_px: Maximum sample spacing (`px`, must be `> 0`).
        max_points: Soft upper bound on returned points (`>= 2`).

    Returns:
        Densified `(x, y)` sample points (`px`) preserving original vertices.
    """
    if max_step_px <= 0.0 or not math.isfinite(max_step_px):
        raise ValueError(f"max_step_px must be > 0 and finite, got {max_step_px}.")
    n = len(points)
    if n == 0:
        return []
    if n == 1:
        return [(float(points[0][0]), float(points[0][1]))]

    segments = [(points[i], points[i + 1]) for i in range(n - 1)]
    if closed:
        segments.append((points[-1], points[0]))

    lengths = [math.hypot(p2[0] - p1[0], p2[1] - p1[1]) for p1, p2 in segments]
    total_len = sum(lengths)
    if total_len == 0.0:
        return [(float(points[0][0]), float(points[0][1]))]

    eff_step = max(max_step_px, total_len / max(1, max_points - n))
    sampled: List[Tuple[float, float]] = []
    for (p1, p2), seg_len in zip(segments, lengths):
        steps = max(1, int(math.ceil(seg_len / eff_step))) if seg_len > 0.0 else 1
        dx, dy = p2[0] - p1[0], p2[1] - p1[1]
        for j in range(steps):
            t = j / steps
            sampled.append((p1[0] + dx * t, p1[1] + dy * t))
    if not closed:
        sampled.append((float(points[-1][0]), float(points[-1][1])))
    return sampled


class SceneElement(ABC):
    """Abstract base class for lossless vector elements in `SceneManager`.

    Attributes:
        element_id (str): Unique element identifier (UUID4 hex string by default).
        color_bgr (Tuple[int, int, int]): OpenCV `(B, G, R)` stroke color (`0..255`).
        thickness (int): Stroke width in pixels (`px`, `>= 1`), held constant on scale.
    """

    def __init__(
        self,
        color_bgr: Tuple[int, int, int],
        thickness: int,
        element_id: Optional[str] = None,
    ) -> None:
        """Initialize shared metadata and validate `color_bgr` and `element_id`.

        Args:
            color_bgr: OpenCV `(B, G, R)` uint8-range color tuple.
            thickness: Stroke width in pixels (`px`; values `< 1` clamp to `1`).
            element_id: Optional explicit non-empty ID; generates UUID4 hex if `None`.

        Raises:
            ValueError: If `color_bgr` is invalid or `element_id` is empty.
        """
        if element_id is not None and not str(element_id):
            raise ValueError("element_id must be non-empty when provided.")
        if len(color_bgr) != 3 or any(
            isinstance(c, bool) or not isinstance(c, (int, np.integer)) or not (0 <= int(c) <= 255)
            for c in color_bgr
        ):
            raise ValueError(f"color_bgr must be 3 ints in [0, 255], got {color_bgr!r}.")
        self.element_id: str = str(element_id) if element_id is not None else uuid.uuid4().hex
        self.color_bgr: Tuple[int, int, int] = (int(color_bgr[0]), int(color_bgr[1]), int(color_bgr[2]))
        self.thickness: int = max(1, int(thickness))

    @abstractmethod
    def translate(self, dx: float, dy: float) -> None:
        """Shift element in-place by `(dx, dy)` pixels (`px`)."""

    @abstractmethod
    def scale(self, sx: float, sy: float, anchor: Tuple[float, float]) -> None:
        """Scale element in-place by `(sx, sy)` around `anchor` (`px`); thickness stays fixed."""

    @abstractmethod
    def bbox(self) -> Tuple[float, float, float, float]:
        """Return axis-aligned bounding box `(x1, y1, x2, y2)` padded by half thickness (`px`)."""

    @abstractmethod
    def hit_points(self, max_step_px: float = DEFAULT_HIT_STEP_PX) -> List[Tuple[float, float]]:
        """Return densified `(x, y)` sample points (`px`) along the element for hit-testing."""

    @abstractmethod
    def clone(self) -> SceneElement:
        """Return a deep independent copy preserving `element_id` for Undo/Redo."""

    @abstractmethod
    def render(self, bgra_layer: np.ndarray) -> None:
        """Draw anti-aliased onto a `(H, W, 4)` uint8 BGRA layer with `alpha=255`."""

    def _bgra_color(self) -> Tuple[int, int, int, int]:
        """Return `(B, G, R, 255)` tuple for OpenCV BGRA drawing."""
        return (self.color_bgr[0], self.color_bgr[1], self.color_bgr[2], 255)
