"""
src.scene.elements - Lossless vector primitives for AirBlackboard v2.

Exports:
    SceneElement: Abstract vector element base class.
    StrokeElement: Freehand floating-point polyline stroke.
    ShapeElement: Snapped geometric primitive (`LINE`, `TRIANGLE`, `RECTANGLE`, `CIRCLE`, `ELLIPSE`).
"""

from src.scene.elements.base import (
    DEFAULT_HIT_STEP_PX,
    MAX_HIT_POINTS,
    MIN_ELLIPSE_HIT_POINTS,
    SceneElement,
)
from src.scene.elements.shape import ShapeElement
from src.scene.elements.stroke import StrokeElement

__all__: list[str] = [
    "DEFAULT_HIT_STEP_PX",
    "MAX_HIT_POINTS",
    "MIN_ELLIPSE_HIT_POINTS",
    "SceneElement",
    "ShapeElement",
    "StrokeElement",
]
