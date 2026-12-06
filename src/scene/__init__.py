"""
src.scene - Dev 2 Module: Vector Scene Graph, Partial Segment Eraser & GoodNotes Lasso.

Branch: `feat/scene`
Tickets: [T07], [T08], [T09], [T10], [T11]
Exports:
    - [T07] SceneElement, StrokeElement, ShapeElement
Planned:
    - [T08]-[T11] SceneManager, PartialEraser, LassoController
"""

from src.scene.elements import SceneElement, ShapeElement, StrokeElement

__all__: list[str] = [
    "SceneElement",
    "StrokeElement",
    "ShapeElement",
]
