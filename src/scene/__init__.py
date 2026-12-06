"""
src.scene - Dev 2 Module: Vector Scene Graph, Partial Segment Eraser & GoodNotes Lasso.

Branch: `feat/scene`
Tickets: [T07], [T08], [T09], [T10], [T11]
Exports:
    - [T07] SceneElement, StrokeElement, ShapeElement
    - [T08] SceneManager
Planned:
    - [T09]-[T11] PartialEraser, LassoController
"""

from src.scene.elements import SceneElement, ShapeElement, StrokeElement
from src.scene.scene_manager import SceneManager

__all__: list[str] = [
    "SceneElement",
    "SceneManager",
    "ShapeElement",
    "StrokeElement",
]
