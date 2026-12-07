"""
src.scene - Dev 2 Module: Vector Scene Graph, Partial Segment Eraser & GoodNotes Lasso.

Branch: `feat/scene`
Tickets: [T07], [T08], [T09], [T10], [T11]
Exports:
    - [T07] SceneElement, StrokeElement, ShapeElement
    - [T08] SceneManager
    - [T09] PartialEraser
    - [T10] LassoController, LassoState
"""

from src.scene.elements import SceneElement, ShapeElement, StrokeElement
from src.scene.eraser import PartialEraser
from src.scene.lasso import LassoController, LassoState
from src.scene.scene_manager import SceneManager

__all__: list[str] = [
    "LassoController",
    "LassoState",
    "PartialEraser",
    "SceneElement",
    "SceneManager",
    "ShapeElement",
    "StrokeElement",
]
