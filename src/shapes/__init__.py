"""
src.shapes - Dev 3 Module: GoodNotes Hold-to-Snap Auto-Shape Recognition Engine.

Branch: `feat/shapes`
Tickets: [T12], [T13], [T14], [T15]
Exports: PreprocessedStroke, StrokePreprocessor, StrokeTopology, ShapeRecognizer,
         SnapController, SnapState.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .preprocessor import PreprocessedStroke, StrokePreprocessor, StrokeTopology
from .snap_controller import SnapController, SnapState

if TYPE_CHECKING:
    from .recognizer import ShapeRecognizer

__all__: list[str] = [
    "PreprocessedStroke",
    "ShapeRecognizer",
    "SnapController",
    "SnapState",
    "StrokePreprocessor",
    "StrokeTopology",
]


def __getattr__(name: str) -> Any:
    """Lazily load `ShapeRecognizer` so importing `StrokePreprocessor` keeps zero OpenCV overhead."""
    if name == "ShapeRecognizer":
        from .recognizer import ShapeRecognizer

        return ShapeRecognizer
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
