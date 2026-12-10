"""
src.shapes - Dev 3 Module: GoodNotes Hold-to-Snap Auto-Shape Recognition Engine.

Branch: `feat/shapes`
Tickets: [T12], [T13], [T14], [T15]
Exports: CandidateDebug, ClosedShapeProbs, PreprocessedStroke, ShapeDebugInfo,
         ShapeMLClassifier, ShapeRecognizer, SnapController, SnapState,
         StrokePreprocessor, StrokeTopology, draw_shape_debug_card,
         format_shape_debug_line.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .debug_view import (
    CandidateDebug,
    ShapeDebugInfo,
    draw_shape_debug_card,
    format_shape_debug_line,
)
from .ml_classifier import ClosedShapeProbs, ShapeMLClassifier
from .preprocessor import PreprocessedStroke, StrokePreprocessor, StrokeTopology
from .snap_controller import SnapController, SnapState

if TYPE_CHECKING:
    from .recognizer import ShapeRecognizer

__all__: list[str] = [
    "CandidateDebug",
    "ClosedShapeProbs",
    "PreprocessedStroke",
    "ShapeDebugInfo",
    "ShapeMLClassifier",
    "ShapeRecognizer",
    "SnapController",
    "SnapState",
    "StrokePreprocessor",
    "StrokeTopology",
    "draw_shape_debug_card",
    "format_shape_debug_line",
]


def __getattr__(name: str) -> Any:
    """Lazily load `ShapeRecognizer` so importing `StrokePreprocessor` keeps zero OpenCV overhead."""
    if name == "ShapeRecognizer":
        from .recognizer import ShapeRecognizer

        return ShapeRecognizer
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
