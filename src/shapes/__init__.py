"""
src.shapes - Dev 3 Module: GoodNotes Hold-to-Snap Auto-Shape Recognition Engine.

Branch: `feat/shapes`
Tickets: [T12], [T13], [T14], [T15]
Exports planned: StrokePreprocessor, ShapeRecognizer, SnapController.
"""

from __future__ import annotations

from .preprocessor import PreprocessedStroke, StrokePreprocessor, StrokeTopology

__all__: list[str] = [
    "PreprocessedStroke",
    "StrokePreprocessor",
    "StrokeTopology",
]
