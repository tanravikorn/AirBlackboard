"""
src.face - Dev 4 Optional Plugin: MediaPipe FaceLandmarker Blendshapes + Pillow Emoji Renderer.

Branch: `feat/ui-face-capture`
Tickets: [T20], [T21] (+ optional sad-face CNN, expression_classifier.py)
"""

from src.face.emoji_renderer import PillowEmojiRenderer, find_emoji_font
from src.face.expression_classifier import ExpressionClassifier
from src.face.face_emoji import (
    EXPRESSION_EMOJI,
    FaceEmojiEngine,
    face_geometry,
    map_blendshapes,
)

__all__: list[str] = [
    "EXPRESSION_EMOJI",
    "ExpressionClassifier",
    "FaceEmojiEngine",
    "PillowEmojiRenderer",
    "face_geometry",
    "find_emoji_font",
    "map_blendshapes",
]
