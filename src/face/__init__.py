"""
src.face - Dev 4 Optional Plugin: MediaPipe FaceLandmarker + HSEmotion (ONNX) + Pillow Emoji Renderer.

Branch: `feat/hsemotion`
Tickets: [T20], [T21] (+ optional HSEmotion ONNX classifier)
"""

from src.face.emoji_renderer import PillowEmojiRenderer, find_emoji_font
from src.face.face_emoji import (
    BACKEND_BLENDSHAPES,
    BACKEND_HSEMOTION,
    BACKEND_HYBRID,
    EXPRESSION_EMOJI,
    FACE_BACKENDS,
    FaceEmojiEngine,
    face_geometry,
    map_blendshape_overrides,
    map_blendshapes,
)
from src.face.hsemotion import (
    HSEMOTION_CLASSES,
    HSEMOTION_EMOJI,
    HSEmotionClassifier,
)

__all__: list[str] = [
    "BACKEND_BLENDSHAPES",
    "BACKEND_HSEMOTION",
    "BACKEND_HYBRID",
    "EXPRESSION_EMOJI",
    "FACE_BACKENDS",
    "FaceEmojiEngine",
    "HSEMOTION_CLASSES",
    "HSEMOTION_EMOJI",
    "HSEmotionClassifier",
    "PillowEmojiRenderer",
    "face_geometry",
    "find_emoji_font",
    "map_blendshape_overrides",
    "map_blendshapes",
]
