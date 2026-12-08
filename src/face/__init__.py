"""
src.face - Dev 4 Optional Plugin: MediaPipe FaceLandmarker Blendshapes + Pillow Emoji Renderer.

Branch: `feat/ui-face-capture`
Tickets: [T20], [T21]
Exports planned: FaceEmojiEngine ([T21]).
"""

from src.face.emoji_renderer import PillowEmojiRenderer, find_emoji_font

__all__: list[str] = ["PillowEmojiRenderer", "find_emoji_font"]
