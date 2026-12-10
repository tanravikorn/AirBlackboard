"""
face_emoji.py - [T21] Optional Expression Face Emoji plugin (Dev 4).

`FaceEmojiEngine` implements `FaceEmojiProtocol` with MediaPipe `FaceLandmarker`
(`RunningMode.VIDEO`, `output_face_blendshapes=True`, `num_faces=1`):

* `process()` maps the face's blendshapes to one of seven expressions with the
  pure `map_blendshapes()` function and measures the face from its eye corners
  (`face_geometry()`).  Inference runs on every 2nd frame (`infer_every`) and
  the latest `FaceEmojiState` is reused in between, keeping hand tracking at
  45-60 FPS.
* `render()` draws the emoji with the T20 `PillowEmojiRenderer`, in place, onto
  a BGR frame or onto the BGRA emoji layer passed to `CleanCaptureExporter`.
* Graceful degradation: a missing / corrupt `models/face_landmarker.task` or a
  MediaPipe failure disables the engine with one warning that points to
  `python scripts/setup_models.py --with-face`; `process()` then returns an
  undetected state and `render()` is a no-op, so the core app is unaffected.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple, Union

import cv2
import numpy as np

from src.contracts import FaceEmojiState
from src.face.emoji_renderer import PillowEmojiRenderer
from src.face.expression_classifier import FER_MODEL_PATH, ExpressionClassifier

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH = "models/face_landmarker.task"
SETUP_HINT = "python scripts/setup_models.py --with-face"

DEFAULT_INFER_EVERY = 2
DEFAULT_EMOJI_SCALE = 1.15

# MediaPipe FaceMesh outer eye corners (subject's right / left eye).
RIGHT_EYE_OUTER = 33
LEFT_EYE_OUTER = 263
FACE_SIZE_PER_EYE_SPAN = 2.0   # face height ~ 2x the outer-eye-corner span
CENTER_DROP_PER_EYE_SPAN = 0.35  # face centre sits below the eye line

EXPRESSION_EMOJI: Dict[str, str] = {
    "surprise": "\U0001F62E",  # 😮
    "smile": "\U0001F604",     # 😄
    "wink": "\U0001F609",      # 😉
    "angry": "\U0001F620",     # 😠
    "sad": "\U0001F622",       # 😢
    "pucker": "\U0001F617",    # 😗ff
    "neutral": "\U0001F642",   # 🙂
}

# Blendshape thresholds (all comparisons are strict ">" / "<").
JAW_OPEN_MIN = 0.45
SMILE_SUM_MIN = 0.9
WINK_CLOSED_MIN = 0.55
WINK_OPEN_MAX = 0.25
BROW_DOWN_SUM_MIN = 0.85
PUCKER_MIN = 0.55
# sad score = mouthFrownLeft + mouthFrownRight + SAD_BROW_WEIGHT x browInnerUp.
# Raised inner brows alone (max 0.5) never reach the threshold; they only help a frown.
SAD_SCORE_MIN = 0.6
SAD_BROW_WEIGHT = 0.5
# Optional CNN (expression_classifier.py): smoothed P(sad) above this also means sad.
SAD_PROB_MIN = 0.45
SAD_PROB_SMOOTHING = 0.5  # EMA weight of the newest P(sad), damps single-frame flicker


def _score(scores: Mapping[str, Any], name: str) -> float:
    try:
        value = float(scores.get(name, 0.0))
    except (TypeError, ValueError):
        return 0.0
    return value if math.isfinite(value) else 0.0


def _clamp01(value: float) -> float:
    return float(min(max(value, 0.0), 1.0))


def map_blendshapes(scores: Mapping[str, Any], sad_prob: Optional[float] = None) -> Tuple[str, str, float]:
    """
    Pure blendshape -> (expression, emoji_char, confidence) mapper.

    Rules are checked in priority order; the first match wins:
    surprise (jawOpen) > smile > wink (asymmetric blink) > angry (brows down)
    > sad (mouth frown, helped by raised inner brows) > pucker > neutral.

    `sad_prob` is the optional CNN's P(sad); above `SAD_PROB_MIN` it also
    triggers sad, since blendshapes barely move on a sad face.
    """
    jaw = _score(scores, "jawOpen")
    smile = _score(scores, "mouthSmileLeft") + _score(scores, "mouthSmileRight")
    blink_l = _score(scores, "eyeBlinkLeft")
    blink_r = _score(scores, "eyeBlinkRight")
    brow = _score(scores, "browDownLeft") + _score(scores, "browDownRight")
    pucker = _score(scores, "mouthPucker")
    sad = (_score(scores, "mouthFrownLeft") + _score(scores, "mouthFrownRight")
           + SAD_BROW_WEIGHT * _score(scores, "browInnerUp"))
    cnn_sad = _score({"p": sad_prob}, "p") if sad_prob is not None else 0.0

    if jaw > JAW_OPEN_MIN:
        expr, conf = "surprise", jaw
    elif smile > SMILE_SUM_MIN:
        expr, conf = "smile", smile / 2.0
    elif (blink_l > WINK_CLOSED_MIN and blink_r < WINK_OPEN_MAX) or (
        blink_r > WINK_CLOSED_MIN and blink_l < WINK_OPEN_MAX
    ):
        expr, conf = "wink", abs(blink_l - blink_r)
    elif brow > BROW_DOWN_SUM_MIN:
        expr, conf = "angry", brow / 2.0
    elif sad > SAD_SCORE_MIN or cnn_sad > SAD_PROB_MIN:
        expr, conf = "sad", max(sad / (2.0 + SAD_BROW_WEIGHT), cnn_sad)
    elif pucker > PUCKER_MIN:
        expr, conf = "pucker", pucker
    else:
        closeness = max(jaw / JAW_OPEN_MIN, smile / SMILE_SUM_MIN,
                        brow / BROW_DOWN_SUM_MIN, sad / SAD_SCORE_MIN,
                        cnn_sad / SAD_PROB_MIN, pucker / PUCKER_MIN)
        expr, conf = "neutral", 1.0 - closeness
    return expr, EXPRESSION_EMOJI[expr], _clamp01(conf)


def face_geometry(
    landmarks_px: np.ndarray,
    frame_shape: Sequence[int],
) -> Tuple[Tuple[int, int, int, int], Tuple[float, float], float, float]:
    """
    (bbox, center_xy, face_size_px, roll_deg) from (N, 2) pixel landmarks.

    Uses the two outer eye corners, taken left-to-right on screen so the result
    is the same whether or not the frame is mirrored:
    * roll_deg = atan2(dy, dx) of the eye line in image coordinates (y down),
      so a positive roll is a clockwise tilt on screen (T20 renderer convention);
    * face_size_px = FACE_SIZE_PER_EYE_SPAN x eye span (rotation invariant);
    * center_xy = eye midpoint moved CENTER_DROP_PER_EYE_SPAN x span along the
      face's own "down" direction.
    """
    pts = np.asarray(landmarks_px, dtype=np.float64).reshape(-1, 2)
    h, w = int(frame_shape[0]), int(frame_shape[1])
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    bbox = (
        int(np.clip(math.floor(lo[0]), 0, max(w - 1, 0))),
        int(np.clip(math.floor(lo[1]), 0, max(h - 1, 0))),
        int(np.clip(math.ceil(hi[0]), 0, max(w - 1, 0))),
        int(np.clip(math.ceil(hi[1]), 0, max(h - 1, 0))),
    )

    if len(pts) > max(RIGHT_EYE_OUTER, LEFT_EYE_OUTER):
        a, b = pts[RIGHT_EYE_OUTER], pts[LEFT_EYE_OUTER]
        left, right = (a, b) if a[0] <= b[0] else (b, a)
        dx, dy = float(right[0] - left[0]), float(right[1] - left[1])
        span = math.hypot(dx, dy)
    else:
        span = 0.0
    if span < 1e-6:  # degenerate: fall back to the landmark box
        center = ((lo[0] + hi[0]) / 2.0, (lo[1] + hi[1]) / 2.0)
        return bbox, (float(center[0]), float(center[1])), float(max(hi - lo)), 0.0

    roll = math.degrees(math.atan2(dy, dx))
    ux, uy = dx / span, dy / span
    down = (-uy, ux)  # +90 deg in y-down image coordinates
    mid = ((left[0] + right[0]) / 2.0, (left[1] + right[1]) / 2.0)
    drop = CENTER_DROP_PER_EYE_SPAN * span
    center = (float(mid[0] + down[0] * drop), float(mid[1] + down[1] * drop))
    return bbox, center, float(FACE_SIZE_PER_EYE_SPAN * span), float(roll)


_UNDETECTED = FaceEmojiState(detected=False)


class FaceEmojiEngine:
    """MediaPipe FaceLandmarker blendshapes -> emoji, satisfying `FaceEmojiProtocol`."""

    def __init__(
        self,
        model_path: Union[str, Path] = DEFAULT_MODEL_PATH,
        infer_every: int = DEFAULT_INFER_EVERY,
        emoji_scale: float = DEFAULT_EMOJI_SCALE,
        renderer: Optional[PillowEmojiRenderer] = None,
        landmarker: Optional[Any] = None,
        min_detection_confidence: float = 0.5,
        min_presence_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        expression_model_path: Optional[Union[str, Path]] = FER_MODEL_PATH,
        classifier: Optional[ExpressionClassifier] = None,
    ) -> None:
        """
        `expression_model_path` (or an injected `classifier`) adds the optional
        sad-face CNN; None or a missing file means blendshape rules only. An
        injected `landmarker` skips the default CNN unless `classifier` is given.
        """
        self.infer_every = max(int(infer_every), 1)
        self._sad_prob: Optional[float] = None
        self.classifier: Optional[ExpressionClassifier] = classifier
        if classifier is None and landmarker is None and expression_model_path is not None:
            self.classifier = ExpressionClassifier(expression_model_path)
        self.emoji_scale = float(emoji_scale)
        self._renderer = renderer
        self._landmarker: Optional[Any] = None
        self._frame_index = 0
        self._last_state: FaceEmojiState = _UNDETECTED
        self._last_timestamp_ms = -1
        self.disabled_reason: Optional[str] = None
        self.model_path: Optional[Path] = None

        if landmarker is not None:  # dependency injection (tests / shared instance)
            self._landmarker = landmarker
            return

        candidate = Path(model_path)
        resolved = candidate if candidate.is_absolute() or candidate.is_file() else _REPO_ROOT / candidate
        self.model_path = resolved
        if not resolved.is_file():
            self._disable(
                f"Face emoji disabled: model not found at {resolved}. "
                f"Run `{SETUP_HINT}` to enable it."
            )
            return
        try:
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision as mp_vision

            options = mp_vision.FaceLandmarkerOptions(
                # Bytes via Python's file API so non-ASCII Windows paths work.
                base_options=mp_python.BaseOptions(model_asset_buffer=resolved.read_bytes()),
                running_mode=mp_vision.RunningMode.VIDEO,
                num_faces=1,
                output_face_blendshapes=True,
                min_face_detection_confidence=float(min_detection_confidence),
                min_face_presence_confidence=float(min_presence_confidence),
                min_tracking_confidence=float(min_tracking_confidence),
            )
            self._landmarker = mp_vision.FaceLandmarker.create_from_options(options)
        except Exception as exc:  # corrupt model, MediaPipe/runtime problems
            self._disable(
                f"Face emoji disabled: could not load {resolved} ({exc}). "
                f"Re-download it with `{SETUP_HINT} --force`."
            )

    def _disable(self, reason: str) -> None:
        self.disabled_reason = reason
        self._landmarker = None
        logger.warning(reason)

    @property
    def enabled(self) -> bool:
        return self._landmarker is not None

    @property
    def renderer(self) -> PillowEmojiRenderer:
        if self._renderer is None:  # created lazily: costs nothing when disabled
            self._renderer = PillowEmojiRenderer()
        return self._renderer

    # ---------------------------------------------------------------- process
    def _next_timestamp_ms(self, timestamp: float) -> int:
        ts = int(round(float(timestamp) * 1000.0)) if math.isfinite(float(timestamp)) else 0
        if ts <= self._last_timestamp_ms:
            ts = self._last_timestamp_ms + 1
        self._last_timestamp_ms = ts
        return ts

    def process(self, frame_bgr: np.ndarray, timestamp: float) -> FaceEmojiState:
        """Detect the face expression; runs inference on every `infer_every`-th frame."""
        if self._landmarker is None:
            return _UNDETECTED
        index = self._frame_index
        self._frame_index += 1
        if index % self.infer_every != 0:
            return self._last_state
        try:
            state = self._infer(frame_bgr, self._next_timestamp_ms(timestamp))
        except Exception as exc:  # never let the optional plugin break the frame loop
            logger.debug("Face emoji inference failed: %s", exc)
            state = _UNDETECTED
        self._last_state = state
        return state

    def _infer(self, frame_bgr: np.ndarray, timestamp_ms: int) -> FaceEmojiState:
        import mediapipe as mp

        code = cv2.COLOR_BGRA2RGB if frame_bgr.shape[2] == 4 else cv2.COLOR_BGR2RGB
        rgb = np.ascontiguousarray(cv2.cvtColor(frame_bgr, code))
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect_for_video(image, timestamp_ms)
        faces = getattr(result, "face_landmarks", None) or []
        if not faces:
            self._sad_prob = None
            return _UNDETECTED

        h, w = frame_bgr.shape[:2]
        pts = np.array([(lm.x * w, lm.y * h) for lm in faces[0]], dtype=np.float64)
        bbox, center, size, roll = face_geometry(pts, (h, w))

        shapes = getattr(result, "face_blendshapes", None) or []
        scores = {c.category_name: c.score for c in shapes[0]} if shapes else {}
        expression, emoji, confidence = map_blendshapes(scores, self._update_sad_prob(frame_bgr, pts))
        return FaceEmojiState(
            detected=True,
            bbox=bbox,
            center_xy=center,
            face_size_px=size,
            roll_deg=roll,
            expression=expression,
            emoji_char=emoji,
            confidence=confidence,
        )

    def _update_sad_prob(self, frame_bgr: np.ndarray, landmarks_px: np.ndarray) -> Optional[float]:
        """Run the optional CNN and return its EMA-smoothed P(sad), or None."""
        if self.classifier is None or not self.classifier.enabled:
            return None
        probs = self.classifier.predict(frame_bgr, landmarks_px)
        if probs is None:
            return self._sad_prob
        p = probs.get("sad", 0.0)
        prev = self._sad_prob
        self._sad_prob = p if prev is None else SAD_PROB_SMOOTHING * p + (1 - SAD_PROB_SMOOTHING) * prev
        return self._sad_prob

    # ----------------------------------------------------------------- render
    def render(self, frame_bgr: np.ndarray, state: FaceEmojiState) -> np.ndarray:
        """
        Draw the state's emoji in place onto `frame_bgr` (BGR display frame or the
        BGRA emoji layer for Clean Capture) and return it. Undetected: no-op.
        """
        if not state.detected or state.center_xy is None or not state.face_size_px > 0:
            return frame_bgr
        return self.renderer.render(
            frame_bgr, state.emoji_char, state.center_xy,
            state.face_size_px * self.emoji_scale, state.roll_deg,
        )

    def close(self) -> None:
        """Release the FaceLandmarker; safe to call more than once."""
        landmarker, self._landmarker = self._landmarker, None
        self._last_state = _UNDETECTED
        if landmarker is not None:
            try:
                landmarker.close()
            except Exception as exc:
                logger.debug("FaceLandmarker close failed: %s", exc)

    def __enter__(self) -> "FaceEmojiEngine":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()
