"""
hsemotion.py - Optional HSEmotion (ONNX) 8-class facial emotion classifier.

Runs EfficientNet-B0 (`enet_b0_8_best_vgaf.onnx`) via `onnxruntime` on cropped
face bounding boxes supplied by MediaPipe FaceLandmarker, with ImageNet
normalization, numerically stable softmax, and exponential moving average (EMA)
smoothing across frames.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import cv2
import numpy as np

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_HSEMOTION_MODEL_PATH = "models/enet_b0_8_best_vgaf.onnx"
HSEMOTION_SETUP_HINT = "python scripts/setup_models.py --with-hsemotion"

HSEMOTION_CLASSES: Tuple[str, ...] = (
    "anger",
    "contempt",
    "disgust",
    "fear",
    "happiness",
    "neutral",
    "sadness",
    "surprise",
)

HSEMOTION_EMOJI: Dict[str, str] = {
    "anger": "\U0001F620",      # 😠
    "contempt": "\U0001F612",   # 😒
    "disgust": "\U0001F922",    # 🤢
    "fear": "\U0001F628",       # 😨
    "happiness": "\U0001F604",  # 😄
    "neutral": "\U0001F642",    # 🙂
    "sadness": "\U0001F622",    # 😢
    "surprise": "\U0001F62E",   # 😮
}

_INPUT_SIZE = 224
_MIN_CROP_PX = 4
_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def crop_face(
    frame_bgr: np.ndarray,
    bbox: Tuple[int, int, int, int],
    pad_ratio: float = 0.15,
) -> Optional[np.ndarray]:
    """Crop a face region with symmetric padding, clamped to frame bounds.

    Args:
        frame_bgr: Source BGR or BGRA image with shape `(H, W, 3|4)`.
        bbox: Face bounding box `(x1, y1, x2, y2)` in pixels (`px`).
        pad_ratio: Fractional margin added on each side relative to box size.

    Returns:
        Cropped image view, or `None` if input is invalid or crop is smaller
        than `4 px` in either dimension.
    """
    if frame_bgr is None or frame_bgr.ndim != 3 or frame_bgr.shape[2] not in (3, 4):
        return None
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = (int(v) for v in bbox)
    if x2 <= x1 or y2 <= y1:
        return None

    pad = max(0.0, float(pad_ratio))
    pad_x = (x2 - x1) * pad
    pad_y = (y2 - y1) * pad
    cx1 = max(0, int(math.floor(x1 - pad_x)))
    cy1 = max(0, int(math.floor(y1 - pad_y)))
    cx2 = min(w, int(math.ceil(x2 + pad_x)))
    cy2 = min(h, int(math.ceil(y2 + pad_y)))
    if (cx2 - cx1) < _MIN_CROP_PX or (cy2 - cy1) < _MIN_CROP_PX:
        return None
    return frame_bgr[cy1:cy2, cx1:cx2]


def preprocess_face(face_bgr: np.ndarray, input_size: int = _INPUT_SIZE) -> np.ndarray:
    """Resize and ImageNet-normalize a BGR/BGRA face crop into NCHW float32.

    Args:
        face_bgr: Cropped BGR or BGRA image with shape `(H, W, 3|4)`.
        input_size: Square spatial resolution expected by the ONNX model (`px`).

    Returns:
        Contiguous `float32` tensor with shape `(1, 3, input_size, input_size)`.
    """
    if face_bgr.ndim != 3 or face_bgr.shape[2] not in (3, 4):
        raise ValueError(f"Expected BGR/BGRA image, got shape {face_bgr.shape}")
    size = int(input_size)
    if size <= 0:
        raise ValueError(f"input_size must be positive, got {input_size}")

    code = cv2.COLOR_BGRA2RGB if face_bgr.shape[2] == 4 else cv2.COLOR_BGR2RGB
    rgb = cv2.cvtColor(face_bgr, code)
    shrinking = face_bgr.shape[0] > size or face_bgr.shape[1] > size
    interp = cv2.INTER_AREA if shrinking else cv2.INTER_LINEAR
    resized = cv2.resize(rgb, (size, size), interpolation=interp)

    normalized = (resized.astype(np.float32) / 255.0 - _IMAGENET_MEAN) / _IMAGENET_STD
    nchw = np.transpose(normalized, (2, 0, 1))[np.newaxis, ...]
    return np.ascontiguousarray(nchw, dtype=np.float32)


def softmax_logits(logits: np.ndarray) -> np.ndarray:
    """Compute numerically stable softmax probabilities from 1D logits.

    Args:
        logits: Raw model logits array.

    Returns:
        1D `float32` probability vector summing to `1.0`. Non-finite inputs
        yield a uniform distribution.
    """
    arr = np.asarray(logits, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        raise ValueError("logits must not be empty")
    if not np.all(np.isfinite(arr)):
        return np.full(arr.size, 1.0 / arr.size, dtype=np.float32)
    shifted = arr - np.max(arr)
    exp_vals = np.exp(shifted)
    total = float(np.sum(exp_vals))
    if not math.isfinite(total) or total <= 0.0:
        return np.full(arr.size, 1.0 / arr.size, dtype=np.float32)
    return (exp_vals / total).astype(np.float32)


def map_hsemotion_probs(probs: Sequence[float]) -> Tuple[str, str, float]:
    """Map an 8-class HSEmotion probability vector to `(expression, emoji, conf)`.

    Args:
        probs: Length-8 sequence aligned with `HSEMOTION_CLASSES`.

    Returns:
        Tuple `(expression_name, emoji_char, confidence)` where `confidence` is
        clamped to `[0.0, 1.0]`.
    """
    arr = np.asarray(probs, dtype=np.float64).reshape(-1)
    if arr.size != len(HSEMOTION_CLASSES):
        raise ValueError(f"Expected {len(HSEMOTION_CLASSES)} probabilities, got {arr.size}")
    if not np.all(np.isfinite(arr)):
        return "neutral", HSEMOTION_EMOJI["neutral"], 0.0
    idx = int(np.argmax(arr))
    expr = HSEMOTION_CLASSES[idx]
    conf = float(min(max(arr[idx], 0.0), 1.0))
    return expr, HSEMOTION_EMOJI[expr], conf


class HSEmotionClassifier:
    """ONNX Runtime wrapper for HSEmotion 8-class facial emotion recognition.

    Attributes:
        model_path: Resolved path to the `.onnx` weights file (if loaded from disk).
        ema_alpha: Weight (`0 < alpha <= 1`) for the newest frame probability in EMA.
        pad_ratio: Fractional face bbox padding ratio applied before cropping.
        disabled_reason: Diagnostic message when initialization failed, else `None`.
    """

    def __init__(
        self,
        model_path: Union[str, Path] = DEFAULT_HSEMOTION_MODEL_PATH,
        ema_alpha: float = 0.45,
        pad_ratio: float = 0.15,
        session: Optional[Any] = None,
    ) -> None:
        self.ema_alpha = float(min(max(ema_alpha, 0.05), 1.0))
        self.pad_ratio = max(0.0, float(pad_ratio))
        self._session: Optional[Any] = None
        self._input_name = "input"
        self._output_index = 0
        self._ema_probs: Optional[np.ndarray] = None
        self.disabled_reason: Optional[str] = None
        self.model_path: Optional[Path] = None

        if session is not None:
            self._session = session
            self._configure_io(session)
            return

        candidate = Path(model_path)
        resolved = candidate if candidate.is_absolute() or candidate.is_file() else _REPO_ROOT / candidate
        self.model_path = resolved
        if not resolved.is_file():
            self._disable(
                f"HSEmotion disabled: model not found at {resolved}. "
                f"Run `{HSEMOTION_SETUP_HINT}` to enable it."
            )
            return

        try:
            import onnxruntime as ort

            sess = ort.InferenceSession(str(resolved), providers=["CPUExecutionProvider"])
            self._session = sess
            self._configure_io(sess)
        except Exception as exc:
            self._disable(
                f"HSEmotion disabled: could not load {resolved} ({exc}). "
                f"Re-download with `{HSEMOTION_SETUP_HINT} --force`."
            )

    def _configure_io(self, session: Any) -> None:
        inputs = session.get_inputs() if hasattr(session, "get_inputs") else []
        if inputs:
            self._input_name = str(inputs[0].name)
        outputs = session.get_outputs() if hasattr(session, "get_outputs") else []
        if outputs:
            self._output_index = len(outputs) - 1
            for idx, out in enumerate(outputs):
                shape = getattr(out, "shape", None)
                if shape and shape[-1] == len(HSEMOTION_CLASSES):
                    self._output_index = idx
                    break

    def _disable(self, reason: str) -> None:
        self.disabled_reason = reason
        self._session = None
        logger.warning(reason)

    @property
    def enabled(self) -> bool:
        """Whether the ONNX session is loaded and ready for inference."""
        return self._session is not None

    def reset(self) -> None:
        """Clear temporal EMA smoothing state."""
        self._ema_probs = None

    def predict(
        self,
        frame_bgr: np.ndarray,
        bbox: Tuple[int, int, int, int],
    ) -> Optional[Tuple[str, str, float]]:
        """Predict smoothed `(expression, emoji_char, confidence)` from a face bbox.

        Args:
            frame_bgr: Full BGR or BGRA camera frame (`(H, W, 3|4)`).
            bbox: Detected face bounding box `(x1, y1, x2, y2)` in pixels.

        Returns:
            `(expression, emoji_char, confidence)` tuple, or `None` if disabled,
            the crop is degenerate, or inference fails.
        """
        if self._session is None:
            return None
        crop = crop_face(frame_bgr, bbox, pad_ratio=self.pad_ratio)
        if crop is None:
            return None

        try:
            tensor = preprocess_face(crop, input_size=_INPUT_SIZE)
            outputs = self._session.run(None, {self._input_name: tensor})
            raw = outputs[self._output_index] if outputs else None
        except Exception as exc:
            logger.debug("HSEmotion inference failed: %s", exc)
            return None

        if raw is None:
            return None
        logits = np.asarray(raw, dtype=np.float32).reshape(-1)
        if logits.size != len(HSEMOTION_CLASSES) or not np.all(np.isfinite(logits)):
            return None

        probs = softmax_logits(logits)
        if self._ema_probs is None:
            self._ema_probs = probs
        else:
            a = self.ema_alpha
            self._ema_probs = (a * probs + (1.0 - a) * self._ema_probs).astype(np.float32)
        return map_hsemotion_probs(self._ema_probs)

    def close(self) -> None:
        """Release the ONNX session and reset smoothing state."""
        self._session = None
        self._ema_probs = None
