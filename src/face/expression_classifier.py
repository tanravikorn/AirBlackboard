"""
expression_classifier.py - optional CNN facial-expression classifier (Dev 4).

MediaPipe blendshapes describe smile / jaw / blink / pucker well, but a sad face
moves them very little, so the blendshape rules miss most sad faces. This module
adds OpenCV Zoo's MobileFaceNet expression model (4.8 MB ONNX, Apache-2.0,
https://huggingface.co/opencv/facial_expression_recognition), run with
`cv2.dnn`, so no new dependency is needed:

* `five_points()` picks eye centres, nose tip and mouth corners out of the 478
  FaceLandmarker points the face engine already has (no second face detector);
* `align_face()` warps them onto the standard 112x112 ArcFace template;
* `ExpressionClassifier.predict()` returns softmax probabilities for the
  model's 7 classes (~3 ms on a laptop CPU).

A missing or unreadable model just leaves the classifier disabled; the face
engine then falls back to blendshape rules only.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Optional, Union

import cv2
import numpy as np

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parents[2]
FER_MODEL_PATH = "models/facial_expression_recognition_mobilefacenet_2022july.onnx"
FER_MODEL_URL = (
    "https://huggingface.co/opencv/facial_expression_recognition/resolve/main/"
    "facial_expression_recognition_mobilefacenet_2022july.onnx"
)
FER_LABELS = ("angry", "disgust", "fearful", "happy", "neutral", "sad", "surprised")
FER_INPUT_SIZE = 112

# ArcFace 112x112 template, in image order: left eye, right eye, nose tip,
# left mouth corner, right mouth corner (left / right = on screen).
ARCFACE_TEMPLATE = np.array(
    [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
     [41.5493, 92.3655], [70.7299, 92.2041]],
    dtype=np.float32,
)

# MediaPipe FaceMesh indices.
_EYE_A = (33, 133)    # one eye's outer / inner corner
_EYE_B = (362, 263)   # the other eye's inner / outer corner
_NOSE_TIP = 1
_MOUTH_CORNERS = (61, 291)


def five_points(landmarks_px: np.ndarray) -> Optional[np.ndarray]:
    """(5, 2) float32 alignment points from (N>=478, 2) pixel landmarks, else None.

    Pairs are ordered by screen x, so mirrored and unmirrored frames both match
    the template.
    """
    pts = np.asarray(landmarks_px, dtype=np.float64).reshape(-1, 2)
    if len(pts) <= max(_EYE_B + _MOUTH_CORNERS):
        return None
    eyes = sorted((pts[list(_EYE_A)].mean(axis=0), pts[list(_EYE_B)].mean(axis=0)), key=lambda p: p[0])
    mouth = sorted((pts[_MOUTH_CORNERS[0]], pts[_MOUTH_CORNERS[1]]), key=lambda p: p[0])
    out = np.array([eyes[0], eyes[1], pts[_NOSE_TIP], mouth[0], mouth[1]], dtype=np.float32)
    return out if np.isfinite(out).all() else None


def align_face(frame_bgr: np.ndarray, pts5: np.ndarray) -> Optional[np.ndarray]:
    """112x112 BGR face crop aligned to `ARCFACE_TEMPLATE` (similarity transform)."""
    matrix, _ = cv2.estimateAffinePartial2D(
        np.asarray(pts5, np.float32), ARCFACE_TEMPLATE, method=cv2.LMEDS
    )
    if matrix is None:
        return None
    src = frame_bgr[..., :3] if frame_bgr.ndim == 3 and frame_bgr.shape[2] == 4 else frame_bgr
    return cv2.warpAffine(src, matrix, (FER_INPUT_SIZE, FER_INPUT_SIZE),
                          flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _softmax(x: np.ndarray) -> np.ndarray:
    z = np.asarray(x, dtype=np.float64).ravel()
    z = np.exp(z - z.max())
    return z / z.sum()


class ExpressionClassifier:
    """OpenCV Zoo MobileFaceNet FER model; `predict()` -> {label: probability}."""

    def __init__(self, model_path: Union[str, Path] = FER_MODEL_PATH, net: Optional[Any] = None) -> None:
        self._net: Optional[Any] = net
        self.disabled_reason: Optional[str] = None
        if net is not None:
            return
        candidate = Path(model_path)
        resolved = candidate if candidate.is_absolute() or candidate.is_file() else _REPO_ROOT / candidate
        if not resolved.is_file():
            self.disabled_reason = f"expression model not found at {resolved} (download: {FER_MODEL_URL})"
            logger.info("Sad-face CNN disabled: %s", self.disabled_reason)
            return
        try:
            # Bytes via Python's file API so non-ASCII Windows paths work.
            buf = np.frombuffer(resolved.read_bytes(), dtype=np.uint8)
            self._net = cv2.dnn.readNetFromONNX(buf)
        except Exception as exc:
            self.disabled_reason = f"could not load {resolved} ({exc})"
            logger.warning("Sad-face CNN disabled: %s", self.disabled_reason)

    @property
    def enabled(self) -> bool:
        return self._net is not None

    @staticmethod
    def blob(face_112_bgr: np.ndarray) -> np.ndarray:
        """NCHW float32 blob: RGB, scaled to [-1, 1] (the model's training normalisation)."""
        rgb = cv2.cvtColor(face_112_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
        return cv2.dnn.blobFromImage((rgb / 255.0 - 0.5) / 0.5)

    def predict(self, frame_bgr: np.ndarray, landmarks_px: np.ndarray) -> Optional[Dict[str, float]]:
        """Class probabilities for the face, or None (disabled / bad landmarks / failure)."""
        if self._net is None:
            return None
        pts5 = five_points(landmarks_px)
        if pts5 is None:
            return None
        face = align_face(frame_bgr, pts5)
        if face is None:
            return None
        try:
            self._net.setInput(self.blob(face))
            probs = _softmax(self._net.forward())
        except Exception as exc:  # never break the frame loop
            logger.debug("Expression CNN failed: %s", exc)
            return None
        if probs.size != len(FER_LABELS) or not np.isfinite(probs).all():
            return None
        return {label: float(p) for label, p in zip(FER_LABELS, probs)}
