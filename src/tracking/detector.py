"""
detector.py - Raw Unfiltered MediaPipe Hand Landmarker Wrapper.

Wraps `mediapipe.tasks.python.vision.HandLandmarker` in `RunningMode.VIDEO`
with ZERO internal landmark smoothing, eliminating the legacy v1 double-filtering
bug so downstream estimators (`KalmanLandmarkEstimator` or `OneEuroFilter`) receive
pure sensor measurements.

Units
-----
- `landmarks_2d`: normalized image coordinates [x, y, z]
- `landmarks_pixel`: screen coordinates [u, v] in pixels (px)
- `world_landmarks_3d`: hand-root 3D metric coordinates [X, Y, Z] in meters (m)
- `timestamp`: input frame time in seconds (s)
- `timestamp_ms`: strictly monotonic MediaPipe VIDEO timestamp in milliseconds (ms)
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
from pathlib import Path
import tempfile
import time
from typing import Any, List, Optional, Union

import cv2
import numpy as np

# Cross-platform writable matplotlib cache dir (MediaPipe imports matplotlib internally).
os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "mpl"))

import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

_NUM_HAND_LANDMARKS: int = 21
_REPO_ROOT: Path = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class RawHandDetection:
    """
    Single raw, unfiltered hand detection returned by `RawHandDetector`.

    Field ordering intentionally matches `Hand3DPose.__init__` so detections can be
    passed downstream without accidental `(landmarks_2d, landmarks_pixel)` swaps.

    Attributes
    ----------
    handedness : str
        Predicted hand label ("Right" or "Left").
    confidence : float
        Handedness classification confidence in [0.0, 1.0].
    landmarks_2d : np.ndarray
        Unfiltered normalized landmarks of shape (21, 3) with [x, y, z].
    landmarks_pixel : np.ndarray
        Unfiltered 2D screen landmarks of shape (21, 2) in pixels (px).
    world_landmarks_3d : np.ndarray
        Unfiltered 3D metric landmarks of shape (21, 3) in meters (m).
    timestamp_ms : int
        Strictly monotonic timestamp (ms) passed to MediaPipe VIDEO mode.
    """

    handedness: str
    confidence: float
    landmarks_2d: np.ndarray
    landmarks_pixel: np.ndarray
    world_landmarks_3d: np.ndarray
    timestamp_ms: int


class RawHandDetector:
    """
    Thin, zero-smoothing wrapper around MediaPipe `HandLandmarker` (`RunningMode.VIDEO`).
    """

    def __init__(
        self,
        model_path: Union[str, Path] = "models/hand_landmarker.task",
        num_hands: int = 1,
        min_detection_confidence: float = 0.5,
        min_presence_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        landmarker: Optional[Any] = None,
    ) -> None:
        """
        Parameters
        ----------
        model_path : Union[str, Path]
            Absolute path, CWD-relative path, or repository-relative path to `hand_landmarker.task`.
        num_hands : int
            Maximum number of hands to detect (default: 1).
        min_detection_confidence : float
            Minimum confidence score for initial palm detection in [0.0, 1.0].
        min_presence_confidence : float
            Minimum confidence score for hand presence in [0.0, 1.0].
        min_tracking_confidence : float
            Minimum confidence score for frame-to-frame hand tracking in [0.0, 1.0].
        landmarker : Optional[Any]
            Optional pre-built or mock landmarker (dependency injection for unit tests).
        """
        self.num_hands: int = int(num_hands)
        self._last_timestamp_ms: int = -1
        self._start_perf: float = time.perf_counter()
        self._closed: bool = False
        self._owns_landmarker: bool = landmarker is None

        if landmarker is not None:
            self.model_path: Path = Path(model_path)
            self._landmarker: Any = landmarker
            return

        candidate = Path(model_path)
        if candidate.is_absolute():
            resolved_path = candidate
        elif candidate.is_file():
            resolved_path = candidate.resolve()
        else:
            resolved_path = _REPO_ROOT / candidate

        if not resolved_path.is_file():
            raise FileNotFoundError(
                f"Hand landmarker model not found at: {resolved_path}. "
                "Run `python scripts/setup_models.py` to download it."
            )

        self.model_path = resolved_path

        # Load bytes via Python's Unicode file API so Windows non-ASCII paths work reliably.
        model_bytes = resolved_path.read_bytes()
        base_options = mp_python.BaseOptions(model_asset_buffer=model_bytes)
        options = mp_vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=mp_vision.RunningMode.VIDEO,
            num_hands=self.num_hands,
            min_hand_detection_confidence=float(min_detection_confidence),
            min_hand_presence_confidence=float(min_presence_confidence),
            min_tracking_confidence=float(min_tracking_confidence),
        )
        self._landmarker = mp_vision.HandLandmarker.create_from_options(options)

    def _compute_next_timestamp_ms(self, timestamp: Optional[float]) -> int:
        """
        Compute a strictly monotonic integer timestamp in milliseconds (ms) for
        MediaPipe VIDEO mode without mutating `_last_timestamp_ms` yet.
        """
        if timestamp is not None:
            ts_sec = float(timestamp)
            if not math.isfinite(ts_sec):
                raise ValueError(f"timestamp must be finite, got {timestamp}")
            ts_ms = int(round(ts_sec * 1000.0))
        else:
            ts_ms = int(round((time.perf_counter() - self._start_perf) * 1000.0))

        if ts_ms <= self._last_timestamp_ms:
            ts_ms = self._last_timestamp_ms + 1
        return ts_ms

    def detect(
        self,
        frame_bgr: np.ndarray,
        timestamp: Optional[float] = None,
    ) -> List[RawHandDetection]:
        """
        Run MediaPipe hand detection on a BGR frame and return raw unfiltered detections.

        Parameters
        ----------
        frame_bgr : np.ndarray
            OpenCV BGR image of shape (H, W, 3) with dtype uint8.
        timestamp : Optional[float]
            Frame timestamp in seconds (s). If omitted, uses monotonic `perf_counter()`.

        Returns
        -------
        List[RawHandDetection]
            Zero or more raw hand detections with zero internal smoothing applied.
        """
        if self._closed or self._landmarker is None:
            raise RuntimeError("Cannot call detect() after RawHandDetector.close().")

        if frame_bgr is None or frame_bgr.size == 0:
            return []
        if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
            raise ValueError(
                f"frame_bgr must have shape (H, W, 3), got {frame_bgr.shape}"
            )
        if frame_bgr.dtype != np.uint8:
            raise ValueError(
                f"frame_bgr must have dtype uint8, got {frame_bgr.dtype}"
            )

        timestamp_ms = self._compute_next_timestamp_ms(timestamp)

        height, width, _ = frame_bgr.shape
        frame_rgb = np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

        result = self._landmarker.detect_for_video(mp_image, timestamp_ms)
        # Commit timestamp only after inference succeeds so failures don't advance state.
        self._last_timestamp_ms = timestamp_ms

        if not result.hand_landmarks:
            return []

        detections: List[RawHandDetection] = []
        world_hands = result.hand_world_landmarks or []
        handedness_list = result.handedness or []

        for hand_idx, raw_2d in enumerate(result.hand_landmarks):
            if hand_idx >= len(world_hands):
                continue
            raw_3d = world_hands[hand_idx]
            if len(raw_2d) != _NUM_HAND_LANDMARKS or len(raw_3d) != _NUM_HAND_LANDMARKS:
                continue

            handedness_str = "Right"
            confidence = 0.0
            if hand_idx < len(handedness_list) and handedness_list[hand_idx]:
                top_cat = handedness_list[hand_idx][0]
                if top_cat.category_name:
                    handedness_str = str(top_cat.category_name)
                if top_cat.score is not None:
                    confidence = float(top_cat.score)

            arr_2d = np.empty((_NUM_HAND_LANDMARKS, 3), dtype=np.float64)
            arr_pixel = np.empty((_NUM_HAND_LANDMARKS, 2), dtype=np.float64)
            arr_3d = np.empty((_NUM_HAND_LANDMARKS, 3), dtype=np.float64)

            for i in range(_NUM_HAND_LANDMARKS):
                nx = float(raw_2d[i].x)
                ny = float(raw_2d[i].y)
                nz = float(raw_2d[i].z)
                arr_2d[i, 0] = nx
                arr_2d[i, 1] = ny
                arr_2d[i, 2] = nz
                arr_pixel[i, 0] = nx * width
                arr_pixel[i, 1] = ny * height

                arr_3d[i, 0] = float(raw_3d[i].x)
                arr_3d[i, 1] = float(raw_3d[i].y)
                arr_3d[i, 2] = float(raw_3d[i].z)

            detections.append(
                RawHandDetection(
                    handedness=handedness_str,
                    confidence=confidence,
                    landmarks_2d=arr_2d,
                    landmarks_pixel=arr_pixel,
                    world_landmarks_3d=arr_3d,
                    timestamp_ms=timestamp_ms,
                )
            )

        return detections

    def detect_primary(
        self,
        frame_bgr: np.ndarray,
        timestamp: Optional[float] = None,
    ) -> Optional[RawHandDetection]:
        """Convenience helper returning the first detected hand or None."""
        detections = self.detect(frame_bgr, timestamp=timestamp)
        return detections[0] if detections else None

    def close(self) -> None:
        """Release underlying MediaPipe `HandLandmarker` resources safely."""
        if self._closed:
            return
        self._closed = True
        landmarker = self._landmarker
        self._landmarker = None
        if landmarker is not None and self._owns_landmarker:
            close_fn = getattr(landmarker, "close", None)
            if callable(close_fn):
                close_fn()

    def __enter__(self) -> RawHandDetector:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()
