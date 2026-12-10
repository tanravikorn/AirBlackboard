"""Unit and smoke tests for optional HSEmotion (ONNX) emotion backend."""

from __future__ import annotations

import logging
import math
import os
from types import SimpleNamespace
from typing import List

import numpy as np
import pytest

from run import AirBlackboardApp
from src.contracts import HandTrackingFrame, PinchState, TrackerMode, TrackingStatus
from src.face import (
    BACKEND_BLENDSHAPES,
    BACKEND_HSEMOTION,
    BACKEND_HYBRID,
    EXPRESSION_EMOJI,
    HSEMOTION_CLASSES,
    HSEMOTION_EMOJI,
    FaceEmojiEngine,
    HSEmotionClassifier,
    PillowEmojiRenderer,
    map_blendshape_overrides,
)
import src.face.hsemotion as hsemotion_module
from src.face.hsemotion import (
    crop_face,
    map_hsemotion_probs,
    preprocess_face,
    softmax_logits,
)

HSEMOTION_MODEL = "models/enet_b0_8_best_vgaf.onnx"


class _FakeOnnxSession:
    """Minimal mock mimicking `onnxruntime.InferenceSession`."""

    def __init__(self, logits_sequence: List[np.ndarray]) -> None:
        self.logits_sequence = list(logits_sequence)
        self.calls: List[np.ndarray] = []

    def get_inputs(self):
        return [SimpleNamespace(name="input", shape=["batch", 3, 224, 224])]

    def get_outputs(self):
        return [SimpleNamespace(name="output", shape=["batch", 8])]

    def run(self, output_names, feed_dict):
        tensor = feed_dict["input"]
        self.calls.append(tensor)
        idx = min(len(self.calls) - 1, len(self.logits_sequence) - 1)
        return [self.logits_sequence[idx]]


class _FakeFaceLandmarker:
    def __init__(self, points=None, scores=None) -> None:
        self.points = points
        self.scores = scores or {}
        self.closed = False

    def detect_for_video(self, image, timestamp_ms):
        if self.points is None:
            return SimpleNamespace(face_landmarks=[], face_blendshapes=[])
        h, w = image.height, image.width
        lms = [SimpleNamespace(x=x / w, y=y / h, z=0.0) for x, y in self.points]
        cats = [SimpleNamespace(category_name=k, score=v) for k, v in self.scores.items()]
        return SimpleNamespace(face_landmarks=[lms], face_blendshapes=[cats])

    def close(self) -> None:
        self.closed = True


def _face_points(center=(320.0, 240.0), eye_span=100.0, n=478) -> np.ndarray:
    cx, cy = center
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    pts = np.stack([cx + 0.75 * eye_span * np.cos(t), cy + 0.15 * eye_span + eye_span * np.sin(t)], 1)
    half = eye_span / 2.0
    pts[33] = (cx - half, cy)
    pts[263] = (cx + half, cy)
    return pts


class _StubPipeline:
    mode = TrackerMode.KALMAN

    def process(self, frame_bgr, timestamp):
        return HandTrackingFrame(
            timestamp=timestamp,
            pose=None,
            pinch_state=PinchState.HOVER,
            cursor_xy=None,
            pinch_progress=0.0,
            is_eraser_gesture=False,
            tracking_status=TrackingStatus.LOST,
            tracker_mode=self.mode,
            dwell_duration_sec=0.0,
        )

    def close(self) -> None:
        pass


# ---------------------------------------------------------------------------
# Crop & preprocess
# ---------------------------------------------------------------------------


def test_crop_face_pads_and_clamps_to_frame() -> None:
    frame = np.zeros((100, 120, 3), dtype=np.uint8)
    crop = crop_face(frame, (20, 20, 60, 60), pad_ratio=0.15)
    assert crop is not None
    # width=40, pad=6 -> [14, 66) => 52 px
    assert crop.shape == (52, 52, 3)

    edge_crop = crop_face(frame, (2, 3, 22, 23), pad_ratio=0.5)
    assert edge_crop is not None
    # Clamped at x=0, y=0; x2=22+10=32, y2=23+10=33
    assert edge_crop.shape == (33, 32, 3)


def test_crop_face_handles_degenerate_and_bgra() -> None:
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    assert crop_face(frame, (50, 50, 50, 80)) is None
    assert crop_face(frame, (10, 10, 12, 12), pad_ratio=0.0) is None
    assert crop_face(frame, (-20, -20, -5, -5)) is None

    bgra = np.full((80, 80, 4), 255, dtype=np.uint8)
    crop = crop_face(bgra, (10, 10, 50, 50), pad_ratio=0.0)
    assert crop is not None and crop.shape == (40, 40, 4)
    tensor = preprocess_face(crop)
    assert tensor.shape == (1, 3, 224, 224)


def test_preprocess_face_shape_dtype_and_imagenet_norm() -> None:
    # Pure BGR red pixel -> RGB (255, 0, 0) -> float [1.0, 0.0, 0.0]
    bgr = np.zeros((100, 100, 3), dtype=np.uint8)
    bgr[..., 2] = 255  # BGR red channel
    tensor = preprocess_face(bgr)

    assert tensor.shape == (1, 3, 224, 224)
    assert tensor.dtype == np.float32
    assert tensor.flags["C_CONTIGUOUS"]
    assert tensor[0, 0, 112, 112] == pytest.approx((1.0 - 0.485) / 0.229, abs=1e-4)
    assert tensor[0, 1, 112, 112] == pytest.approx((0.0 - 0.456) / 0.224, abs=1e-4)
    assert tensor[0, 2, 112, 112] == pytest.approx((0.0 - 0.406) / 0.225, abs=1e-4)


# ---------------------------------------------------------------------------
# Softmax & mapping
# ---------------------------------------------------------------------------


def test_softmax_logits_stability_and_nan_safety() -> None:
    probs = softmax_logits(np.array([1000.0, 1002.0, 999.0, 998.0, 997.0, 996.0, 995.0, 994.0]))
    assert probs.dtype == np.float32
    assert probs.shape == (8,)
    assert float(probs.sum()) == pytest.approx(1.0, abs=1e-5)
    assert int(np.argmax(probs)) == 1

    nan_probs = softmax_logits(np.array([np.nan, 1.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    assert np.all(np.isfinite(nan_probs))
    assert float(nan_probs.sum()) == pytest.approx(1.0, abs=1e-5)


@pytest.mark.parametrize(
    "idx,expected_expr,expected_emoji",
    [
        (0, "anger", "\U0001F620"),
        (1, "contempt", "\U0001F612"),
        (2, "disgust", "\U0001F922"),
        (3, "fear", "\U0001F628"),
        (4, "happiness", "\U0001F604"),
        (5, "neutral", "\U0001F642"),
        (6, "sadness", "\U0001F622"),
        (7, "surprise", "\U0001F62E"),
    ],
)
def test_map_hsemotion_probs_all_eight_classes(idx, expected_expr, expected_emoji) -> None:
    probs = [0.01] * 8
    probs[idx] = 0.93
    expr, emoji, conf = map_hsemotion_probs(probs)
    assert expr == expected_expr
    assert emoji == expected_emoji
    assert conf == pytest.approx(0.93, abs=1e-6)


# ---------------------------------------------------------------------------
# Classifier EMA smoothing & graceful degradation
# ---------------------------------------------------------------------------


def test_classifier_predict_ema_smoothing_and_reset() -> None:
    sad_logits = np.array([[-5.0, -5.0, -5.0, -5.0, -5.0, -5.0, 8.0, -5.0]], dtype=np.float32)
    happy_logits = np.array([[-5.0, -5.0, -5.0, -5.0, 8.0, -5.0, -5.0, -5.0]], dtype=np.float32)
    sess = _FakeOnnxSession([sad_logits, happy_logits, happy_logits])
    clf = HSEmotionClassifier(ema_alpha=0.45, session=sess)
    assert clf.enabled

    frame = np.full((240, 320, 3), 120, dtype=np.uint8)
    bbox = (80, 40, 220, 180)

    expr1, emoji1, conf1 = clf.predict(frame, bbox)
    assert expr1 == "sadness" and emoji1 == HSEMOTION_EMOJI["sadness"]
    assert conf1 > 0.99

    # Single spike to happiness: 0.45 < 0.55 so sadness still leads after 1 frame
    expr2, _, _ = clf.predict(frame, bbox)
    assert expr2 == "sadness"

    # Second consecutive happy frame flips EMA smoothly to happiness
    expr3, emoji3, _ = clf.predict(frame, bbox)
    assert expr3 == "happiness" and emoji3 == HSEMOTION_EMOJI["happiness"]

    # After reset, first frame takes immediate value again
    clf.reset()
    sess.logits_sequence = [sad_logits]
    sess.calls.clear()
    expr_reset, _, _ = clf.predict(frame, bbox)
    assert expr_reset == "sadness"


def test_missing_onnx_model_degrades_gracefully(caplog) -> None:
    with caplog.at_level(logging.WARNING, logger=hsemotion_module.__name__):
        clf = HSEmotionClassifier(model_path="definitely/missing/enet.onnx")
    assert clf.enabled is False
    assert clf.disabled_reason is not None
    assert "setup_models.py --with-hsemotion" in clf.disabled_reason
    assert "setup_models.py --with-hsemotion" in caplog.text
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    assert clf.predict(frame, (10, 10, 60, 60)) is None


# ---------------------------------------------------------------------------
# FaceEmojiEngine & run.py integration
# ---------------------------------------------------------------------------


def test_face_engine_switches_backends_and_resets_ema_on_lost_face() -> None:
    sad_logits = np.array([[-5.0, -5.0, -5.0, -5.0, -5.0, -5.0, 8.0, -5.0]], dtype=np.float32)
    sess = _FakeOnnxSession([sad_logits])
    clf = HSEmotionClassifier(session=sess)
    pts = _face_points()
    landmarker = _FakeFaceLandmarker(points=pts, scores={"mouthSmileLeft": 0.7, "mouthSmileRight": 0.7})

    engine = FaceEmojiEngine(
        landmarker=landmarker,
        infer_every=1,
        renderer=PillowEmojiRenderer(font_path="missing.ttf"),
        backend=BACKEND_HSEMOTION,
        hsemotion_classifier=clf,
    )
    frame = np.full((480, 640, 3), 80, dtype=np.uint8)

    assert engine.backend == BACKEND_HSEMOTION
    st_hse = engine.process(frame, 0.1)
    assert st_hse.detected and st_hse.expression == "sadness"
    assert st_hse.emoji_char == HSEMOTION_EMOJI["sadness"]

    # Cycle hsemotion -> hybrid -> blendshapes -> hsemotion
    active, ok = engine.cycle_backend()
    assert ok and active == BACKEND_HYBRID
    st_hyb = engine.process(frame, 0.15)
    assert st_hyb.detected and st_hyb.expression == "sadness"  # smile is not an override

    active, ok = engine.cycle_backend()
    assert ok and active == BACKEND_BLENDSHAPES
    st_mp = engine.process(frame, 0.2)
    assert st_mp.detected and st_mp.expression == "smile"
    assert st_mp.emoji_char == EXPRESSION_EMOJI["smile"]

    # Switch back to hsemotion, then lose face -> EMA resets
    active, ok = engine.cycle_backend()
    assert ok and active == BACKEND_HSEMOTION
    engine.process(frame, 0.3)
    assert clf._ema_probs is not None
    landmarker.points = None
    lost = engine.process(frame, 0.4)
    assert lost.detected is False
    assert clf._ema_probs is None

    engine.close()
    assert landmarker.closed and not clf.enabled


def test_map_blendshape_overrides_priority_and_non_overrides() -> None:
    # Priority: surprise (jawOpen) > wink > pucker
    all_three = {"jawOpen": 0.7, "eyeBlinkLeft": 0.8, "eyeBlinkRight": 0.1, "mouthPucker": 0.8}
    assert map_blendshape_overrides(all_three)[0] == "surprise"
    all_three["jawOpen"] = 0.0
    assert map_blendshape_overrides(all_three)[0] == "wink"
    all_three["eyeBlinkLeft"] = 0.0
    assert map_blendshape_overrides(all_three)[0] == "pucker"

    # Right-eye wink works symmetrically
    assert map_blendshape_overrides({"eyeBlinkLeft": 0.1, "eyeBlinkRight": 0.75})[0] == "wink"

    # Smile, angry, both-eyes blink, neutral, and exact threshold boundaries do NOT override
    for scores in (
        {"mouthSmileLeft": 0.9, "mouthSmileRight": 0.9},
        {"browDownLeft": 0.9, "browDownRight": 0.9},
        {"eyeBlinkLeft": 0.9, "eyeBlinkRight": 0.9},
        {"jawOpen": 0.45},
        {"mouthPucker": 0.55},
        {},
    ):
        assert map_blendshape_overrides(scores) is None


def test_face_engine_hybrid_overrides_and_delegates_to_hsemotion() -> None:
    sad_logits = np.array([[-5.0, -5.0, -5.0, -5.0, -5.0, -5.0, 8.0, -5.0]], dtype=np.float32)
    sess = _FakeOnnxSession([sad_logits])
    clf = HSEmotionClassifier(session=sess)
    landmarker = _FakeFaceLandmarker(points=_face_points(), scores={})
    engine = FaceEmojiEngine(
        landmarker=landmarker,
        infer_every=1,
        renderer=PillowEmojiRenderer(font_path="missing.ttf"),
        backend=BACKEND_HYBRID,
        hsemotion_classifier=clf,
    )
    frame = np.full((480, 640, 3), 80, dtype=np.uint8)

    # Normal face -> delegates to HSEmotion (sadness)
    st_sad = engine.process(frame, 0.1)
    assert st_sad.expression == "sadness" and st_sad.emoji_char == HSEMOTION_EMOJI["sadness"]
    assert len(sess.calls) == 1 and clf._ema_probs is not None

    # Open mouth -> MediaPipe override returns surprise, skips ONNX, resets EMA
    landmarker.scores = {"jawOpen": 0.7}
    st_open = engine.process(frame, 0.2)
    assert st_open.expression == "surprise" and st_open.emoji_char == EXPRESSION_EMOJI["surprise"]
    assert len(sess.calls) == 1  # ONNX inference skipped on override frame
    assert clf._ema_probs is None

    # Wink & pucker overrides also work without running ONNX
    landmarker.scores = {"eyeBlinkLeft": 0.8, "eyeBlinkRight": 0.05}
    st_wink = engine.process(frame, 0.3)
    assert st_wink.expression == "wink" and st_wink.emoji_char == EXPRESSION_EMOJI["wink"]

    landmarker.scores = {"mouthPucker": 0.8}
    st_pucker = engine.process(frame, 0.4)
    assert st_pucker.expression == "pucker" and st_pucker.emoji_char == EXPRESSION_EMOJI["pucker"]
    assert len(sess.calls) == 1

    # Return to neutral/smile blendshapes -> immediately delegates back to HSEmotion
    landmarker.scores = {"mouthSmileLeft": 0.6, "mouthSmileRight": 0.6}
    st_back = engine.process(frame, 0.5)
    assert st_back.expression == "sadness"
    assert len(sess.calls) == 2
    engine.close()


@pytest.mark.parametrize("requested", [BACKEND_HSEMOTION, BACKEND_HYBRID])
def test_face_engine_falls_back_when_hsemotion_missing(requested) -> None:
    landmarker = _FakeFaceLandmarker(points=_face_points(), scores={"jawOpen": 0.8})
    engine = FaceEmojiEngine(
        landmarker=landmarker,
        infer_every=1,
        backend=requested,
        hsemotion_model_path="missing/enet.onnx",
    )
    assert engine.backend == BACKEND_BLENDSHAPES
    assert engine.hsemotion_available is False
    assert "setup_models.py --with-hsemotion" in (engine.hsemotion_disabled_reason or "")
    st = engine.process(np.zeros((480, 640, 3), dtype=np.uint8), 0.1)
    assert st.detected and st.expression == "surprise"
    engine.close()


def test_app_hotkey_b_cycles_backend_and_updates_toast(tmp_path) -> None:
    sad_logits = np.array([[-5.0, -5.0, -5.0, -5.0, -5.0, -5.0, 8.0, -5.0]], dtype=np.float32)
    clf = HSEmotionClassifier(session=_FakeOnnxSession([sad_logits]))
    engine = FaceEmojiEngine(
        landmarker=_FakeFaceLandmarker(points=_face_points()),
        infer_every=1,
        renderer=PillowEmojiRenderer(font_path="missing.ttf"),
        backend=BACKEND_BLENDSHAPES,
        hsemotion_classifier=clf,
    )
    app = AirBlackboardApp(
        640, 480, _StubPipeline(), output_dir=str(tmp_path), face_engine_factory=lambda: engine
    )
    # Default backend is hybrid; before enabling face, B cycles hybrid -> blendshapes -> hsemotion
    assert app.face_backend == BACKEND_HYBRID
    assert app.handle_key(ord("b"), 1.0) is True
    assert app.face_backend == BACKEND_BLENDSHAPES
    assert "press F" in app.snapshot(1.1).toast_message

    assert app.handle_key(ord("b"), 1.2) is True
    assert app.face_backend == BACKEND_HSEMOTION

    # Pressing F activates face and applies pending hsemotion backend
    assert app.handle_key(ord("f"), 1.5) is True
    assert app.face_enabled is True
    assert engine.backend == BACKEND_HSEMOTION

    # Pressing B cycles live: hsemotion -> hybrid -> blendshapes -> hsemotion
    assert app.handle_key(ord("b"), 2.0) is True
    assert app.face_backend == BACKEND_HYBRID
    assert "Hybrid" in app.snapshot(2.1).toast_message

    assert app.handle_key(ord("b"), 3.0) is True
    assert app.face_backend == BACKEND_BLENDSHAPES
    assert "Blendshapes" in app.snapshot(3.1).toast_message

    assert app.handle_key(ord("b"), 4.0) is True
    assert app.face_backend == BACKEND_HSEMOTION
    assert "HSEmotion" in app.snapshot(4.1).toast_message
    app.close()


def test_app_hotkey_b_fallback_toast_when_hsemotion_missing(tmp_path) -> None:
    engine = FaceEmojiEngine(
        landmarker=_FakeFaceLandmarker(points=_face_points()),
        infer_every=1,
        hsemotion_model_path="missing/enet.onnx",
    )
    app = AirBlackboardApp(
        640, 480, _StubPipeline(), output_dir=str(tmp_path),
        face_engine_factory=lambda: engine, face_enabled=True,
    )
    assert app.handle_key(ord("b"), 2.0) is True
    assert app.face_backend == BACKEND_BLENDSHAPES
    assert "setup_models.py --with-hsemotion" in app.snapshot(2.1).toast_message
    app.close()


@pytest.mark.skipif(not os.path.isfile(HSEMOTION_MODEL), reason="run scripts/setup_models.py --with-hsemotion")
def test_real_hsemotion_onnx_smoke() -> None:
    clf = HSEmotionClassifier(model_path=HSEMOTION_MODEL)
    try:
        assert clf.enabled, clf.disabled_reason
        rng = np.random.default_rng(42)
        frame = rng.integers(30, 220, size=(360, 480, 3), dtype=np.uint8)
        res = clf.predict(frame, (120, 60, 340, 300))
        assert res is not None
        expr, emoji, conf = res
        assert expr in HSEMOTION_CLASSES
        assert emoji in HSEMOTION_EMOJI.values()
        assert 0.0 <= conf <= 1.0 and math.isfinite(conf)
    finally:
        clf.close()
