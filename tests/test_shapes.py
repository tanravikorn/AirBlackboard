"""
test_shapes.py - Unit & Verification Tests for Dev 3 Auto-Shape Engine (`src/shapes/`).

Covers [T12] StrokePreprocessor:
- Pure-NumPy isolation and side-effect-free behavior
- Degenerate / short-stroke rejection (< 30 px arc length, < 5 distinct points, jitter clouds, NaNs)
- Tail-hold trimming (exact duplicates, 0.55 s jittery hold clusters, slow drift, PCA/circle integrity)
- Arc-length uniform resampling consistency (std < 5% of mean step, even with uneven sampling & tails)
- Gentle geometry smoothing (jitter damping while preserving straight lines, circles, and polygon corners)
- Open vs. Closed classification (open lines/arcs/U-shapes vs. closed loops with gaps up to 15-20% diag)
- Latency budget (< 0.5 ms per stroke)

Covers [T13] ShapeRecognizer:
- ShapeRecognizerProtocol conformance, lazy package export, and caller input immutability
- Line recognition, < 6 deg H/V axis snapping, and monotonic projection guard
- Circle (aspect >= 0.85) vs. Ellipse semi-axes & orientation fitting
- Triangle & Rectangle/Square recognition (< 10 deg axis-align, >= 0.88 square snap, 90 +/- 22 deg bounds)
- CW/CCW, start-corner/mid-edge, scale, and 0..360 deg rotation invariance under noisy air-drawing
- Anti-false-positive rejection of handwriting letters (S, M, W, 8, B, P, 6, C, U, Z), spirals, and scribbles
- End-to-end classification latency budget (< 2.0 ms per stroke)

Covers [T14] Statistical Noisy Dataset (>= 95% Accuracy) & Mouse Sandbox:
- >= 30 randomized noisy samples per class (LINE, TRIANGLE, RECTANGLE/Square, CIRCLE, ELLIPSE)
  with Gaussian jitter, random rotations/scales, imperfect closure gaps, and stationary hold tails
- Strict geometry payload verification & >= 95% per-class and overall accuracy assertions
- >= 70 randomized negative handwriting/scribble samples (S, M, W, figure-8, zig-zags, spirals, tiny dots)
  asserting false-positive rate <= 5%
- Headless functional & CLI self-test coverage for `src/shapes/demo.py` (`python -m src.shapes.demo`)

Covers [T15] SnapController (GoodNotes Hold-to-Snap & Live Drag-Resize):
- Clean state transitions (`IDLE` -> `TRACKING_STROKE` -> `SNAPPED_ADJUSTING` -> `IDLE`)
- 1-frame Hold-to-Snap trigger (`dwell_duration_sec >= 0.55 s`), `enabled=False`, and `ToolType.PEN` / eraser guards
- Single-shot `ShapeType.NONE` evaluation lock (prevents repeated per-frame classification on scribbles)
- Lossless live drag-resize before release (`LINE` start-pinned endpoint tracking; `CIRCLE`, `ELLIPSE`,
  `TRIANGLE`, `RECTANGLE` center-pinned proportional scaling) + `SceneManagerProtocol` binding
- Full `[T12]`–`[T15]` per-frame 60 FPS pipeline latency verification
"""

from __future__ import annotations

import math
import subprocess
import sys
import time
from typing import List, Optional, Tuple

import numpy as np
import pytest

from src.contracts import (
    CanvasMode,
    HandTrackingFrame,
    PinchState,
    SceneManagerProtocol,
    ShapeFitResult,
    ShapeRecognizerProtocol,
    ShapeType,
    ToolType,
    TrackerMode,
    TrackingStatus,
)
from src.shapes import (
    CandidateDebug,
    ClosedShapeProbs,
    PreprocessedStroke,
    ShapeDebugInfo,
    ShapeMLClassifier,
    ShapeRecognizer,
    SnapController,
    SnapState,
    StrokePreprocessor,
    StrokeTopology,
    draw_shape_debug_card,
    format_shape_debug_line,
)
from src.shapes.ml_classifier import FEATURE_DIM, extract_closed_shape_features


# ---------------------------------------------------------------------------
# Synthetic Stroke Generators (Deterministic)
# ---------------------------------------------------------------------------

def _make_line(
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    n: int = 40,
    uneven: bool = False,
) -> np.ndarray:
    if uneven:
        # Non-uniform cubic spacing simulating rapid acceleration + slow finish
        t = np.linspace(0.0, 1.0, n) ** 3
    else:
        t = np.linspace(0.0, 1.0, n)
    x = p0[0] + t * (p1[0] - p0[0])
    y = p0[1] + t * (p1[1] - p0[1])
    return np.column_stack((x, y))


def _make_circle(
    center: Tuple[float, float] = (320.0, 240.0),
    radius: float = 100.0,
    n: int = 80,
    sweep_deg: float = 360.0,
    start_deg: float = 0.0,
    uneven: bool = False,
) -> np.ndarray:
    if uneven:
        u = np.linspace(0.0, 1.0, n)
        # Monotonic sinusoidal speed modulation (dt/du in [0.25, 1.75], ~7x speed ratio)
        t = u + 0.06 * np.sin(4.0 * math.pi * u)
        t[0], t[-1] = 0.0, 1.0
    else:
        t = np.linspace(0.0, 1.0, n)
    angles = np.deg2rad(start_deg + t * sweep_deg)
    x = center[0] + radius * np.cos(angles)
    y = center[1] + radius * np.sin(angles)
    return np.column_stack((x, y))


def _make_ellipse(
    center: Tuple[float, float] = (320.0, 240.0),
    rx: float = 140.0,
    ry: float = 70.0,
    angle_deg: float = 25.0,
    n: int = 90,
    sweep_deg: float = 360.0,
) -> np.ndarray:
    theta = np.deg2rad(np.linspace(0.0, sweep_deg, n))
    ex = rx * np.cos(theta)
    ey = ry * np.sin(theta)
    rad = math.radians(angle_deg)
    c, s = math.cos(rad), math.sin(rad)
    x = center[0] + c * ex - s * ey
    y = center[1] + s * ex + c * ey
    return np.column_stack((x, y))


def _make_polygon(
    vertices: List[Tuple[float, float]],
    points_per_edge: int = 16,
    close: bool = True,
    tail_gap_px: float = 0.0,
) -> np.ndarray:
    pts_list: List[np.ndarray] = []
    verts = list(vertices)
    if close:
        verts.append(vertices[0])

    for i in range(len(verts) - 1):
        v0 = np.asarray(verts[i], dtype=np.float64)
        v1 = np.asarray(verts[i + 1], dtype=np.float64)
        edge_len = float(np.linalg.norm(v1 - v0))
        if i == len(verts) - 2 and tail_gap_px > 0.0 and edge_len > tail_gap_px:
            frac = (edge_len - tail_gap_px) / edge_len
            v1 = v0 + frac * (v1 - v0)
        seg = np.linspace(v0, v1, points_per_edge, endpoint=(i == len(verts) - 2))
        pts_list.append(seg)

    return np.vstack(pts_list)


def _append_stationary_tail(
    pts: np.ndarray,
    count: int = 35,
    jitter_std_px: float = 2.0,
    seed: int = 42,
) -> np.ndarray:
    """Append simulated 0.55 s Hold-to-Snap stationary points around the final endpoint."""
    rng = np.random.default_rng(seed)
    end = pts[-1]
    if jitter_std_px <= 0.0:
        tail = np.repeat(end.reshape(1, 2), count, axis=0)
    else:
        tail = end + rng.normal(0.0, jitter_std_px, size=(count, 2))
    return np.vstack((pts, tail))


# ---------------------------------------------------------------------------
# 1. Purity, Isolation & Configuration Validation
# ---------------------------------------------------------------------------

def test_preprocessor_is_pure_numpy_without_heavy_imports():
    """Importing src.shapes.preprocessor must never pull OpenCV, SciPy, MediaPipe, or Pillow."""
    code = (
        "import sys; "
        "import src.shapes.preprocessor; "
        "forbidden = {'cv2', 'scipy', 'mediapipe', 'PIL', 'src.legacy_canvas'}; "
        "loaded = forbidden.intersection(sys.modules); "
        "assert not loaded, f'Unexpected heavy imports: {loaded}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_preprocessor_is_side_effect_free_and_deterministic():
    """Input buffers must never be mutated and repeated calls must match identically."""
    pre = StrokePreprocessor()
    raw_list: List[Tuple[float, float]] = [
        (float(x), 100.0 + 2.0 * math.sin(x * 0.1)) for x in range(0, 220, 4)
    ]
    raw_list_copy = list(raw_list)
    raw_arr = np.array(raw_list, dtype=np.float64)
    raw_arr_copy = raw_arr.copy()

    res1 = pre.preprocess(raw_list)
    res2 = pre.preprocess(raw_arr)
    res3 = pre(raw_list)

    assert raw_list == raw_list_copy
    np.testing.assert_array_equal(raw_arr, raw_arr_copy)

    assert isinstance(res1, PreprocessedStroke)
    assert res1.is_valid and res2.is_valid and res3.is_valid
    np.testing.assert_array_equal(res1.points, res2.points)
    np.testing.assert_array_equal(res1.points, res3.points)
    assert res1.is_closed == res2.is_closed
    assert res1.arc_length == res2.arc_length


def test_config_and_malformed_input_validation():
    """Invalid configuration or malformed point shapes must raise ValueError cleanly."""
    with pytest.raises(ValueError):
        StrokePreprocessor(num_points=3)
    with pytest.raises(ValueError):
        StrokePreprocessor(min_arc_length_px=0.0)
    with pytest.raises(ValueError):
        StrokePreprocessor(smoothing_method="invalid_kernel")
    with pytest.raises(ValueError):
        StrokePreprocessor(smoothing_window=4)  # must be odd
    with pytest.raises(ValueError):
        StrokePreprocessor(min_closed_area_diag_ratio=-0.01)
    with pytest.raises(ValueError):
        StrokePreprocessor(min_closed_area_diag_ratio=0.30)

    pre = StrokePreprocessor()
    with pytest.raises(ValueError):
        pre.preprocess(np.zeros((10, 3)))
    with pytest.raises(ValueError):
        pre.preprocess(np.zeros((10,)))
    with pytest.raises(ValueError):
        pre.preprocess(np.zeros((0, 3)))
    with pytest.raises(ValueError):
        pre.preprocess(np.zeros((2, 0, 2)))
    with pytest.raises(ValueError):
        pre.preprocess([[]])


# ---------------------------------------------------------------------------
# 2. Degenerate / Short-Stroke Filter
# ---------------------------------------------------------------------------

def test_degenerate_and_short_strokes_rejected():
    """Reject empty, <5 distinct points, <30 px arc length, stationary jitter, and NaN strokes."""
    pre = StrokePreprocessor(min_arc_length_px=30.0, min_distinct_points=5)

    # Empty stroke
    res_empty = pre.preprocess([])
    assert not res_empty.is_valid
    assert res_empty.points.shape == (0, 2)
    assert res_empty.rejection_reason == "too_few_points"

    # Fewer than 5 points despite > 30 px length
    res_4pts = pre.preprocess([(0.0, 0.0), (20.0, 0.0), (40.0, 0.0), (60.0, 0.0)])
    assert not res_4pts.is_valid
    assert res_4pts.rejection_reason == "too_few_points"

    # Many samples, but only 3 spatially distinct points (oscillating duplicates)
    res_dup = pre.preprocess([(0.0, 0.0), (50.0, 0.0), (100.0, 0.0)] * 5)
    assert not res_dup.is_valid
    assert res_dup.rejection_reason == "too_few_distinct_points"

    # Many identical points (user pinched and held without moving)
    res_still = pre.preprocess([(150.0, 200.0)] * 40)
    assert not res_still.is_valid
    assert res_still.rejection_reason == "too_few_distinct_points"

    # Short stroke (< 30 px arc length) with >= 5 distinct points
    short_line = _make_line((100.0, 100.0), (125.0, 100.0), n=12)
    res_short = pre.preprocess(short_line)
    assert not res_short.is_valid
    assert res_short.rejection_reason == "stroke_too_short"

    # Tiny movement (12 px) + 35 jittery hold points (raw arc length > 30 px, real stroke < 30 px)
    tiny_with_hold = _append_stationary_tail(
        _make_line((100.0, 100.0), (112.0, 100.0), n=6),
        count=35,
        jitter_std_px=1.5,
        seed=7,
    )
    res_tiny_hold = pre.preprocess(tiny_with_hold)
    assert not res_tiny_hold.is_valid

    # Pure stationary Gaussian jitter cloud (0.55 s hold without drawing)
    rng = np.random.default_rng(11)
    jitter_cloud = np.array([300.0, 250.0]) + rng.normal(0.0, 1.5, size=(40, 2))
    res_cloud = pre.preprocess(jitter_cloud)
    assert not res_cloud.is_valid

    # Stroke with stray NaN/Inf values is sanitized safely; all-NaN is rejected
    assert not pre.preprocess([(float("nan"), 1.0)] * 10).is_valid
    valid_with_nan = np.vstack((
        _make_line((0.0, 0.0), (120.0, 0.0), n=15),
        np.array([[float("nan"), 0.0], [130.0, float("inf")]]),
        _make_line((125.0, 0.0), (200.0, 0.0), n=10),
    ))
    res_sanitized = pre.preprocess(valid_with_nan)
    assert res_sanitized.is_valid
    assert np.all(np.isfinite(res_sanitized.points))


def test_minimum_boundary_valid_stroke_accepted():
    """Minimal valid open and closed strokes (>= 30 px, >= 5 distinct points) pass validation."""
    pre = StrokePreprocessor(min_arc_length_px=30.0, min_distinct_points=5)
    minimal_line = [(0.0, 0.0), (8.0, 0.0), (16.0, 0.0), (24.0, 0.0), (32.0, 0.0)]
    res = pre.preprocess(minimal_line)
    assert res.is_valid
    assert res.points.shape == (64, 2)
    assert not res.is_closed
    assert res.topology == StrokeTopology.OPEN

    # Tiny valid circle (~34 px circumference, diag ~15 px) must not be eaten by tail trim
    tiny_circle = _make_circle(center=(200.0, 200.0), radius=5.5, n=24)
    res_tiny = pre.preprocess(tiny_circle)
    assert res_tiny.is_valid
    assert res_tiny.is_closed
    assert res_tiny.trimmed_tail_count == 0


# ---------------------------------------------------------------------------
# 3. Tail-Hold Trimming (0.55 s Hold-to-Snap Pause)
# ---------------------------------------------------------------------------

def test_tail_hold_trimming_strips_exact_and_jittery_tails():
    """Dense exact or jittery stationary tails must be stripped without skewing geometry."""
    pre = StrokePreprocessor()

    # Exact duplicate tail (35 frames at 60 FPS)
    clean_circle = _make_circle(center=(400.0, 300.0), radius=110.0, n=70)
    with_exact_tail = _append_stationary_tail(clean_circle, count=35, jitter_std_px=0.0)
    res_exact = pre.preprocess(with_exact_tail)
    assert res_exact.is_valid
    assert res_exact.trimmed_tail_count >= 35
    assert res_exact.is_closed
    assert res_exact.step_cv < 0.05

    # Realistic jittery 0.55 s hold tail (35 frames, sigma = 2.0 px)
    with_jitter_tail = _append_stationary_tail(clean_circle, count=35, jitter_std_px=2.0, seed=19)
    res_jitter = pre.preprocess(with_jitter_tail)
    assert res_jitter.is_valid
    assert res_jitter.trimmed_tail_count >= 30
    assert res_jitter.is_closed
    assert res_jitter.step_cv < 0.05

    # Verify centroid is NOT pulled toward the tail hold spot (400 + 110, 300)
    cx, cy = res_jitter.centroid
    assert abs(cx - 400.0) < 3.0
    assert abs(cy - 300.0) < 3.0


def test_tail_hold_trimming_prevents_pca_skew_on_line():
    """A dense stationary tail at the end of a diagonal line must not skew its PCA direction."""
    pre = StrokePreprocessor()
    clean_line = _make_line((100.0, 100.0), (300.0, 200.0), n=30)
    # 50 jittery hold points clustered at the endpoint with slight lateral offset
    held_line = _append_stationary_tail(clean_line, count=50, jitter_std_px=2.2, seed=99)

    res = pre.preprocess(held_line)
    assert res.is_valid
    assert res.trimmed_tail_count >= 45
    assert not res.is_closed

    # Compute principal PCA direction of normalized points vs true line direction (2, 1)/sqrt(5)
    centered = res.points - np.mean(res.points, axis=0)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    principal = vt[0]
    true_dir = np.array([200.0, 100.0]) / math.hypot(200.0, 100.0)
    cos_err = abs(float(np.dot(principal, true_dir)))
    angle_err_deg = math.degrees(math.acos(min(1.0, cos_err)))
    assert angle_err_deg < 1.5
    # Verify endpoint wasn't truncated short
    assert math.hypot(res.points[-1, 0] - 300.0, res.points[-1, 1] - 200.0) < 3.0


def test_tail_hold_trimming_handles_slow_drift_and_preserves_clean_strokes():
    """Slow monotonic drift during hold is trimmed; clean steady strokes suffer zero false trimming."""
    pre = StrokePreprocessor()

    # Slow monotonic drift (0.15 px/frame for 30 frames = 4.5 px total) after 6 px/frame line
    line = _make_line((50.0, 200.0), (290.0, 200.0), n=41)  # 6 px per step
    drift_x = 290.0 + np.linspace(0.15, 4.5, 30)
    drift_y = np.full(30, 200.0)
    slow_drift_stroke = np.vstack((line, np.column_stack((drift_x, drift_y))))

    res_drift = pre.preprocess(slow_drift_stroke)
    assert res_drift.is_valid
    assert res_drift.trimmed_tail_count >= 25
    assert res_drift.step_cv < 0.05

    # Clean densely-sampled circle with NO hold must NOT be falsely trimmed
    clean_dense_circle = _make_circle(center=(300.0, 300.0), radius=100.0, n=200)
    res_clean_circle = pre.preprocess(clean_dense_circle)
    assert res_clean_circle.is_valid
    assert res_clean_circle.trimmed_tail_count == 0
    assert res_clean_circle.is_closed

    # Clean densely-sampled line with NO hold must NOT be falsely trimmed
    clean_dense_line = _make_line((0.0, 0.0), (300.0, 150.0), n=120)
    res_clean_line = pre.preprocess(clean_dense_line)
    assert res_clean_line.is_valid
    assert res_clean_line.trimmed_tail_count == 0

    # Clean slow steady strokes (< 0.8 px/frame, NO hold) must NOT trigger false micro-stall trim
    slow_clean_line = _make_line((100.0, 200.0), (200.0, 200.0), n=136)
    res_slow_line = pre.preprocess(slow_clean_line)
    assert res_slow_line.is_valid
    assert res_slow_line.trimmed_tail_count == 0
    np.testing.assert_allclose(res_slow_line.points[-1], [200.0, 200.0], atol=1e-6)

    slow_small_circle = _make_circle(center=(200.0, 200.0), radius=18.0, n=155)
    res_slow_circle = pre.preprocess(slow_small_circle)
    assert res_slow_circle.is_valid
    assert res_slow_circle.trimmed_tail_count == 0
    assert res_slow_circle.is_closed


def test_tail_hold_trimming_survives_pinch_release_flick():
    """A 1-3 frame pinch-release flick after a stationary hold must not defeat tail trimming."""
    pre = StrokePreprocessor()

    clean_line = _make_line((100.0, 100.0), (300.0, 200.0), n=35)
    held_line = _append_stationary_tail(clean_line, count=35, jitter_std_px=1.8, seed=42)

    for flick in (
        np.array([[314.0, 192.0]]),
        np.array([[309.0, 196.0], [316.0, 190.0]]),
        np.array([[307.0, 197.0], [312.0, 193.0], [318.0, 189.0]]),
    ):
        stroke_with_flick = np.vstack((held_line, flick))
        res = pre.preprocess(stroke_with_flick)
        assert res.is_valid
        assert res.trimmed_tail_count >= 35
        assert res.step_cv < 0.05
        assert math.hypot(res.points[-1, 0] - 300.0, res.points[-1, 1] - 200.0) < 3.5


# ---------------------------------------------------------------------------
# 4. Arc-Length Uniform Resampling Consistency (std < 5% of mean step)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("shape_name", [
    "uneven_line",
    "uneven_circle_with_tail",
    "ellipse_with_tail",
    "square_with_tail",
    "rectangle_with_tail",
    "equilateral_triangle_with_tail",
    "noisy_circle_with_tail",
])
def test_uniform_resampling_spacing_consistency_below_5_percent(shape_name: str):
    """Output spacing std must remain strictly < 5% of mean step across all shapes and tails."""
    pre = StrokePreprocessor(num_points=64)
    rng = np.random.default_rng(123)

    if shape_name == "uneven_line":
        pts = _append_stationary_tail(
            _make_line((40.0, 80.0), (420.0, 310.0), n=55, uneven=True),
            count=40,
            jitter_std_px=2.0,
        )
    elif shape_name == "uneven_circle_with_tail":
        pts = _append_stationary_tail(
            _make_circle(center=(320.0, 240.0), radius=110.0, n=90, uneven=True),
            count=45,
            jitter_std_px=2.5,
        )
    elif shape_name == "ellipse_with_tail":
        pts = _append_stationary_tail(
            _make_ellipse(center=(320.0, 240.0), rx=150.0, ry=75.0, angle_deg=35.0, n=85),
            count=35,
            jitter_std_px=2.0,
        )
    elif shape_name == "square_with_tail":
        sq = _make_polygon([(100, 100), (300, 100), (300, 300), (100, 300)], points_per_edge=18)
        pts = _append_stationary_tail(sq, count=35, jitter_std_px=2.0)
    elif shape_name == "rectangle_with_tail":
        rect = _make_polygon([(80, 140), (380, 140), (380, 290), (80, 290)], points_per_edge=15)
        pts = _append_stationary_tail(rect, count=40, jitter_std_px=2.0)
    elif shape_name == "equilateral_triangle_with_tail":
        tri = _make_polygon(
            [(200.0, 80.0), (380.0, 391.8), (20.0, 391.8)],
            points_per_edge=22,
        )
        pts = _append_stationary_tail(tri, count=35, jitter_std_px=2.0)
    else:
        circ = _make_circle(center=(320.0, 240.0), radius=120.0, n=100, uneven=True)
        circ = circ + rng.normal(0.0, 2.5, size=circ.shape)
        pts = _append_stationary_tail(circ, count=40, jitter_std_px=2.5, seed=77)

    res = pre.preprocess(pts)
    assert res.is_valid, f"{shape_name} rejected: {res.rejection_reason}"
    assert res.points.shape == (64, 2)
    assert res.mean_step > 0.0
    assert res.step_cv < 0.05, (
        f"{shape_name}: spacing CV={res.step_cv:.4f} (std={res.step_std:.3f}, "
        f"mean={res.mean_step:.3f}) exceeded 5%"
    )


# ---------------------------------------------------------------------------
# 5. Gentle Geometry Smoothing (Jitter Damping + Corner & Circle Preservation)
# ---------------------------------------------------------------------------

def test_smoothing_damps_jitter_while_preserving_corners_and_circles():
    """Savitzky-Golay smoothing damps high-frequency jitter without rounding corners or shrinking circles."""
    pre = StrokePreprocessor(num_points=64, smoothing_method="savgol", smoothing_window=5)
    rng = np.random.default_rng(2026)

    # 1. Jitter damping on noisy horizontal line
    clean_line = _make_line((100.0, 200.0), (400.0, 200.0), n=64)
    noisy_line = clean_line.copy()
    noisy_line[1:-1, 1] += rng.normal(0.0, 3.5, size=62)
    res_noisy = pre.preprocess(noisy_line)
    assert res_noisy.is_valid
    raw_err = float(np.std(res_noisy.resampled_points[:, 1] - 200.0))
    smooth_err = float(np.std(res_noisy.points[:, 1] - 200.0))
    assert smooth_err < 0.80 * raw_err

    # 2. Exact straight-line preservation (zero endpoint drift or curvature bias)
    res_straight = pre.preprocess(clean_line)
    assert res_straight.is_valid
    assert float(np.max(np.abs(res_straight.points[:, 1] - 200.0))) < 1e-9
    np.testing.assert_allclose(res_straight.points[0], [100.0, 200.0], atol=1e-9)
    np.testing.assert_allclose(res_straight.points[-1], [400.0, 200.0], atol=1e-9)

    # 3. Near-zero radial shrinkage on a circle
    circle = _make_circle(center=(300.0, 300.0), radius=100.0, n=120)
    res_circle = pre.preprocess(circle)
    assert res_circle.is_valid
    radii = np.hypot(res_circle.points[:, 0] - 300.0, res_circle.points[:, 1] - 300.0)
    assert abs(float(np.mean(radii)) - 100.0) < 0.5

    # 4. Crisp polygon corners preserved on a 200x200 square
    corners = [(100.0, 100.0), (300.0, 100.0), (300.0, 300.0), (100.0, 300.0)]
    square = _make_polygon(corners, points_per_edge=20)
    res_sq = pre.preprocess(square)
    assert res_sq.is_valid

    pre_ma5 = StrokePreprocessor(num_points=64, smoothing_method="moving_average", smoothing_window=5)
    res_sq_ma5 = pre_ma5.preprocess(square)
    assert res_sq_ma5.is_valid

    savgol_dists = []
    ma5_dists = []
    for cx, cy in corners:
        d_sg = float(np.min(np.hypot(res_sq.points[:, 0] - cx, res_sq.points[:, 1] - cy)))
        d_ma = float(np.min(np.hypot(res_sq_ma5.points[:, 0] - cx, res_sq_ma5.points[:, 1] - cy)))
        savgol_dists.append(d_sg)
        ma5_dists.append(d_ma)
        # Even worst-case half-step misaligned corners stay within 0.75 * mean_step (~3% of diag)
        assert d_sg < 0.75 * res_sq.mean_step, (
            f"Corner {(cx, cy)} over-rounded: dist={d_sg:.2f}px (mean_step={res_sq.mean_step:.2f}px)"
        )
    # Aligned corner (100, 100) shifts by only ~0.25 * step (~3.1 px on a 200 px side)
    assert savgol_dists[0] < 3.5
    # Savitzky-Golay preserves corners noticeably sharper than uniform 5-point moving average
    assert sum(savgol_dists) < sum(ma5_dists)


@pytest.mark.parametrize("method,window", [
    ("savgol", 5),
    ("savgol", 3),
    ("moving_average", 3),
    ("moving_average", 5),
    ("gaussian", 3),
    ("gaussian", 5),
    ("none", 1),
])
def test_all_smoothing_modes_execute_cleanly(method: str, window: int):
    """Every supported smoothing mode produces valid uniformly spaced output."""
    pre = StrokePreprocessor(num_points=64, smoothing_method=method, smoothing_window=window)
    pts = _append_stationary_tail(
        _make_circle(center=(250.0, 250.0), radius=90.0, n=80, uneven=True),
        count=25,
        jitter_std_px=1.5,
    )
    res = pre.preprocess(pts)
    assert res.is_valid
    assert res.points.shape == (64, 2)
    assert res.step_cv < 0.05


# ---------------------------------------------------------------------------
# 6. Closure Detection (Open vs. Closed with 15-20% BBox-Diagonal Gap)
# ---------------------------------------------------------------------------

def test_closure_detection_open_strokes():
    """Lines, open arcs (<= 270 deg), L-shapes, and 3-sided U-shapes must classify as OPEN."""
    pre = StrokePreprocessor()

    open_cases = {
        "horizontal_line": _make_line((50.0, 200.0), (350.0, 200.0), n=40),
        "diagonal_line": _make_line((50.0, 50.0), (300.0, 280.0), n=40),
        "noisy_line": _make_line((50.0, 200.0), (350.0, 200.0), n=45)
        + np.random.default_rng(5).normal(0.0, 2.5, size=(45, 2)),
        "semicircle_180": _make_circle(radius=100.0, n=60, sweep_deg=180.0),
        "arc_270": _make_circle(radius=100.0, n=70, sweep_deg=270.0),
        "l_shape": _make_polygon([(100, 100), (100, 300), (300, 300)], close=False),
        "u_shape_3_sides": _make_polygon(
            [(100, 100), (100, 300), (300, 300), (300, 100)],
            close=False,
        ),
        "folded_out_and_back_line": np.vstack((
            _make_line((100.0, 200.0), (350.0, 200.0), n=40),
            _make_line((350.0, 200.0), (105.0, 204.0), n=40),
        )),
        "collapsed_narrow_v": np.vstack((
            _make_line((100.0, 200.0), (300.0, 205.0), n=35),
            _make_line((300.0, 205.0), (110.0, 212.0), n=35),
        )),
        "symmetric_figure_8": np.column_stack((
            300.0 + 80.0 * np.sin(np.linspace(0.0, 2.0 * math.pi, 120)),
            300.0 + 120.0 * np.sin(np.linspace(0.0, 2.0 * math.pi, 120)) * np.cos(np.linspace(0.0, 2.0 * math.pi, 120)),
        )),
    }

    for name, stroke in open_cases.items():
        res = pre.preprocess(stroke)
        assert res.is_valid, f"{name} unexpectedly invalid"
        assert not res.is_closed, (
            f"{name} misclassified as CLOSED "
            f"(r_diag={res.closure_ratio_diag:.3f}, r_perim={res.closure_ratio_perimeter:.3f})"
        )
        assert res.topology == StrokeTopology.OPEN


@pytest.mark.parametrize("gap_fraction", [0.0, 0.05, 0.10, 0.15, 0.18, 0.20])
def test_closure_detection_imperfect_closed_loops_up_to_20_percent_diag(gap_fraction: float):
    """Closed loops with start-to-end gaps up to 20% of bbox diagonal must classify as CLOSED."""
    pre = StrokePreprocessor()

    # 1. Imperfect Circle (diag = 2 * sqrt(2) * R; chord gap = 2 * R * sin(dtheta/2))
    r = 100.0
    diag_circle = 2.0 * math.sqrt(2.0) * r
    gap_px = gap_fraction * diag_circle
    missing_deg = 2.0 * math.degrees(math.asin(min(1.0, gap_px / (2.0 * r))))
    circle = _make_circle(center=(320.0, 240.0), radius=r, n=80, sweep_deg=360.0 - missing_deg)
    res_c = pre.preprocess(circle)
    assert res_c.is_valid
    assert res_c.is_closed, (
        f"Circle gap={gap_fraction:.2f} misclassified OPEN "
        f"(r_diag={res_c.closure_ratio_diag:.3f}, r_perim={res_c.closure_ratio_perimeter:.3f})"
    )
    assert res_c.topology == StrokeTopology.CLOSED

    # 2. Imperfect Square (200x200, diag = 282.84 px)
    diag_sq = math.hypot(200.0, 200.0)
    sq = _make_polygon(
        [(100.0, 100.0), (300.0, 100.0), (300.0, 300.0), (100.0, 300.0)],
        points_per_edge=18,
        close=True,
        tail_gap_px=gap_fraction * diag_sq,
    )
    res_sq = pre.preprocess(sq)
    assert res_sq.is_valid
    assert res_sq.is_closed, (
        f"Square gap={gap_fraction:.2f} misclassified OPEN "
        f"(r_diag={res_sq.closure_ratio_diag:.3f}, r_perim={res_sq.closure_ratio_perimeter:.3f})"
    )

    # 3. Imperfect Equilateral Triangle (side 200 px, height 173.2 px, diag = 264.6 px)
    h = 200.0 * math.sqrt(3.0) / 2.0
    diag_tri = math.hypot(200.0, h)
    tri = _make_polygon(
        [(100.0, 300.0), (300.0, 300.0), (200.0, 300.0 - h)],
        points_per_edge=20,
        close=True,
        tail_gap_px=gap_fraction * diag_tri,
    )
    res_tri = pre.preprocess(tri)
    assert res_tri.is_valid
    assert res_tri.is_closed, (
        f"Triangle gap={gap_fraction:.2f} misclassified OPEN "
        f"(r_diag={res_tri.closure_ratio_diag:.3f}, r_perim={res_tri.closure_ratio_perimeter:.3f})"
    )

    # 4. Imperfect Skinny Ellipse (rx=150, ry=50) with exact interpolated endpoint gap
    el = _make_ellipse(center=(320.0, 240.0), rx=150.0, ry=50.0, angle_deg=0.0, n=360)
    el_diag = math.hypot(300.0, 100.0)
    target_gap = gap_fraction * el_diag
    if target_gap > 0.0:
        for idx in range(len(el) - 1, 10, -1):
            d_curr = float(np.linalg.norm(el[idx] - el[0]))
            if d_curr >= target_gap:
                if idx + 1 < len(el):
                    p_far = el[idx]
                    p_near = el[idx + 1]
                    d_near = float(np.linalg.norm(p_near - el[0]))
                    alpha = (
                        (target_gap - d_near) / (d_curr - d_near)
                        if abs(d_curr - d_near) > 1e-9
                        else 1.0
                    )
                    end_pt = p_near + np.clip(alpha, 0.0, 1.0) * (p_far - p_near)
                    el_gapped = np.vstack((el[: idx + 1], end_pt.reshape(1, 2)))
                else:
                    el_gapped = el[: idx + 1]
                break
        else:
            el_gapped = el
    else:
        el_gapped = el
    res_el = pre.preprocess(el_gapped)
    assert res_el.is_valid
    assert res_el.is_closed, (
        f"Skinny ellipse gap={gap_fraction:.2f} misclassified OPEN "
        f"(r_diag={res_el.closure_ratio_diag:.3f}, r_perim={res_el.closure_ratio_perimeter:.3f})"
    )


def test_closure_detection_slightly_overshot_circle():
    """A freehand circle drawn ~385 deg (25 deg overshoot past start) still classifies as CLOSED."""
    pre = StrokePreprocessor()
    overshot_circle = _make_circle(center=(320.0, 240.0), radius=100.0, n=90, sweep_deg=385.0)
    res = pre.preprocess(overshot_circle)
    assert res.is_valid
    assert res.is_closed


# ---------------------------------------------------------------------------
# 7. Performance Budget (< 0.5 ms per stroke)
# ---------------------------------------------------------------------------

def test_execution_latency_below_half_millisecond():
    """Average preprocessing latency per realistic stroke must be strictly < 0.5 ms."""
    pre = StrokePreprocessor(num_points=64)
    rng = np.random.default_rng(314)

    # Realistic workload: 150-point noisy strokes with 35-point stationary Hold-to-Snap tails
    strokes: List[List[Tuple[float, float]]] = []
    for i in range(20):
        base = _make_circle(
            center=(320.0, 240.0),
            radius=90.0 + (i % 5) * 15.0,
            n=115,
            sweep_deg=350.0,
            uneven=True,
        )
        noisy = base + rng.normal(0.0, 2.0, size=base.shape)
        held = _append_stationary_tail(noisy, count=35, jitter_std_px=2.0, seed=i)
        strokes.append([(float(x), float(y)) for x, y in held])

    # Warm-up pass
    for s in strokes:
        pre.preprocess(s)

    iterations = 200
    t0 = time.perf_counter()
    for _ in range(iterations):
        for s in strokes:
            res = pre.preprocess(s)
            assert res.is_valid
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    ms_per_stroke = elapsed_ms / float(iterations * len(strokes))

    assert ms_per_stroke < 0.5, f"Preprocessor too slow: {ms_per_stroke:.4f} ms/stroke (budget < 0.5 ms)"


# ===========================================================================
# [T13] ShapeRecognizer Verification Suite
# ===========================================================================

def _rotate_points(
    pts: np.ndarray,
    angle_deg: float,
    center: Tuple[float, float] = (320.0, 240.0),
) -> np.ndarray:
    """Rotate 2D point array `(N, 2)` around `center` by `angle_deg` degrees."""
    rad = math.radians(angle_deg)
    c, s = math.cos(rad), math.sin(rad)
    shifted = pts - np.asarray(center, dtype=np.float64)
    rx = center[0] + c * shifted[:, 0] - s * shifted[:, 1]
    ry = center[1] + s * shifted[:, 0] + c * shifted[:, 1]
    return np.column_stack((rx, ry))


def _make_rounded_polygon(
    vertices: List[Tuple[float, float]],
    corner_blend_frac: float = 0.12,
    points_per_edge: int = 20,
) -> np.ndarray:
    """Generate a closed polygon with realistic hand-rounded corners via quadratic Bezier arcs."""
    k = len(vertices)
    verts = [np.asarray(v, dtype=np.float64) for v in vertices]
    segments: List[np.ndarray] = []
    for i in range(k):
        p_prev = verts[(i - 1) % k]
        p_curr = verts[i]
        p_next = verts[(i + 1) % k]
        a_start = p_curr + corner_blend_frac * (p_prev - p_curr)
        a_end = p_curr + corner_blend_frac * (p_next - p_curr)
        next_start = p_next + corner_blend_frac * (p_curr - p_next)

        # Quadratic Bezier corner arc around p_curr
        t_arc = np.linspace(0.0, 1.0, 7, endpoint=False)[:, None]
        arc = ((1.0 - t_arc) ** 2) * a_start + 2.0 * (1.0 - t_arc) * t_arc * p_curr + (t_arc ** 2) * a_end
        edge = np.linspace(a_end, next_start, points_per_edge, endpoint=(i == k - 1))
        segments.append(arc)
        segments.append(edge)
    return np.vstack(segments)


# ---------------------------------------------------------------------------
# 8. Protocol Conformance, Lazy Export & Immutability
# ---------------------------------------------------------------------------

def test_lazy_package_export_keeps_preprocessor_cv2_free():
    """Importing src.shapes or StrokePreprocessor must not load cv2 until ShapeRecognizer is accessed."""
    code = (
        "import sys; "
        "import src.shapes; "
        "from src.shapes import StrokePreprocessor; "
        "assert 'cv2' not in sys.modules, 'cv2 loaded eagerly on src.shapes import!'; "
        "from src.shapes import ShapeRecognizer; "
        "assert 'cv2' in sys.modules"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

    import src.shapes as shapes_pkg

    with pytest.raises(AttributeError):
        _ = shapes_pkg.NonExistentSymbol  # type: ignore[attr-defined]


def test_recognizer_protocol_immutability_and_config_validation():
    """ShapeRecognizer satisfies ShapeRecognizerProtocol, validates config, and never mutates input."""
    rec = ShapeRecognizer()
    assert isinstance(rec, ShapeRecognizerProtocol)

    # Config bounds validation
    with pytest.raises(ValueError):
        ShapeRecognizer(min_confidence=0.0)
    with pytest.raises(ValueError):
        ShapeRecognizer(min_confidence=1.2)
    with pytest.raises(ValueError):
        ShapeRecognizer(line_snap_deg=-1.0)
    with pytest.raises(ValueError):
        ShapeRecognizer(circle_aspect_threshold=0.0)
    with pytest.raises(ValueError):
        ShapeRecognizer(rect_angle_tol_deg=45.0)
    with pytest.raises(ValueError):
        ShapeRecognizer(rect_axis_snap_deg=-2.0)
    with pytest.raises(ValueError):
        ShapeRecognizer(square_aspect_threshold=1.1)

    # Caller input immutability & determinism across list, ndarray, __call__, and recognize_preprocessed
    circle_pts = _make_circle(center=(300.0, 240.0), radius=95.0, n=75)
    raw_list: List[Tuple[float, float]] = [(float(x), float(y)) for x, y in circle_pts]
    raw_list_copy = list(raw_list)
    raw_arr = circle_pts.copy()
    raw_arr_copy = raw_arr.copy()

    fit1 = rec.recognize(raw_list)
    fit2 = rec(raw_arr)
    fit3 = rec.recognize_preprocessed(rec.preprocessor.preprocess(raw_list))

    assert raw_list == raw_list_copy
    np.testing.assert_array_equal(raw_arr, raw_arr_copy)
    assert fit1.is_valid and fit1.shape_type == ShapeType.CIRCLE
    assert fit1 == fit2 == fit3

    # Short / empty / stationary inputs cleanly return ShapeType.NONE (confidence == 0.0)
    for bad in ([], [(100.0, 100.0)] * 25, _make_line((10.0, 10.0), (22.0, 10.0), n=8)):
        res_none = rec.recognize(bad)
        assert res_none.shape_type == ShapeType.NONE
        assert res_none.confidence == 0.0
        assert not res_none.is_valid


# ---------------------------------------------------------------------------
# 9. Primitive Classification & Snap Thresholds
# ---------------------------------------------------------------------------

def test_recognizer_line_axis_snapping_and_monotonic_guard():
    """Line snaps to exact H/V when tilt < 6 deg, preserves diagonals, and rejects folded curves."""
    rec = ShapeRecognizer()

    # Slight horizontal tilt (4.0 deg < 6.0 deg) -> exact horizontal snap (y0 == y1)
    dy_4deg = 300.0 * math.tan(math.radians(4.0))
    horiz_4deg = _make_line((100.0, 200.0), (400.0, 200.0 + dy_4deg), n=50)
    fit_h = rec.recognize([(float(x), float(y)) for x, y in horiz_4deg])
    assert fit_h.shape_type == ShapeType.LINE
    assert fit_h.confidence >= 0.75
    assert fit_h.vertices is not None and len(fit_h.vertices) == 2
    assert fit_h.vertices[0][1] == pytest.approx(fit_h.vertices[1][1], abs=1e-9)
    assert fit_h.vertices[0][0] < fit_h.vertices[1][0]

    # Reverse drawing direction preserves start->end vertex ordering
    fit_h_rev = rec.recognize([(float(x), float(y)) for x, y in horiz_4deg[::-1]])
    assert fit_h_rev.shape_type == ShapeType.LINE
    assert fit_h_rev.vertices is not None
    assert fit_h_rev.vertices[0][0] > fit_h_rev.vertices[1][0]

    # Slight vertical tilt (4.5 deg < 6.0 deg) -> exact vertical snap (x0 == x1)
    dx_4deg = 280.0 * math.tan(math.radians(4.5))
    vert_4deg = _make_line((300.0, 100.0), (300.0 + dx_4deg, 380.0), n=50)
    fit_v = rec.recognize([(float(x), float(y)) for x, y in vert_4deg])
    assert fit_v.shape_type == ShapeType.LINE
    assert fit_v.vertices is not None
    assert fit_v.vertices[0][0] == pytest.approx(fit_v.vertices[1][0], abs=1e-9)

    # Diagonal line (12 deg > 6 deg) must NOT snap flat
    dy_12deg = 300.0 * math.tan(math.radians(12.0))
    diag_12deg = _make_line((100.0, 200.0), (400.0, 200.0 + dy_12deg), n=50)
    fit_d = rec.recognize([(float(x), float(y)) for x, y in diag_12deg])
    assert fit_d.shape_type == ShapeType.LINE
    assert fit_d.vertices is not None
    assert abs(fit_d.vertices[1][1] - fit_d.vertices[0][1]) > 50.0

    # Folded curve (forward 250 px then backward 90 px along same line) rejected by monotonic check
    folded_partial = np.vstack((
        _make_line((100.0, 200.0), (350.0, 200.0), n=40),
        _make_line((350.0, 200.0), (260.0, 202.0), n=20),
    ))
    assert rec.recognize(folded_partial).shape_type == ShapeType.NONE


def test_recognizer_circle_vs_ellipse_snap_and_orientation():
    """Aspect >= 0.85 snaps to CIRCLE; < 0.85 returns ELLIPSE with accurate center, semi-axes, and angle."""
    rec = ShapeRecognizer()

    # Nearly circular ellipse (ry/rx = 90/100 = 0.90 >= 0.85) -> snaps to CIRCLE
    near_circ = _make_ellipse(center=(320.0, 240.0), rx=100.0, ry=90.0, angle_deg=28.0, n=90)
    fit_c = rec.recognize(near_circ)
    assert fit_c.shape_type == ShapeType.CIRCLE
    assert fit_c.confidence >= 0.75
    assert fit_c.center is not None and fit_c.axes is not None
    assert fit_c.axes[0] == pytest.approx(fit_c.axes[1], abs=1e-9)
    assert fit_c.axes[0] == pytest.approx(95.0, abs=3.0)
    assert fit_c.angle_deg == 0.0

    # Slightly overshot freehand circle (385 deg) still snaps cleanly to CIRCLE
    overshot = _make_circle(center=(300.0, 250.0), radius=95.0, n=95, sweep_deg=385.0)
    fit_over = rec.recognize(overshot)
    assert fit_over.shape_type == ShapeType.CIRCLE

    # True ellipses (ry/rx = 70/140 = 0.50 < 0.85) across orientations
    for deg in (0.0, 35.0, 90.0, 140.0):
        ell = _make_ellipse(center=(320.0, 240.0), rx=140.0, ry=70.0, angle_deg=deg, n=95)
        fit_e = rec.recognize(ell)
        assert fit_e.shape_type == ShapeType.ELLIPSE
        assert fit_e.confidence >= 0.75
        assert fit_e.center is not None and fit_e.axes is not None
        assert math.hypot(fit_e.center[0] - 320.0, fit_e.center[1] - 240.0) < 3.0
        assert fit_e.axes[0] == pytest.approx(140.0, abs=4.0)
        assert fit_e.axes[1] == pytest.approx(70.0, abs=4.0)
        ang_diff = min(abs(fit_e.angle_deg - deg), 180.0 - abs(fit_e.angle_deg - deg))
        assert ang_diff < 3.0


def test_recognizer_triangle_variants_and_rounded_corners():
    """Equilateral, right, isosceles, obtuse, and rounded-corner triangles classify as TRIANGLE."""
    rec = ShapeRecognizer()

    triangle_sets = {
        "equilateral": [(200.0, 320.0), (400.0, 320.0), (300.0, 146.8)],
        "right_angled": [(180.0, 140.0), (180.0, 340.0), (420.0, 340.0)],
        "isosceles_tall": [(250.0, 360.0), (390.0, 360.0), (320.0, 110.0)],
        "obtuse": [(140.0, 300.0), (440.0, 300.0), (230.0, 210.0)],
    }
    for name, verts in triangle_sets.items():
        stroke = _make_polygon(verts, points_per_edge=22)
        fit = rec.recognize(stroke)
        assert fit.shape_type == ShapeType.TRIANGLE, f"{name} got {fit.shape_type}"
        assert fit.confidence >= 0.75
        assert fit.vertices is not None and len(fit.vertices) == 3

    # Hand-rounded corners on an equilateral triangle still recover crisp 3-vertex TRIANGLE
    rounded_tri = _make_rounded_polygon([(200.0, 320.0), (400.0, 320.0), (300.0, 146.8)], corner_blend_frac=0.11)
    fit_rt = rec.recognize(rounded_tri)
    assert fit_rt.shape_type == ShapeType.TRIANGLE
    assert fit_rt.vertices is not None and len(fit_rt.vertices) == 3


def test_recognizer_rectangle_axis_align_square_snap_and_angle_bounds():
    """Verify < 10 deg axis-align, >= 0.88 Square snap, tilted rectangles, and non-90 deg parallelogram rejection."""
    rec = ShapeRecognizer()

    # 1. Nearly square (190 x 205 -> ratio 0.927 >= 0.88) tilted by 6 deg (< 10 deg)
    # Must both axis-align (angle_deg == 0) AND snap to equal-side Square!
    near_sq = _rotate_points(
        _make_polygon([(220.0, 140.0), (410.0, 140.0), (410.0, 345.0), (220.0, 345.0)], points_per_edge=20),
        angle_deg=6.0,
    )
    fit_sq = rec.recognize(near_sq)
    assert fit_sq.shape_type == ShapeType.RECTANGLE
    assert fit_sq.confidence >= 0.75
    assert fit_sq.angle_deg == pytest.approx(0.0, abs=1e-9)
    assert fit_sq.vertices is not None and len(fit_sq.vertices) == 4
    v = np.asarray(fit_sq.vertices)
    side_lens = np.hypot(np.roll(v[:, 0], -1) - v[:, 0], np.roll(v[:, 1], -1) - v[:, 1])
    assert float(np.max(side_lens) - np.min(side_lens)) < 1e-6
    # Axis-aligned edges: horizontal top/bottom and vertical left/right
    xs_unique = np.unique(np.round(v[:, 0], 5))
    ys_unique = np.unique(np.round(v[:, 1], 5))
    assert len(xs_unique) == 2 and len(ys_unique) == 2

    # 2. Elongated rectangle (280 x 140 -> ratio 0.50 < 0.88) rotated by 28 deg (>= 10 deg)
    rot_rect = _rotate_points(
        _make_rounded_polygon([(180.0, 170.0), (460.0, 170.0), (460.0, 310.0), (180.0, 310.0)], corner_blend_frac=0.09),
        angle_deg=28.0,
    )
    fit_rr = rec.recognize(rot_rect)
    assert fit_rr.shape_type == ShapeType.RECTANGLE
    assert fit_rr.vertices is not None and len(fit_rr.vertices) == 4
    assert abs(fit_rr.angle_deg) > 15.0
    vr = np.asarray(fit_rr.vertices)
    r_sides = np.sort(np.hypot(np.roll(vr[:, 0], -1) - vr[:, 0], np.roll(vr[:, 1], -1) - vr[:, 1]))
    assert r_sides[-1] / r_sides[0] == pytest.approx(2.0, abs=0.15)

    # 3. Skewed parallelogram / diamond with 50 deg & 130 deg angles (outside 90 +/- 22 deg) must NOT match RECTANGLE
    skew_para = _make_polygon([(160.0, 320.0), (360.0, 320.0), (450.0, 170.0), (250.0, 170.0)], points_per_edge=22)
    fit_para = rec.recognize(skew_para)
    assert fit_para.shape_type != ShapeType.RECTANGLE


# ---------------------------------------------------------------------------
# 10. 4D Invariance Matrix (CW/CCW, Start Corner/Mid-Edge, Scale, Rotation + Noise)
# ---------------------------------------------------------------------------

def test_recognizer_invariance_to_direction_start_scale_and_rotation():
    """Achieve >= 98% accuracy across CW/CCW, start offsets, scales, and 0..360 rotations with noise & hold tails."""
    rec = ShapeRecognizer()
    rng = np.random.default_rng(2026)

    passed = 0
    total = 0
    mismatches: List[str] = []

    for scale in (0.55, 1.0, 1.45):
        jitter = 1.6 * min(scale, 1.0)
        for deg in (0.0, 5.0, 33.0, 90.0, 142.0, 255.0):
            for reverse in (False, True):
                # 1. Line
                ln = _rotate_points(_make_line((320.0 - 140.0 * scale, 240.0), (320.0 + 140.0 * scale, 240.0), n=48), deg)
                if reverse:
                    ln = ln[::-1]
                ln_noisy = _append_stationary_tail(ln + rng.normal(0.0, jitter, ln.shape), count=28, jitter_std_px=jitter, seed=total)
                r_ln = rec.recognize(ln_noisy)
                total += 1
                if r_ln.shape_type == ShapeType.LINE:
                    passed += 1
                else:
                    mismatches.append(f"LINE s={scale} deg={deg} rev={reverse} -> {r_ln.shape_type}")

                # 2. Circle (with ~8% gap)
                circ = _rotate_points(_make_circle((320.0, 240.0), radius=95.0 * scale, n=80, sweep_deg=332.0), deg)
                if reverse:
                    circ = circ[::-1]
                circ_noisy = _append_stationary_tail(circ + rng.normal(0.0, jitter, circ.shape), count=28, jitter_std_px=jitter, seed=total)
                r_c = rec.recognize(circ_noisy)
                total += 1
                if r_c.shape_type == ShapeType.CIRCLE:
                    passed += 1
                else:
                    mismatches.append(f"CIRCLE s={scale} deg={deg} rev={reverse} -> {r_c.shape_type}")

                # 3. Ellipse
                ell = _rotate_points(_make_ellipse((320.0, 240.0), rx=135.0 * scale, ry=70.0 * scale, angle_deg=0.0, n=85, sweep_deg=340.0), deg)
                if reverse:
                    ell = ell[::-1]
                ell_noisy = _append_stationary_tail(ell + rng.normal(0.0, jitter, ell.shape), count=28, jitter_std_px=jitter, seed=total)
                r_e = rec.recognize(ell_noisy)
                total += 1
                if r_e.shape_type == ShapeType.ELLIPSE:
                    passed += 1
                else:
                    mismatches.append(f"ELLIPSE s={scale} deg={deg} rev={reverse} -> {r_e.shape_type}")

                # 4. Triangle (rotated start corner via cyclic vertex shift + 12% gap)
                tri_verts = [
                    (320.0 - 95.0 * scale, 240.0 + 75.0 * scale),
                    (320.0 + 95.0 * scale, 240.0 + 75.0 * scale),
                    (320.0, 240.0 - 90.0 * scale),
                ]
                shift = total % 3
                tri_verts = tri_verts[shift:] + tri_verts[:shift]
                tri = _rotate_points(_make_polygon(tri_verts, points_per_edge=22, tail_gap_px=20.0 * scale), deg)
                if reverse:
                    tri = tri[::-1]
                tri_noisy = _append_stationary_tail(tri + rng.normal(0.0, jitter, tri.shape), count=28, jitter_std_px=jitter, seed=total)
                r_t = rec.recognize(tri_noisy)
                total += 1
                if r_t.shape_type == ShapeType.TRIANGLE:
                    passed += 1
                else:
                    mismatches.append(f"TRIANGLE s={scale} deg={deg} rev={reverse} -> {r_t.shape_type}")

                # 5. Mid-edge-started Square & Gapped Rectangle
                hw, hh = 95.0 * scale, 95.0 * scale
                sq_raw = _make_polygon(
                    [(320.0 - hw, 240.0 - hh), (320.0 + hw, 240.0 - hh), (320.0 + hw, 240.0 + hh), (320.0 - hw, 240.0 + hh)],
                    points_per_edge=20,
                )
                sq_mid = _rotate_points(np.roll(sq_raw, 10, axis=0), deg)
                if reverse:
                    sq_mid = sq_mid[::-1]
                sq_noisy = _append_stationary_tail(sq_mid + rng.normal(0.0, jitter, sq_mid.shape), count=28, jitter_std_px=jitter, seed=total)
                r_sq = rec.recognize(sq_noisy)
                total += 1
                if r_sq.shape_type == ShapeType.RECTANGLE:
                    passed += 1
                else:
                    mismatches.append(f"SQUARE s={scale} deg={deg} rev={reverse} -> {r_sq.shape_type}")

    accuracy = passed / float(total)
    assert accuracy >= 0.98, f"Noisy invariance accuracy {accuracy:.3f} < 0.98 ({len(mismatches)} failures: {mismatches[:8]})"


# ---------------------------------------------------------------------------
# 11. Anti-False-Positive Guard (Letters, Spirals & Scribbles -> NONE)
# ---------------------------------------------------------------------------

def test_recognizer_rejects_handwriting_letters_spirals_and_scribbles():
    """Letters (S, M, W, 8, B, P, 6, C, U, Z, L), spirals, waves, and scribbles must return ShapeType.NONE."""
    rec = ShapeRecognizer()
    rng = np.random.default_rng(99)
    t = np.linspace(0.0, 1.0, 100)

    negative_strokes = {
        "letter_S": np.column_stack((300.0 + 65.0 * np.sin(2.0 * math.pi * t), 140.0 + 220.0 * t)),
        "letter_M": _make_polygon([(150, 350), (180, 150), (260, 280), (340, 150), (370, 350)], close=False),
        "letter_W": _make_polygon([(150, 150), (190, 350), (260, 210), (330, 350), (370, 150)], close=False),
        "figure_8_symmetric": np.column_stack((
            300.0 + 80.0 * np.sin(2.0 * math.pi * t),
            250.0 + 120.0 * np.sin(2.0 * math.pi * t) * np.cos(2.0 * math.pi * t),
        )),
        "figure_8_asymmetric": np.vstack((
            np.column_stack((
                300.0 + 55.0 * np.sin(np.linspace(0.0, 2.0 * math.pi, 55)),
                195.0 - 55.0 * np.cos(np.linspace(0.0, 2.0 * math.pi, 55)),
            )),
            np.column_stack((
                300.0 - 85.0 * np.sin(np.linspace(0.0, 2.0 * math.pi, 55)),
                335.0 - 85.0 * np.cos(np.linspace(0.0, 2.0 * math.pi, 55)),
            )),
        )),
        "letter_B_two_lobes": np.vstack((
            _make_line((200.0, 360.0), (200.0, 140.0), n=30),
            np.column_stack((
                200.0 + 80.0 * np.sin(np.linspace(0.0, math.pi, 30)),
                195.0 - 55.0 * np.cos(np.linspace(0.0, math.pi, 30)),
            )),
            np.column_stack((
                200.0 + 90.0 * np.sin(np.linspace(0.0, math.pi, 35)),
                305.0 - 55.0 * np.cos(np.linspace(0.0, math.pi, 35)),
            )),
        )),
        "letter_P_closed_stem": np.vstack((
            _make_line((220.0, 380.0), (220.0, 140.0), n=35),
            np.column_stack((
                220.0 + 95.0 * np.sin(np.linspace(0.0, math.pi, 45)),
                200.0 - 60.0 * np.cos(np.linspace(0.0, math.pi, 45)),
            )),
        )),
        "digit_6": np.vstack((
            np.column_stack((
                290.0 - 70.0 * np.sin(np.linspace(0.0, 0.9 * math.pi, 35)),
                140.0 + 190.0 * (1.0 - np.cos(np.linspace(0.0, 0.5 * math.pi, 35))),
            )),
            _make_circle(center=(280.0, 310.0), radius=55.0, n=55),
        )),
        "letter_C": _make_circle(center=(320.0, 240.0), radius=100.0, n=70, sweep_deg=260.0),
        "letter_U": _make_polygon([(200, 140), (200, 320), (340, 320), (340, 140)], close=False),
        "letter_Z": _make_polygon([(180, 160), (380, 160), (180, 340), (380, 340)], close=False),
        "letter_L": _make_polygon([(200, 120), (200, 340), (360, 340)], close=False),
        "spiral_two_turns": np.column_stack((
            300.0 + np.linspace(20.0, 130.0, 130) * np.cos(np.linspace(0.0, 4.3 * math.pi, 130)),
            250.0 + np.linspace(20.0, 130.0, 130) * np.sin(np.linspace(0.0, 4.3 * math.pi, 130)),
        )),
        "sine_wave": np.column_stack((
            np.linspace(100.0, 500.0, 100),
            240.0 + 45.0 * np.sin(np.linspace(0.0, 3.5 * math.pi, 100)),
        )),
        "folded_hairpin": np.vstack((
            _make_line((100.0, 200.0), (360.0, 200.0), n=45),
            _make_line((360.0, 200.0), (106.0, 204.0), n=45),
        )),
        "zigzag_scribble": _make_polygon(
            [(120, 200), (200, 120), (240, 300), (320, 130), (380, 310), (460, 180)],
            close=False,
        ),
        "random_walk_scribble": np.cumsum(rng.normal(0.0, 14.0, size=(120, 2)), axis=0) + np.array([320.0, 240.0]),
    }

    for name, stroke in negative_strokes.items():
        fit = rec.recognize([(float(x), float(y)) for x, y in stroke])
        assert fit.shape_type == ShapeType.NONE, (
            f"False positive on {name}: matched {fit.shape_type} (conf={fit.confidence:.3f})"
        )
        assert fit.confidence == 0.0
        assert not fit.is_valid


# ---------------------------------------------------------------------------
# 12. End-to-End Recognition Performance Budget (< 2.0 ms per stroke)
# ---------------------------------------------------------------------------

def test_recognizer_execution_latency_below_2_milliseconds():
    """Average end-to-end classification latency (preprocess + recognize) must stay < 2.0 ms/stroke."""
    rec = ShapeRecognizer()
    rng = np.random.default_rng(2027)

    raw_workloads = [
        _make_line((120.0, 180.0), (460.0, 290.0), n=80, uneven=True),
        _make_circle((320.0, 240.0), radius=105.0, n=110, sweep_deg=348.0, uneven=True),
        _make_ellipse((320.0, 240.0), rx=145.0, ry=72.0, angle_deg=32.0, n=110),
        _make_polygon([(200.0, 320.0), (410.0, 320.0), (305.0, 145.0)], points_per_edge=30),
        _make_polygon([(180.0, 160.0), (450.0, 160.0), (450.0, 320.0), (180.0, 320.0)], points_per_edge=26),
    ]
    strokes: List[List[Tuple[float, float]]] = []
    for i, base in enumerate(raw_workloads):
        noisy = base + rng.normal(0.0, 2.0, size=base.shape)
        held = _append_stationary_tail(noisy, count=35, jitter_std_px=2.0, seed=i)
        strokes.append([(float(x), float(y)) for x, y in held])

    # Warm-up pass
    for s in strokes:
        assert rec.recognize(s).is_valid

    iterations = 120
    t0 = time.perf_counter()
    for _ in range(iterations):
        for s in strokes:
            res = rec.recognize(s)
            assert res.is_valid
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    ms_per_stroke = elapsed_ms / float(iterations * len(strokes))

    assert ms_per_stroke < 2.0, f"ShapeRecognizer too slow: {ms_per_stroke:.4f} ms/stroke (budget < 2.0 ms)"


# ===========================================================================
# [T14] Statistical Noisy Shape Suite (>= 95% Accuracy) & Mouse Sandbox Tests
# ===========================================================================

def _apply_realistic_air_noise(
    pts: np.ndarray,
    rng: np.random.Generator,
    *,
    with_hold_tail: bool = True,
) -> List[Tuple[float, float]]:
    """Inject realistic 60 FPS hand-tracking Gaussian jitter, dense hold tail, and occasional flick."""
    xs, ys = pts[:, 0], pts[:, 1]
    diag = max(32.0, math.hypot(float(xs.max() - xs.min()), float(ys.max() - ys.min())))
    sigma = float(rng.uniform(0.006, 0.014)) * diag
    noisy = pts + rng.normal(0.0, sigma, size=pts.shape)

    if with_hold_tail:
        hold_count = int(rng.integers(24, 46))
        tail_sigma = max(1.2, 0.85 * sigma)
        tail = noisy[-1] + rng.normal(0.0, tail_sigma, size=(hold_count, 2))
        noisy = np.vstack((noisy, tail))
        if float(rng.random()) < 0.30:
            flick = noisy[-1:] + rng.uniform(-10.0, 10.0, size=(1, 2))
            noisy = np.vstack((noisy, flick))

    return [(float(x), float(y)) for x, y in noisy]


def _make_gapped_or_rounded_polygon(
    vertices: List[Tuple[float, float]],
    *,
    points_per_edge: int = 24,
    corner_blend_frac: float = 0.0,
    gap_diag_frac: float = 0.0,
) -> np.ndarray:
    """Build a closed polygon with optional Bezier corner rounding and a start-to-end gap."""
    if corner_blend_frac > 0.0:
        pts = _make_rounded_polygon(
            vertices,
            corner_blend_frac=corner_blend_frac,
            points_per_edge=points_per_edge,
        )
    else:
        pts = _make_polygon(vertices, points_per_edge=points_per_edge, close=True)

    if gap_diag_frac > 0.0:
        xs, ys = pts[:, 0], pts[:, 1]
        diag = math.hypot(float(xs.max() - xs.min()), float(ys.max() - ys.min()))
        target_gap = gap_diag_frac * diag
        for idx in range(len(pts) - 1, 10, -1):
            if float(np.linalg.norm(pts[idx] - pts[0])) >= target_gap:
                pts = pts[: idx + 1]
                break
    return pts


def _assert_valid_geometry_payload(fit: ShapeFitResult, expected_type: ShapeType) -> None:
    """Verify ShapeFitResult payload invariants (vertices count, finite positive axes, confidence)."""
    assert fit.is_valid
    assert fit.shape_type == expected_type
    assert 0.75 <= fit.confidence <= 1.0
    assert math.isfinite(fit.angle_deg)

    if expected_type in (ShapeType.LINE, ShapeType.TRIANGLE, ShapeType.RECTANGLE):
        expected_v = {
            ShapeType.LINE: 2,
            ShapeType.TRIANGLE: 3,
            ShapeType.RECTANGLE: 4,
        }[expected_type]
        assert fit.vertices is not None and len(fit.vertices) == expected_v
        v = np.asarray(fit.vertices, dtype=np.float64)
        assert bool(np.all(np.isfinite(v)))
        if expected_type == ShapeType.LINE:
            assert math.hypot(float(v[1, 0] - v[0, 0]), float(v[1, 1] - v[0, 1])) >= 25.0
        else:
            nxt = np.vstack((v[1:], v[:1]))
            area2 = abs(float(np.dot(v[:, 0], nxt[:, 1]) - np.dot(nxt[:, 0], v[:, 1])))
            assert area2 > 100.0
    else:
        assert fit.center is not None and len(fit.center) == 2
        assert math.isfinite(fit.center[0]) and math.isfinite(fit.center[1])
        assert fit.axes is not None and len(fit.axes) == 2
        rx, ry = fit.axes
        assert math.isfinite(rx) and math.isfinite(ry) and rx > 0.0 and ry > 0.0
        if expected_type == ShapeType.CIRCLE:
            assert rx == pytest.approx(ry, abs=1e-6)
            assert fit.angle_deg == pytest.approx(0.0, abs=1e-9)
        else:
            assert rx > ry
            assert 0.0 <= fit.angle_deg < 180.0


def test_t14_statistical_noisy_positive_dataset_above_95_percent():
    """Verify >= 95% recognition accuracy across >= 30 noisy samples per class (150 total)."""
    rec = ShapeRecognizer()
    rng = np.random.default_rng(20261208)
    samples_per_class = 30  # >= 20 required per class

    class_counts = {
        ShapeType.LINE: [0, 0],
        ShapeType.TRIANGLE: [0, 0],
        ShapeType.RECTANGLE: [0, 0],
        ShapeType.CIRCLE: [0, 0],
        ShapeType.ELLIPSE: [0, 0],
    }
    failures: List[str] = []

    # 1. LINE (30 samples: horizontal, vertical, diagonal)
    for i in range(samples_per_class):
        length = float(rng.uniform(75.0, 480.0))
        variant = i % 3
        if variant == 0:
            deg = float(rng.uniform(-5.3, 5.3))  # horizontal snap range
        elif variant == 1:
            deg = 90.0 + float(rng.uniform(-5.3, 5.3))  # vertical snap range
        else:
            deg = float(rng.uniform(0.0, 360.0))  # arbitrary diagonal
        n = int(rng.integers(36, 95))
        t = np.linspace(0.0, 1.0, n) ** float(rng.uniform(0.75, 1.5))
        pts = _rotate_points(
            np.column_stack((640.0 - 0.5 * length + length * t, np.full(n, 360.0))),
            deg,
            center=(640.0, 360.0),
        )
        if i % 2 == 1:
            pts = pts[::-1]
        stroke = _apply_realistic_air_noise(pts, rng, with_hold_tail=bool(i % 4 != 0))
        fit = rec.recognize(stroke)
        class_counts[ShapeType.LINE][1] += 1
        if fit.shape_type == ShapeType.LINE:
            _assert_valid_geometry_payload(fit, ShapeType.LINE)
            class_counts[ShapeType.LINE][0] += 1
        else:
            failures.append(f"LINE#{i}(deg={deg:.1f}, len={length:.0f}) -> {fit.shape_type}")

    # 2. TRIANGLE (30 samples: equilateral, isosceles, right, obtuse, rotated)
    for i in range(samples_per_class):
        scale = float(rng.uniform(80.0, 215.0))
        kind = i % 4
        if kind == 0:  # equilateral
            verts = [(640.0 - scale, 360.0 + 0.58 * scale), (640.0 + scale, 360.0 + 0.58 * scale), (640.0, 360.0 - 1.15 * scale)]
        elif kind == 1:  # isosceles
            verts = [(640.0 - 0.65 * scale, 360.0 + scale), (640.0 + 0.65 * scale, 360.0 + scale), (640.0, 360.0 - 1.2 * scale)]
        elif kind == 2:  # right-angled
            verts = [(640.0 - scale, 360.0 - 0.8 * scale), (640.0 - scale, 360.0 + 0.8 * scale), (640.0 + 1.1 * scale, 360.0 + 0.8 * scale)]
        else:  # obtuse
            verts = [(640.0 - 1.25 * scale, 360.0 + 0.5 * scale), (640.0 + 1.25 * scale, 360.0 + 0.5 * scale), (640.0 - 0.25 * scale, 360.0 - 0.55 * scale)]

        gap = 0.0 if i % 4 == 0 else float(rng.uniform(0.0, 0.16))
        pts = _make_gapped_or_rounded_polygon(
            verts,
            points_per_edge=24,
            corner_blend_frac=float(rng.uniform(0.0, 0.09)),
            gap_diag_frac=gap,
        )
        if gap == 0.0 and i % 4 == 0:
            pts = np.roll(pts, int(rng.integers(5, 25)), axis=0)
        pts = _rotate_points(pts, float(rng.uniform(0.0, 360.0)), center=(640.0, 360.0))
        if i % 2 == 1:
            pts = pts[::-1]
        stroke = _apply_realistic_air_noise(pts, rng, with_hold_tail=True)
        fit = rec.recognize(stroke)
        class_counts[ShapeType.TRIANGLE][1] += 1
        if fit.shape_type == ShapeType.TRIANGLE:
            _assert_valid_geometry_payload(fit, ShapeType.TRIANGLE)
            class_counts[ShapeType.TRIANGLE][0] += 1
        else:
            failures.append(f"TRIANGLE#{i}(kind={kind}) -> {fit.shape_type}")

    # 3. RECTANGLE & Square (30 samples: 15 Squares + 15 Rectangles, axis-aligned & rotated)
    for i in range(samples_per_class):
        w = float(rng.uniform(95.0, 330.0))
        is_square_case = i % 2 == 0
        h = w * (float(rng.uniform(0.91, 1.0)) if is_square_case else float(rng.uniform(0.35, 0.78)))
        verts = [
            (640.0 - 0.5 * w, 360.0 - 0.5 * h),
            (640.0 + 0.5 * w, 360.0 - 0.5 * h),
            (640.0 + 0.5 * w, 360.0 + 0.5 * h),
            (640.0 - 0.5 * w, 360.0 + 0.5 * h),
        ]
        gap = 0.0 if i % 3 == 0 else float(rng.uniform(0.0, 0.16))
        pts = _make_gapped_or_rounded_polygon(
            verts,
            points_per_edge=22,
            corner_blend_frac=float(rng.uniform(0.0, 0.09)),
            gap_diag_frac=gap,
        )
        if gap == 0.0 and i % 3 == 0:
            pts = np.roll(pts, int(rng.integers(4, 24)), axis=0)
        deg = float(rng.uniform(-8.5, 8.5)) if i % 3 == 0 else float(rng.uniform(0.0, 360.0))
        pts = _rotate_points(pts, deg, center=(640.0, 360.0))
        if i % 2 == 1:
            pts = pts[::-1]
        stroke = _apply_realistic_air_noise(pts, rng, with_hold_tail=True)
        fit = rec.recognize(stroke)
        class_counts[ShapeType.RECTANGLE][1] += 1
        if fit.shape_type == ShapeType.RECTANGLE:
            _assert_valid_geometry_payload(fit, ShapeType.RECTANGLE)
            class_counts[ShapeType.RECTANGLE][0] += 1
        else:
            failures.append(f"RECT#{i}(sq={is_square_case}, deg={deg:.1f}) -> {fit.shape_type}")

    # 4. CIRCLE (30 samples: radii 40..175 px, aspect 0.89..1.00, gaps & overshoots)
    for i in range(samples_per_class):
        rx = float(rng.uniform(42.0, 175.0))
        ry = rx * float(rng.uniform(0.89, 1.00))
        sweep = float(rng.uniform(326.0, 382.0))
        n = int(rng.integers(65, 125))
        u = np.linspace(0.0, 1.0, n)
        u = u + 0.04 * np.sin(3.0 * math.pi * u)
        th = np.deg2rad(float(rng.uniform(0.0, 360.0)) + u * sweep)
        pts = _rotate_points(
            np.column_stack((640.0 + rx * np.cos(th), 360.0 + ry * np.sin(th))),
            float(rng.uniform(0.0, 180.0)),
            center=(640.0, 360.0),
        )
        if i % 2 == 1:
            pts = pts[::-1]
        stroke = _apply_realistic_air_noise(pts, rng, with_hold_tail=True)
        fit = rec.recognize(stroke)
        class_counts[ShapeType.CIRCLE][1] += 1
        if fit.shape_type == ShapeType.CIRCLE:
            _assert_valid_geometry_payload(fit, ShapeType.CIRCLE)
            class_counts[ShapeType.CIRCLE][0] += 1
        else:
            failures.append(f"CIRCLE#{i}(rx={rx:.0f}, ry={ry:.0f}) -> {fit.shape_type}")

    # 5. ELLIPSE (30 samples: aspect 0.32..0.77, angles 0..180 deg, gaps & overshoots)
    for i in range(samples_per_class):
        rx = float(rng.uniform(85.0, 210.0))
        ry = rx * float(rng.uniform(0.32, 0.76))
        sweep = float(rng.uniform(330.0, 378.0))
        n = int(rng.integers(70, 130))
        th = np.deg2rad(float(rng.uniform(0.0, 360.0)) + np.linspace(0.0, sweep, n))
        pts = _rotate_points(
            np.column_stack((640.0 + rx * np.cos(th), 360.0 + ry * np.sin(th))),
            float(rng.uniform(0.0, 180.0)),
            center=(640.0, 360.0),
        )
        if i % 2 == 1:
            pts = pts[::-1]
        stroke = _apply_realistic_air_noise(pts, rng, with_hold_tail=True)
        fit = rec.recognize(stroke)
        class_counts[ShapeType.ELLIPSE][1] += 1
        if fit.shape_type == ShapeType.ELLIPSE:
            _assert_valid_geometry_payload(fit, ShapeType.ELLIPSE)
            class_counts[ShapeType.ELLIPSE][0] += 1
        else:
            failures.append(f"ELLIPSE#{i}(ratio={ry/rx:.2f}) -> {fit.shape_type}")

    total_ok = sum(ok for ok, _ in class_counts.values())
    total_n = sum(n for _, n in class_counts.values())
    overall_acc = total_ok / float(total_n)

    for stype, (ok, count) in class_counts.items():
        cls_acc = ok / float(count)
        assert cls_acc >= 0.95, (
            f"{stype.value} accuracy {cls_acc:.3f} < 0.95 ({ok}/{count}); failures={failures}"
        )
    assert overall_acc >= 0.95, (
        f"Overall noisy shape accuracy {overall_acc:.3f} < 0.95 ({total_ok}/{total_n}); failures={failures}"
    )


def test_t14_negative_handwriting_scribble_and_tiny_dot_suite():
    """Verify false-positive rate <= 5% (and core negatives 0%) on S, M, W, figure-8, zig-zags, spirals, and dots."""
    rec = ShapeRecognizer()
    rng = np.random.default_rng(20261209)
    negatives: List[Tuple[str, List[Tuple[float, float]]]] = []

    # 1. Letters S, M, W (10 noisy rotated/scaled samples each = 30)
    for i in range(10):
        t = np.linspace(0.0, 1.0, 95)
        amp = float(rng.uniform(45.0, 95.0))
        h = float(rng.uniform(160.0, 300.0))
        s_pts = _rotate_points(
            np.column_stack((640.0 + amp * np.sin(2.0 * math.pi * t), (360.0 - 0.5 * h) + h * t)),
            float(rng.uniform(-35.0, 35.0)),
            center=(640.0, 360.0),
        )
        negatives.append((f"S#{i}", _apply_realistic_air_noise(s_pts, rng)))

        sc = float(rng.uniform(0.7, 1.35))
        m_pts = _rotate_points(
            _make_polygon(
                [(500, 460), (535, 240), (640, 385), (745, 240), (780, 460)],
                points_per_edge=18,
                close=False,
            ) * sc,
            float(rng.uniform(-25.0, 25.0)),
            center=(640.0 * sc, 350.0 * sc),
        )
        negatives.append((f"M#{i}", _apply_realistic_air_noise(m_pts, rng)))

        w_pts = _rotate_points(
            _make_polygon(
                [(500, 240), (545, 460), (640, 305), (735, 460), (780, 240)],
                points_per_edge=18,
                close=False,
            ) * sc,
            float(rng.uniform(-25.0, 25.0)),
            center=(640.0 * sc, 350.0 * sc),
        )
        negatives.append((f"W#{i}", _apply_realistic_air_noise(w_pts, rng)))

    # 2. Figure-8 (10 symmetric & asymmetric rotated variants)
    for i in range(10):
        t = np.linspace(0.0, 2.0 * math.pi, 110)
        r_top = float(rng.uniform(45.0, 80.0))
        r_bot = float(rng.uniform(55.0, 100.0))
        top = np.column_stack((640.0 + r_top * np.sin(t[:55]), (360.0 - r_top) + r_top * np.cos(t[:55])))
        bot = np.column_stack((640.0 - r_bot * np.sin(t[:55]), (360.0 + r_bot) - r_bot * np.cos(t[:55])))
        f8 = _rotate_points(np.vstack((top, bot)), float(rng.uniform(0.0, 360.0)), center=(640.0, 360.0))
        negatives.append((f"fig8#{i}", _apply_realistic_air_noise(f8, rng)))

    # 3. Zig-Zags (10 multi-peak open zig-zag strokes)
    for i in range(10):
        peaks = int(rng.integers(4, 7))
        zz_verts = [
            (460.0 + k * (360.0 / peaks), 270.0 if k % 2 == 0 else 450.0)
            for k in range(peaks + 1)
        ]
        zz = _rotate_points(
            _make_polygon(zz_verts, points_per_edge=16, close=False),
            float(rng.uniform(0.0, 360.0)),
            center=(640.0, 360.0),
        )
        negatives.append((f"zigzag#{i}", _apply_realistic_air_noise(zz, rng)))

    # 4. Spirals (10 inward/outward multi-turn spirals)
    for i in range(10):
        turns = float(rng.uniform(1.85, 3.4))
        th = np.linspace(0.0, turns * 2.0 * math.pi, 135)
        rad = np.linspace(18.0, float(rng.uniform(105.0, 165.0)), 135)
        if i % 2 == 1:
            rad = rad[::-1]
        sp = np.column_stack((640.0 + rad * np.cos(th), 360.0 + rad * np.sin(th)))
        negatives.append((f"spiral#{i}", _apply_realistic_air_noise(sp, rng)))

    # 5. Tiny Dots & Short Micro-Ticks (10 samples)
    for i in range(10):
        if i % 2 == 0:
            n_dot = int(rng.integers(1, 35))
            dot = np.array([640.0, 360.0]) + rng.normal(0.0, 2.0, size=(n_dot, 2))
            negatives.append((f"dot#{i}", [(float(x), float(y)) for x, y in dot]))
        else:
            short_len = float(rng.uniform(4.0, 22.0))
            tick = _make_line((640.0, 360.0), (640.0 + short_len, 360.0 + 3.0), n=10)
            negatives.append((f"micro_tick#{i}", [(float(x), float(y)) for x, y in tick]))

    false_positives: List[str] = []
    for label, stroke in negatives:
        fit = rec.recognize(stroke)
        if fit.shape_type != ShapeType.NONE or fit.is_valid or fit.confidence != 0.0:
            false_positives.append(f"{label} -> {fit.shape_type.value}({fit.confidence:.2f})")

    fp_rate = len(false_positives) / float(len(negatives))
    assert fp_rate <= 0.05, (
        f"Negative false-positive rate {fp_rate:.3f} > 0.05 ({len(false_positives)}/{len(negatives)}): {false_positives}"
    )
    assert not false_positives, f"Expected 0 false positives, got: {false_positives}"


# ---------------------------------------------------------------------------
# 14. Interactive Mouse Sandbox (`src/shapes/demo.py`) Headless Verification
# ---------------------------------------------------------------------------

def test_shapes_demo_sandbox_hold_snap_tuning_and_cli_self_test():
    """Verify `src/shapes/demo.py` mouse hold-to-snap, threshold tuning, isolation, and CLI `--self-test`."""
    import cv2

    from src.shapes.demo import ShapesDemoApp, main as demo_main

    app = ShapesDemoApp(width=1280, height=720, hold_duration_sec=0.55, min_confidence=0.75)

    # 1. Draw a freehand rectangle on the left pane and hold stationary >= 0.55 s -> snaps mid-drag!
    rect_pts = _make_polygon([(140.0, 200.0), (420.0, 200.0), (420.0, 420.0), (140.0, 420.0)], points_per_edge=18)
    t = 1.0
    app.handle_mouse(cv2.EVENT_LBUTTONDOWN, int(rect_pts[0, 0]), int(rect_pts[0, 1]), timestamp=t)
    for x, y in rect_pts[1:]:
        t += 0.010
        app.handle_mouse(cv2.EVENT_MOUSEMOVE, int(round(x)), int(round(y)), timestamp=t)

    # Partial hold (0.25 s < 0.55 s): dwell ring active, not snapped yet
    assert not app.tick(t + 0.25)
    frame_mid_dwell = app.render_frame()
    assert frame_mid_dwell.shape == (720, 1280, 3) and frame_mid_dwell.dtype == np.uint8

    # Complete 0.55 s stationary hold -> snaps to RECTANGLE before button release!
    assert app.tick(t + 0.58)
    app.handle_mouse(cv2.EVENT_LBUTTONUP, int(round(rect_pts[-1, 0])), int(round(rect_pts[-1, 1])), timestamp=t + 0.60)
    assert len(app.records) == 1
    assert app.records[0].fit.shape_type == ShapeType.RECTANGLE
    assert app.records[0].trigger_label.startswith("HOLD")

    # 2. Strict Hold-Only mode (`H` toggle): quick release without 0.55 s hold stays raw `NONE`
    app.handle_key(ord("h"))
    assert not app.classify_on_release
    line_pts = _make_line((740.0, 260.0), (1080.0, 260.0), n=30)  # drawn on right pane!
    t2 = 10.0
    app.handle_mouse(cv2.EVENT_LBUTTONDOWN, int(line_pts[0, 0]), int(line_pts[0, 1]), timestamp=t2)
    for x, y in line_pts[1:]:
        t2 += 0.008
        app.handle_mouse(cv2.EVENT_MOUSEMOVE, int(round(x)), int(round(y)), timestamp=t2)
    app.handle_mouse(cv2.EVENT_LBUTTONUP, int(line_pts[-1, 0]), int(line_pts[-1, 1]), timestamp=t2 + 0.02)
    assert len(app.records) == 2
    assert app.records[-1].trigger_label == "NO-HOLD (RAW)"
    assert app.records[-1].fit.shape_type == ShapeType.NONE

    # 3. Exercise all synthetic sample kinds (`N`), threshold tuning (`[`, `]`, `-`, `+`), colors, view, undo, clear
    for _ in range(7):
        app.handle_key(ord("n"))
    assert len(app.records) == 9
    app.handle_key(ord("["))
    app.handle_key(ord("]"))
    app.handle_key(ord("-"))
    app.handle_key(ord("+"))
    app.handle_key(ord("3"))
    app.handle_key(ord("d"))
    app.handle_key(ord("v"))
    rendered = app.render_frame()
    assert rendered.shape == (720, 1280, 3)
    app.handle_key(ord("z"))
    assert len(app.records) == 8
    app.handle_key(ord("c"))
    assert len(app.records) == 0
    assert not app.handle_key(ord("q"))

    # 4. Direct entry-point & subprocess `python -m src.shapes.demo --self-test` verification
    assert demo_main(["--self-test"]) == 0
    proc = subprocess.run(
        [sys.executable, "-m", "src.shapes.demo", "--self-test"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "[OK] ShapesDemoApp headless self-test passed" in proc.stdout


# ===========================================================================
# [T15] SnapController State Machine, Live Drag-Resize & E2E Latency Suite
# ===========================================================================

def _make_tracking_frame(
    pinch_state: PinchState,
    cursor_xy: Optional[Tuple[float, float]],
    *,
    timestamp: float = 1.0,
    dwell_duration_sec: float = 0.0,
    is_eraser_gesture: bool = False,
    tracking_status: TrackingStatus = TrackingStatus.MEASURED,
) -> HandTrackingFrame:
    """Build a synthetic `HandTrackingFrame` for deterministic `SnapController` unit tests."""
    return HandTrackingFrame(
        timestamp=timestamp,
        pose=None,
        pinch_state=pinch_state,
        cursor_xy=cursor_xy,
        pinch_progress=0.95 if pinch_state in (PinchState.PINCH_START, PinchState.PINCHING) else 0.0,
        is_eraser_gesture=is_eraser_gesture,
        tracking_status=tracking_status,
        tracker_mode=TrackerMode.KALMAN,
        dwell_duration_sec=dwell_duration_sec,
    )


class _MockSceneManager:
    """Contract-faithful `SceneManagerProtocol` stub recording live shape previews & finalization."""

    def __init__(self, width: int = 1280, height: int = 720) -> None:
        self.width: int = width
        self.height: int = height
        self.replaced_fits: List[ShapeFitResult] = []
        self.committed_shape: Optional[ShapeFitResult] = None
        self.preview_shape: Optional[ShapeFitResult] = None
        self.end_stroke_calls: int = 0

    def start_stroke(
        self,
        pt: Tuple[float, float],
        color_bgr: Tuple[int, int, int],
        thickness: int,
    ) -> None:
        self.preview_shape = None

    def continue_stroke(self, pt: Tuple[float, float]) -> None:
        pass

    def end_stroke(self) -> None:
        self.end_stroke_calls += 1
        if self.preview_shape is not None:
            self.committed_shape = self.preview_shape
            self.preview_shape = None

    def erase_at(self, pt: Tuple[float, float], radius: float) -> bool:
        return False

    def replace_active_with_shape(self, fit: ShapeFitResult) -> bool:
        if not fit.is_valid:
            return False
        self.replaced_fits.append(fit)
        self.preview_shape = fit
        return True

    def undo(self) -> bool:
        return False

    def redo(self) -> bool:
        return False

    def clear(self) -> None:
        self.replaced_fits.clear()
        self.preview_shape = None
        self.committed_shape = None

    def render_drawing_layer(self) -> np.ndarray:
        return np.zeros((self.height, self.width, 4), dtype=np.uint8)

    def compose(self, camera_bgr: np.ndarray, mode: CanvasMode) -> np.ndarray:
        return camera_bgr.copy()


class _CountingRecognizer:
    """Spy wrapper around `ShapeRecognizer` counting `.recognize()` invocations."""

    def __init__(self) -> None:
        self.inner = ShapeRecognizer()
        self.call_count: int = 0

    def recognize(self, points: List[Tuple[float, float]]) -> ShapeFitResult:
        self.call_count += 1
        return self.inner.recognize(points)


def test_snap_controller_config_validation_and_lazy_import_safety():
    """Verify SnapController validates parameters, defaults to IDLE, and preserves lazy cv2 loading."""
    # Importing SnapController & SnapState without instantiating default recognizer must not force cv2
    code = (
        "import sys; "
        "from src.shapes import SnapController, SnapState, StrokePreprocessor; "
        "assert 'cv2' not in sys.modules"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr

    ctrl = SnapController()
    assert ctrl.state == SnapState.IDLE
    assert ctrl.enabled is True
    assert ctrl.is_snapped is False
    assert ctrl.stroke_evaluated is False
    assert ctrl.active_fit is None
    assert ctrl.stroke_points == []

    with pytest.raises(ValueError):
        SnapController(hold_threshold_sec=0.0)
    with pytest.raises(ValueError):
        SnapController(hold_threshold_sec=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        SnapController(drag_deadzone_px=-1.0)
    with pytest.raises(ValueError):
        SnapController(min_scale=2.0, max_scale=1.0)
    with pytest.raises(ValueError):
        SnapController(min_line_length_px=0.0)
    with pytest.raises(ValueError):
        SnapController(max_stroke_points=8)
    with pytest.raises(TypeError):
        SnapController(recognizer=object())  # type: ignore[arg-type]


def test_snap_controller_full_lifecycle_and_1_frame_hold_trigger():
    """Verify IDLE -> TRACKING_STROKE -> SNAPPED_ADJUSTING (within 1 frame at >=0.55s) -> IDLE."""
    ctrl = SnapController(hold_threshold_sec=0.55)
    scene = _MockSceneManager()
    assert isinstance(scene, SceneManagerProtocol)

    circle_pts = _make_circle(center=(400.0, 320.0), radius=100.0, n=72)

    # 1. HOVER keeps state in IDLE
    assert ctrl.update(_make_tracking_frame(PinchState.HOVER, (500.0, 320.0)), scene=scene) is None
    assert ctrl.state == SnapState.IDLE

    # 2. PINCH_START transitions IDLE -> TRACKING_STROKE
    p0 = (float(circle_pts[0, 0]), float(circle_pts[0, 1]))
    assert ctrl.update(_make_tracking_frame(PinchState.PINCH_START, p0, timestamp=1.0), scene=scene) is None
    assert ctrl.state == SnapState.TRACKING_STROKE
    assert not ctrl.is_snapped

    # 3. Draw circle points while dwell < 0.55 s -> stays TRACKING_STROKE
    t = 1.0
    for x, y in circle_pts[1:]:
        t += 0.016
        res = ctrl.update(
            _make_tracking_frame(PinchState.PINCHING, (float(x), float(y)), timestamp=t, dwell_duration_sec=0.10),
            scene=scene,
        )
        assert res is None
        assert ctrl.state == SnapState.TRACKING_STROKE

    # Still below 0.55 s threshold (0.54 s) -> no snap yet
    end_xy = (float(circle_pts[-1, 0]), float(circle_pts[-1, 1]))
    assert (
        ctrl.update(
            _make_tracking_frame(PinchState.PINCHING, end_xy, timestamp=t + 0.44, dwell_duration_sec=0.54),
            scene=scene,
        )
        is None
    )
    assert ctrl.state == SnapState.TRACKING_STROKE

    # 4. Exact threshold reached (0.55 s) -> snaps cleanly within 1 single frame!
    snapped_fit = ctrl.update(
        _make_tracking_frame(PinchState.PINCHING, end_xy, timestamp=t + 0.46, dwell_duration_sec=0.55),
        scene=scene,
    )
    assert snapped_fit is not None and snapped_fit.is_valid
    assert snapped_fit.shape_type == ShapeType.CIRCLE
    assert ctrl.state == SnapState.SNAPPED_ADJUSTING
    assert ctrl.is_snapped is True
    assert ctrl.stroke_evaluated is True
    assert len(scene.replaced_fits) == 1
    assert scene.preview_shape == snapped_fit

    # 5. PINCH_STOP finalizes ShapeElement in SceneManager and resets to IDLE
    assert (
        ctrl.update(
            _make_tracking_frame(PinchState.PINCH_STOP, end_xy, timestamp=t + 0.50),
            scene=scene,
        )
        is None
    )
    assert ctrl.state == SnapState.IDLE
    assert ctrl.is_snapped is False
    assert ctrl.active_fit is None
    assert ctrl.stroke_points == []
    assert scene.end_stroke_calls == 1
    assert scene.committed_shape is not None
    assert scene.committed_shape.shape_type == ShapeType.CIRCLE


def test_snap_controller_disabled_and_non_pen_tools_block_snapping():
    """Verify enabled=False, ERASER/LASSO tools, and instant eraser gestures never snap."""
    spy = _CountingRecognizer()
    ctrl = SnapController(recognizer=spy, hold_threshold_sec=0.55, enabled=False)
    line_pts = _make_line((120.0, 240.0), (420.0, 240.0), n=45)

    def feed_held_stroke(tool: ToolType, eraser_gesture: bool = False) -> Optional[ShapeFitResult]:
        ctrl.update(
            _make_tracking_frame(
                PinchState.PINCH_START,
                (float(line_pts[0, 0]), float(line_pts[0, 1])),
                is_eraser_gesture=eraser_gesture,
            ),
            active_tool=tool,
        )
        for x, y in line_pts[1:]:
            ctrl.update(
                _make_tracking_frame(
                    PinchState.PINCHING,
                    (float(x), float(y)),
                    dwell_duration_sec=0.0,
                    is_eraser_gesture=eraser_gesture,
                ),
                active_tool=tool,
            )
        out = ctrl.update(
            _make_tracking_frame(
                PinchState.PINCHING,
                (float(line_pts[-1, 0]), float(line_pts[-1, 1])),
                dwell_duration_sec=0.80,
                is_eraser_gesture=eraser_gesture,
            ),
            active_tool=tool,
        )
        ctrl.update(_make_tracking_frame(PinchState.PINCH_STOP, None), active_tool=tool)
        return out

    # 1. Disabled via enabled=False
    assert feed_held_stroke(ToolType.PEN) is None
    assert spy.call_count == 0
    assert ctrl.state == SnapState.IDLE

    # 2. Enabled=True, but active_tool is ERASER or LASSO, or thumb+middle eraser gesture active
    ctrl.set_enabled(True)
    assert ctrl.enabled is True
    assert feed_held_stroke(ToolType.ERASER) is None
    assert feed_held_stroke(ToolType.LASSO) is None
    assert feed_held_stroke(ToolType.PEN, eraser_gesture=True) is None
    assert spy.call_count == 0

    # 3. Disabling mid-stroke / mid-SNAPPED_ADJUSTING immediately resets to IDLE
    ctrl.update(_make_tracking_frame(PinchState.PINCH_START, (float(line_pts[0, 0]), float(line_pts[0, 1]))))
    for x, y in line_pts[1:]:
        ctrl.update(_make_tracking_frame(PinchState.PINCHING, (float(x), float(y))))
    fit = ctrl.update(
        _make_tracking_frame(
            PinchState.PINCHING,
            (float(line_pts[-1, 0]), float(line_pts[-1, 1])),
            dwell_duration_sec=0.60,
        )
    )
    assert fit is not None and ctrl.state == SnapState.SNAPPED_ADJUSTING
    ctrl.enabled = False
    assert ctrl.state == SnapState.IDLE
    assert ctrl.active_fit is None


def test_snap_controller_single_shot_check_on_none_scribble():
    """When recognize() returns ShapeType.NONE, stroke is marked checked and not re-evaluated per frame."""
    spy = _CountingRecognizer()
    ctrl = SnapController(recognizer=spy, hold_threshold_sec=0.55)

    t_param = np.linspace(0.0, 1.0, 90)
    s_curve = np.column_stack((300.0 + 70.0 * np.sin(2.0 * math.pi * t_param), 140.0 + 220.0 * t_param))

    ctrl.update(_make_tracking_frame(PinchState.PINCH_START, (float(s_curve[0, 0]), float(s_curve[0, 1]))))
    for x, y in s_curve[1:]:
        ctrl.update(_make_tracking_frame(PinchState.PINCHING, (float(x), float(y)), dwell_duration_sec=0.05))

    end_pt = (float(s_curve[-1, 0]), float(s_curve[-1, 1]))
    # Hold stationary across 25 consecutive frames >= 0.55 s
    for step in range(25):
        res = ctrl.update(
            _make_tracking_frame(PinchState.PINCHING, end_pt, dwell_duration_sec=0.55 + 0.016 * step)
        )
        assert res is None
        assert ctrl.state == SnapState.TRACKING_STROKE
        assert ctrl.stroke_evaluated is True

    # Must have evaluated ONLY ONCE across all 25 stationary frames!
    assert spy.call_count == 1

    # Release and draw a valid line -> must evaluate cleanly on the new stroke
    ctrl.update(_make_tracking_frame(PinchState.PINCH_STOP, end_pt))
    assert ctrl.state == SnapState.IDLE
    assert ctrl.stroke_evaluated is False

    line = _make_line((100.0, 200.0), (380.0, 200.0), n=45)
    ctrl.update(_make_tracking_frame(PinchState.PINCH_START, (float(line[0, 0]), float(line[0, 1]))))
    for x, y in line[1:]:
        ctrl.update(_make_tracking_frame(PinchState.PINCHING, (float(x), float(y))))
    snapped = ctrl.update(
        _make_tracking_frame(PinchState.PINCHING, (float(line[-1, 0]), float(line[-1, 1])), dwell_duration_sec=0.60)
    )
    assert snapped is not None and snapped.shape_type == ShapeType.LINE
    assert spy.call_count == 2


def test_snap_controller_live_drag_resize_line_and_all_closed_shapes():
    """Verify start-pinned LINE drag and lossless center-pinned scaling for CIRCLE, ELLIPSE, TRIANGLE, RECTANGLE."""
    ctrl = SnapController(hold_threshold_sec=0.55, drag_deadzone_px=4.0)

    # 1. LINE: start vertex pinned, end vertex tracks cursor smoothly (with deadzone & min-length guard)
    line_pts = _make_line((100.0, 200.0), (360.0, 204.0), n=45)  # < 6 deg -> snaps flat horizontal!
    ctrl.update(_make_tracking_frame(PinchState.PINCH_START, (float(line_pts[0, 0]), float(line_pts[0, 1]))))
    for x, y in line_pts[1:]:
        ctrl.update(_make_tracking_frame(PinchState.PINCHING, (float(x), float(y))))
    snap_line = ctrl.update(
        _make_tracking_frame(PinchState.PINCHING, (360.0, 204.0), dwell_duration_sec=0.58)
    )
    assert snap_line is not None and snap_line.shape_type == ShapeType.LINE
    assert snap_line.vertices is not None
    v0_pinned = snap_line.vertices[0]
    assert snap_line.vertices[0][1] == pytest.approx(snap_line.vertices[1][1], abs=1e-9)

    # Micro-tremor inside 4 px deadzone keeps axis-snapped line locked
    assert ctrl.update(_make_tracking_frame(PinchState.PINCHING, (361.5, 205.5), dwell_duration_sec=0.70)) is None

    # Intentional drag to (480, 340) moves end vertex smoothly while pinning v0
    drag_line = ctrl.update(_make_tracking_frame(PinchState.PINCHING, (480.0, 340.0), dwell_duration_sec=0.0))
    assert drag_line is not None and drag_line.vertices is not None
    assert drag_line.vertices[0] == pytest.approx(v0_pinned, abs=1e-9)
    assert drag_line.vertices[1] == pytest.approx((480.0, 340.0), abs=1e-9)

    # Dragging cursor right onto v0 clamps cleanly to min_line_length_px (>= 8 px)
    clamp_line = ctrl.update(_make_tracking_frame(PinchState.PINCHING, v0_pinned, dwell_duration_sec=0.0))
    assert clamp_line is not None and clamp_line.vertices is not None
    clamped_len = math.hypot(
        clamp_line.vertices[1][0] - clamp_line.vertices[0][0],
        clamp_line.vertices[1][1] - clamp_line.vertices[0][1],
    )
    assert clamped_len == pytest.approx(ctrl.min_line_length_px, abs=1e-6)
    ctrl.update(_make_tracking_frame(PinchState.PINCH_STOP, v0_pinned))

    # 2. Closed primitives: CIRCLE, ELLIPSE, TRIANGLE, RECTANGLE center-pinned proportional scaling
    closed_cases = [
        (ShapeType.CIRCLE, _make_circle(center=(400.0, 300.0), radius=90.0, n=80)),
        (ShapeType.ELLIPSE, _make_ellipse(center=(400.0, 300.0), rx=140.0, ry=70.0, angle_deg=30.0, n=85)),
        (ShapeType.TRIANGLE, _make_polygon([(310.0, 370.0), (490.0, 370.0), (400.0, 200.0)], points_per_edge=24)),
        (ShapeType.RECTANGLE, _make_polygon([(300.0, 230.0), (500.0, 230.0), (500.0, 370.0), (300.0, 370.0)], points_per_edge=22)),
    ]

    for expected_type, pts in closed_cases:
        raw_seq = [(float(x), float(y)) for x, y in pts]
        end_xy = raw_seq[-1]
        ctrl.update(_make_tracking_frame(PinchState.PINCH_START, raw_seq[0]))
        base_fit = ctrl.update(
            _make_tracking_frame(PinchState.PINCHING, end_xy, dwell_duration_sec=0.60),
            raw_points=raw_seq,
        )
        assert base_fit is not None and base_fit.shape_type == expected_type

        if expected_type in (ShapeType.CIRCLE, ShapeType.ELLIPSE):
            assert base_fit.center is not None and base_fit.axes is not None
            cx, cy = base_fit.center
            r0 = math.hypot(end_xy[0] - cx, end_xy[1] - cy)
            # Collapse cursor onto exact center -> clamps safely (> 0), then drag out to 1.6x r0 -> lossless 1.6x!
            collapsed = ctrl.update(_make_tracking_frame(PinchState.PINCHING, (cx, cy)))
            assert collapsed is not None and collapsed.axes is not None
            assert collapsed.axes[0] >= 4.0 and collapsed.axes[1] >= 4.0

            target_xy = (cx + 1.6 * r0, cy)
            scaled = ctrl.update(_make_tracking_frame(PinchState.PINCHING, target_xy))
            assert scaled is not None and scaled.center is not None and scaled.axes is not None
            assert scaled.center == pytest.approx((cx, cy), abs=1e-9)
            assert scaled.axes[0] == pytest.approx(1.6 * base_fit.axes[0], rel=1e-5)
            assert scaled.axes[1] == pytest.approx(1.6 * base_fit.axes[1], rel=1e-5)
            assert scaled.angle_deg == pytest.approx(base_fit.angle_deg, abs=1e-9)
        else:
            assert base_fit.vertices is not None
            v_base = np.asarray(base_fit.vertices, dtype=np.float64)
            cx, cy = float(v_base[:, 0].mean()), float(v_base[:, 1].mean())
            r0 = math.hypot(end_xy[0] - cx, end_xy[1] - cy)
            base_radii = np.hypot(v_base[:, 0] - cx, v_base[:, 1] - cy)

            # Collapse through center and recover out to 1.5x r0 losslessly
            collapsed = ctrl.update(_make_tracking_frame(PinchState.PINCHING, (cx, cy)))
            assert collapsed is not None and collapsed.vertices is not None

            scaled = ctrl.update(_make_tracking_frame(PinchState.PINCHING, (cx, cy - 1.5 * r0)))
            assert scaled is not None and scaled.vertices is not None
            v_scaled = np.asarray(scaled.vertices, dtype=np.float64)
            assert float(v_scaled[:, 0].mean()) == pytest.approx(cx, abs=1e-6)
            assert float(v_scaled[:, 1].mean()) == pytest.approx(cy, abs=1e-6)
            scaled_radii = np.hypot(v_scaled[:, 0] - cx, v_scaled[:, 1] - cy)
            np.testing.assert_allclose(scaled_radii, 1.5 * base_radii, rtol=1e-5)

        ctrl.update(_make_tracking_frame(PinchState.PINCH_STOP, end_xy))
        assert ctrl.state == SnapState.IDLE


def test_snap_controller_coasting_resilience_and_scene_manager_lasso_integration():
    """Verify COASTING occlusion resilience, LOST reset, and end-to-end SceneManager + Lasso compatibility."""
    from src.scene.scene_manager import SceneManager

    ctrl = SnapController(hold_threshold_sec=0.55)
    scene = SceneManager(width=1280, height=720)

    rect_pts = _make_polygon([(240.0, 200.0), (480.0, 200.0), (480.0, 380.0), (240.0, 380.0)], points_per_edge=18)
    p0 = (float(rect_pts[0, 0]), float(rect_pts[0, 1]))
    scene.start_stroke(p0, (255, 230, 0), 5)
    ctrl.update(_make_tracking_frame(PinchState.PINCH_START, p0), scene=scene)

    for x, y in rect_pts[1:]:
        pt = (float(x), float(y))
        scene.continue_stroke(pt)
        ctrl.update(_make_tracking_frame(PinchState.PINCHING, pt, dwell_duration_sec=0.05), scene=scene)

    end_pt = (float(rect_pts[-1, 0]), float(rect_pts[-1, 1]))
    snapped = ctrl.update(
        _make_tracking_frame(PinchState.PINCHING, end_pt, dwell_duration_sec=0.60),
        scene=scene,
    )
    assert snapped is not None and snapped.shape_type == ShapeType.RECTANGLE
    assert scene.preview_shape is not None

    # Temporary COASTING frame with cursor_xy=None keeps SNAPPED_ADJUSTING alive
    assert (
        ctrl.update(
            _make_tracking_frame(PinchState.PINCHING, None, tracking_status=TrackingStatus.COASTING),
            scene=scene,
        )
        is None
    )
    assert ctrl.state == SnapState.SNAPPED_ADJUSTING

    # Live resize out by +40 px before release
    resized = ctrl.update(
        _make_tracking_frame(PinchState.PINCHING, (end_pt[0] - 40.0, end_pt[1] - 40.0)),
        scene=scene,
    )
    assert resized is not None and resized.shape_type == ShapeType.RECTANGLE

    # Release -> finalizes ShapeElement into scene.elements, immediately selectable via Lasso!
    ctrl.update(_make_tracking_frame(PinchState.PINCH_STOP, end_pt), scene=scene)
    assert ctrl.state == SnapState.IDLE
    assert len(scene.elements) == 1
    assert scene.preview_shape is None

    # Select finalized ShapeElement with a surrounding Lasso polygon
    lasso_loop = [(160.0, 120.0), (560.0, 120.0), (560.0, 460.0), (160.0, 460.0)]
    scene.handle_lasso(lasso_loop[0], PinchState.PINCH_START)
    for lp in lasso_loop[1:]:
        scene.handle_lasso(lp, PinchState.PINCHING)
    box = scene.handle_lasso(lasso_loop[0], PinchState.PINCH_STOP)
    assert box is not None and scene.elements[0].element_id in box.element_ids

    # TrackingStatus.LOST during an active stroke resets cleanly to IDLE
    ctrl.update(_make_tracking_frame(PinchState.PINCH_START, (100.0, 100.0)))
    assert ctrl.state == SnapState.TRACKING_STROKE
    ctrl.update(_make_tracking_frame(PinchState.PINCHING, None, tracking_status=TrackingStatus.LOST))
    assert ctrl.state == SnapState.IDLE


def test_t12_to_t15_end_to_end_60fps_pipeline_performance():
    """Verify full [T12]->[T13]->[T15] per-frame latencies stay well within 60 FPS real-time budgets."""
    ctrl = SnapController(hold_threshold_sec=0.55)
    circle = _make_circle(center=(640.0, 360.0), radius=110.0, n=90)
    draw_frames = [
        _make_tracking_frame(PinchState.PINCHING, (float(x), float(y)), dwell_duration_sec=0.05)
        for x, y in circle[1:]
    ]
    start_frame = _make_tracking_frame(PinchState.PINCH_START, (float(circle[0, 0]), float(circle[0, 1])))
    snap_frame = _make_tracking_frame(
        PinchState.PINCHING,
        (float(circle[-1, 0]), float(circle[-1, 1])),
        dwell_duration_sec=0.58,
    )
    resize_frames = [
        _make_tracking_frame(PinchState.PINCHING, (750.0 + float(k) * 3.0, 360.0))
        for k in range(1, 31)
    ]
    stop_frame = _make_tracking_frame(PinchState.PINCH_STOP, (840.0, 360.0))

    # Warm-up cycle
    ctrl.update(start_frame)
    for f in draw_frames:
        ctrl.update(f)
    assert ctrl.update(snap_frame) is not None
    for f in resize_frames:
        ctrl.update(f)
    ctrl.update(stop_frame)

    iters = 80
    track_ns = 0
    snap_ns = 0
    resize_ns = 0
    for _ in range(iters):
        t0 = time.perf_counter_ns()
        ctrl.update(start_frame)
        for f in draw_frames:
            ctrl.update(f)
        track_ns += time.perf_counter_ns() - t0

        t1 = time.perf_counter_ns()
        fit = ctrl.update(snap_frame)
        snap_ns += time.perf_counter_ns() - t1
        assert fit is not None and fit.shape_type == ShapeType.CIRCLE

        t2 = time.perf_counter_ns()
        for f in resize_frames:
            ctrl.update(f)
        resize_ns += time.perf_counter_ns() - t2

        ctrl.update(stop_frame)

    track_ms_per_frame = (track_ns / 1e6) / float(iters * (1 + len(draw_frames)))
    snap_ms_per_trigger = (snap_ns / 1e6) / float(iters)
    resize_ms_per_frame = (resize_ns / 1e6) / float(iters * len(resize_frames))

    assert track_ms_per_frame < 0.05, f"TRACKING_STROKE per-frame overhead too high: {track_ms_per_frame:.4f} ms"
    assert snap_ms_per_trigger < 2.0, f"Hold-to-Snap trigger frame too slow: {snap_ms_per_trigger:.4f} ms"
    assert resize_ms_per_frame < 0.05, f"SNAPPED_ADJUSTING resize overhead too high: {resize_ms_per_frame:.4f} ms"


# ===========================================================================
# Hybrid ML + Geometry Shape Disambiguation Verification Suite
# ===========================================================================

def _make_superellipse(
    center: Tuple[float, float],
    rx: float,
    ry: float,
    p: float,
    n: int = 96,
    angle_deg: float = 0.0,
) -> np.ndarray:
    """Generate a superellipse `|x/rx|^p + |y/ry|^p = 1` (`p=2` ellipse, `p>=3.2` squircle)."""
    th = np.linspace(0.0, 2.0 * math.pi, n)
    ct, st = np.cos(th), np.sin(th)
    x = rx * np.sign(ct) * (np.abs(ct) ** (2.0 / p))
    y = ry * np.sign(st) * (np.abs(st) ** (2.0 / p))
    pts = np.column_stack((center[0] + x, center[1] + y))
    return _rotate_points(pts, angle_deg, center=center) if abs(angle_deg) > 1e-6 else pts


def test_ml_classifier_is_pure_numpy_and_cv2_free():
    """Importing and instantiating ShapeMLClassifier must never load cv2, scipy, mediapipe, or PIL."""
    code = (
        "import sys; "
        "from src.shapes import ClosedShapeProbs, ShapeMLClassifier; "
        "clf = ShapeMLClassifier(); "
        "assert clf.model_source == 'embedded_mlp'; "
        "forbidden = {'cv2', 'scipy', 'mediapipe', 'PIL', 'src.legacy_canvas'}; "
        "loaded = forbidden.intersection(sys.modules); "
        "assert not loaded, f'Unexpected heavy imports: {loaded}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_ml_classifier_simplex_invariance_and_immutability():
    """ShapeMLClassifier produces valid simplex probabilities, never mutates input, and is invariant."""
    pre = StrokePreprocessor(num_points=64)
    clf = ShapeMLClassifier()

    base_rect = _make_rounded_polygon(
        [(220.0, 160.0), (420.0, 160.0), (420.0, 320.0), (220.0, 320.0)],
        corner_blend_frac=0.22,
        points_per_edge=20,
    )
    st_base = pre.preprocess(base_rect)
    pts_copy = st_base.points.copy()
    probs_base = clf.predict_proba(st_base.points)
    probs_call = clf(st_base.points)

    # Zero caller mutation & determinism
    np.testing.assert_array_equal(st_base.points, pts_copy)
    assert probs_base == probs_call
    assert isinstance(probs_base, ClosedShapeProbs)

    # Valid probability simplex
    total_p = (
        probs_base.circle_ellipse
        + probs_base.rectangle
        + probs_base.triangle
        + probs_base.none
    )
    assert math.isclose(total_p, 1.0, abs_tol=1e-6)
    assert probs_base.best_class == "RECTANGLE"
    assert probs_base.rectangle > 0.85
    assert probs_base.prob_for_shape(ShapeType.RECTANGLE) == probs_base.rectangle
    assert probs_base.prob_for_shape(ShapeType.CIRCLE) == probs_base.circle_ellipse
    assert probs_base.prob_for_shape(ShapeType.ELLIPSE) == probs_base.circle_ellipse
    assert probs_base.prob_for_shape(ShapeType.TRIANGLE) == probs_base.triangle
    assert probs_base.prob_for_shape(ShapeType.NONE) == probs_base.none
    assert probs_base.prob_for_shape(ShapeType.LINE) == 0.0

    # Rotation + uniform scale + translation invariance
    transformed = _rotate_points(base_rect, 137.0, center=(320.0, 240.0)) * 1.65 + np.array([150.0, -80.0])
    f_base = extract_closed_shape_features(st_base.points)
    f_trans = extract_closed_shape_features(pre.preprocess(transformed).points)
    assert float(np.max(np.abs(f_base - f_trans))) < 1e-6
    probs_trans = clf.predict_proba(pre.preprocess(transformed).points)
    assert probs_trans.best_class == "RECTANGLE"
    assert abs(probs_trans.rectangle - probs_base.rectangle) < 1e-3

    # CW vs CCW reversal invariance
    f_rev = extract_closed_shape_features(pre.preprocess(base_rect[::-1]).points)
    assert float(np.max(np.abs(f_base - f_rev))) < 1e-6
    probs_rev = clf.predict_proba(pre.preprocess(base_rect[::-1]).points)
    assert probs_rev.best_class == "RECTANGLE"

    # Start-point cyclic shift invariance
    rolled = np.roll(base_rect[:-1], 31, axis=0)
    rolled = np.vstack((rolled, rolled[:1]))
    probs_roll = clf.predict_proba(pre.preprocess(rolled).points)
    assert probs_roll.best_class == "RECTANGLE"
    assert probs_roll.rectangle > 0.85

    # Verify high-confidence predictions across CIRCLE, ELLIPSE, TRIANGLE
    p_circ = clf.predict_proba(pre.preprocess(_make_circle(radius=110.0, n=85)).points)
    p_ell = clf.predict_proba(pre.preprocess(_make_ellipse(rx=150.0, ry=65.0, angle_deg=42.0)).points)
    p_tri = clf.predict_proba(
        pre.preprocess(_make_polygon([(200.0, 320.0), (440.0, 320.0), (310.0, 120.0)], points_per_edge=24)).points
    )
    assert p_circ.best_class == "CIRCLE_ELLIPSE" and p_circ.circle_ellipse > 0.90
    assert p_ell.best_class == "CIRCLE_ELLIPSE" and p_ell.circle_ellipse > 0.90
    assert p_tri.best_class == "TRIANGLE" and p_tri.triangle > 0.90


def test_ml_classifier_degenerate_inputs_and_custom_npz_loading(tmp_path):
    """Degenerate inputs return safe NONE probabilities; custom .npz weights load & validate strictly."""
    clf = ShapeMLClassifier()

    # Shape validation
    with pytest.raises(ValueError):
        extract_closed_shape_features(np.zeros((10, 3)))
    with pytest.raises(ValueError):
        extract_closed_shape_features(np.zeros((10,)))
    with pytest.raises(ValueError):
        clf.predict_from_features(np.zeros((FEATURE_DIM - 1,)))

    # Degenerate curves: <5 points, collapsed cloud, collinear line, NaN/Inf rows
    for bad in (
        np.empty((0, 2), dtype=np.float64),
        np.array([[0.0, 0.0], [10.0, 0.0], [20.0, 10.0]], dtype=np.float64),
        np.full((30, 2), 100.0, dtype=np.float64),
        _make_line((100.0, 100.0), (300.0, 180.0), n=64),
        np.full((20, 2), float("nan"), dtype=np.float64),
    ):
        probs = clf.predict_proba(bad)
        assert probs.best_class == "NONE"
        assert probs.none == 1.0

    # Non-finite features return NONE safely
    nan_feat = np.zeros(FEATURE_DIM, dtype=np.float64)
    nan_feat[0] = float("nan")
    assert clf.predict_from_features(nan_feat).none == 1.0

    # Export embedded weights into a custom .npz and verify identical predictions
    custom_npz = tmp_path / "custom_shape_mlp.npz"
    np.savez_compressed(
        custom_npz,
        mean=clf._mean,
        std=1.0 / clf._inv_std,
        W1=clf._w1,
        b1=clf._b1,
        W2=clf._w2,
        b2=clf._b2,
        W3=clf._w3,
        b3=clf._b3,
    )
    clf_custom = ShapeMLClassifier(model_path=custom_npz)
    assert clf_custom.model_source == f"npz:{custom_npz.name}"
    sample_pts = StrokePreprocessor().preprocess(_make_circle(radius=100.0, n=80)).points
    assert clf_custom.predict_proba(sample_pts) == clf.predict_proba(sample_pts)

    # Error handling for missing path, bad extension, missing keys, and non-positive std
    with pytest.raises(FileNotFoundError):
        ShapeMLClassifier(model_path=tmp_path / "missing.npz")
    bad_ext = tmp_path / "weights.txt"
    bad_ext.write_text("dummy", encoding="utf-8")
    with pytest.raises(ValueError):
        ShapeMLClassifier(model_path=bad_ext)
    bad_keys_npz = tmp_path / "bad_keys.npz"
    np.savez(bad_keys_npz, mean=np.zeros(FEATURE_DIM))
    with pytest.raises(ValueError):
        ShapeMLClassifier(model_path=bad_keys_npz)
    bad_std_npz = tmp_path / "bad_std.npz"
    np.savez(
        bad_std_npz,
        mean=clf._mean,
        std=np.zeros(FEATURE_DIM),
        W1=clf._w1,
        b1=clf._b1,
        W2=clf._w2,
        b2=clf._b2,
        W3=clf._w3,
        b3=clf._b3,
    )
    with pytest.raises(ValueError):
        ShapeMLClassifier(model_path=bad_std_npz)


def test_hybrid_squircle_vs_circle_and_ellipse_disambiguation():
    """Hybrid ML+Geometry accurately separates rounded squircles from circles/ellipses."""
    rec_hybrid = ShapeRecognizer(use_ml_classifier=True)
    rec_pure = ShapeRecognizer(use_ml_classifier=False)
    assert rec_hybrid.ml_classifier is not None
    assert rec_pure.ml_classifier is None

    with pytest.raises(ValueError):
        ShapeRecognizer(ml_weight=-0.1)
    with pytest.raises(ValueError):
        ShapeRecognizer(ml_weight=1.1)

    rng = np.random.default_rng(2026)

    # 1. Superellipse squircles (p in {3.4, 4.0}) & heavily rounded rectangles (blend=0.26)
    squircle_hits = 0
    squircle_total = 30
    for i in range(squircle_total):
        ang = float(rng.uniform(0.0, 360.0))
        if i < 20:
            rx = float(rng.uniform(85.0, 145.0))
            ry = rx * float(rng.uniform(0.65, 1.0))
            p_exp = 3.4 if i < 10 else 4.0
            pts = _make_superellipse((320.0, 240.0), rx, ry, p=p_exp, angle_deg=ang)
        else:
            w = float(rng.uniform(130.0, 230.0))
            h = w * float(rng.uniform(0.60, 1.0))
            base = _make_rounded_polygon(
                [(320.0 - w / 2, 240.0 - h / 2), (320.0 + w / 2, 240.0 - h / 2),
                 (320.0 + w / 2, 240.0 + h / 2), (320.0 - w / 2, 240.0 + h / 2)],
                corner_blend_frac=0.26,
            )
            pts = _rotate_points(base, ang, center=(320.0, 240.0))
        noisy = pts + rng.normal(0.0, 1.4, size=pts.shape)
        fit = rec_hybrid.recognize(noisy)
        if fit.shape_type == ShapeType.RECTANGLE and fit.confidence >= 0.75:
            squircle_hits += 1

    assert squircle_hits / squircle_total >= 0.95, (
        f"Hybrid squircle accuracy too low: {squircle_hits}/{squircle_total}"
    )

    # 2. True noisy circles & ellipses (p=2.0 and slightly imperfect p=2.15) remain CIRCLE/ELLIPSE
    conic_hits = 0
    conic_total = 24
    for i in range(conic_total):
        rx = float(rng.uniform(80.0, 150.0))
        is_circle = i % 2 == 0
        ry = rx * float(rng.uniform(0.92, 1.0) if is_circle else rng.uniform(0.45, 0.72))
        ang = float(rng.uniform(0.0, 360.0))
        p_exp = 2.0 if i < 16 else 2.15
        pts = _make_superellipse((320.0, 240.0), rx, ry, p=p_exp, angle_deg=ang)
        noisy = pts + rng.normal(0.0, 1.6, size=pts.shape)
        fit = rec_hybrid.recognize(noisy)
        expected = ShapeType.CIRCLE if is_circle else ShapeType.ELLIPSE
        if fit.shape_type == expected and fit.confidence >= 0.75:
            conic_hits += 1

    assert conic_hits / conic_total >= 0.95, (
        f"Hybrid circle/ellipse accuracy too low: {conic_hits}/{conic_total}"
    )

    # 3. Pure-geometry fallback mode still classifies clean primitives cleanly
    assert rec_pure.recognize(_make_circle(radius=100.0, n=80)).shape_type == ShapeType.CIRCLE
    assert (
        rec_pure.recognize(
            _make_polygon([(200.0, 150.0), (420.0, 150.0), (420.0, 310.0), (200.0, 310.0)])
        ).shape_type
        == ShapeType.RECTANGLE
    )


def test_hybrid_rejects_hard_closed_scribbles():
    """Hybrid ML+Geometry rejects pentagons, hexagons, stars, D-shapes, kidneys, and skewed parallelograms."""
    rec = ShapeRecognizer(use_ml_classifier=True)
    rng = np.random.default_rng(707)
    false_positives = 0
    total = 0

    for _ in range(8):
        s = float(rng.uniform(90.0, 145.0))
        # Regular pentagon & hexagon
        for k_sides in (5, 6):
            ang = np.linspace(0.0, 2.0 * math.pi, k_sides, endpoint=False)
            verts = [(320.0 + s * math.cos(a), 240.0 + s * math.sin(a)) for a in ang]
            pts = _rotate_points(_make_polygon(verts, points_per_edge=14), float(rng.uniform(0, 360)))
            pts = pts + rng.normal(0.0, 1.4, size=pts.shape)
            total += 1
            if rec.recognize(pts).shape_type != ShapeType.NONE:
                false_positives += 1

        # 5-point star
        ang10 = np.linspace(0.0, 2.0 * math.pi, 10, endpoint=False)
        star_verts = [
            (320.0 + (s if j % 2 == 0 else 0.55 * s) * math.cos(a),
             240.0 + (s if j % 2 == 0 else 0.55 * s) * math.sin(a))
            for j, a in enumerate(ang10)
        ]
        star_pts = _make_polygon(star_verts, points_per_edge=8) + rng.normal(0.0, 1.2, size=(80, 2))
        total += 1
        if rec.recognize(star_pts).shape_type != ShapeType.NONE:
            false_positives += 1

        # Letter D (semicircle + vertical stem)
        th_d = np.linspace(-0.5 * math.pi, 0.5 * math.pi, 45)
        d_pts = np.vstack((
            np.column_stack((320.0 + s * np.cos(th_d), 240.0 + s * np.sin(th_d))),
            np.column_stack((np.full(30, 320.0), np.linspace(240.0 + s, 240.0 - s, 30))),
        ))
        d_pts = _rotate_points(d_pts, float(rng.uniform(0, 360))) + rng.normal(0.0, 1.2, size=d_pts.shape)
        total += 1
        if rec.recognize(d_pts).shape_type != ShapeType.NONE:
            false_positives += 1

        # Concave kidney bean
        th_k = np.linspace(0.0, 2.0 * math.pi, 90)
        r_k = s * (1.0 + 0.30 * np.cos(2.0 * th_k) + 0.22 * np.sin(3.0 * th_k))
        k_pts = np.column_stack((320.0 + r_k * np.cos(th_k), 240.0 + r_k * np.sin(th_k)))
        k_pts = _rotate_points(k_pts, float(rng.uniform(0, 360))) + rng.normal(0.0, 1.2, size=k_pts.shape)
        total += 1
        if rec.recognize(k_pts).shape_type != ShapeType.NONE:
            false_positives += 1

        # Skewed 45/135 parallelogram
        skew_verts = [
            (320.0 - 1.3 * s, 240.0 - 0.5 * s),
            (320.0 + 0.4 * s, 240.0 - 0.5 * s),
            (320.0 + 1.3 * s, 240.0 + 0.5 * s),
            (320.0 - 0.4 * s, 240.0 + 0.5 * s),
        ]
        sk_pts = _rotate_points(_make_polygon(skew_verts, points_per_edge=16), float(rng.uniform(0, 360)))
        sk_pts = sk_pts + rng.normal(0.0, 1.2, size=sk_pts.shape)
        total += 1
        if rec.recognize(sk_pts).shape_type != ShapeType.NONE:
            false_positives += 1

    fpr = false_positives / float(total)
    assert fpr <= 0.05, f"Hard closed-scribble FPR too high: {false_positives}/{total} ({100.0 * fpr:.1f}%)"


def test_ml_classifier_inference_latency_budget():
    """Standalone ShapeMLClassifier inference executes in < 0.5 ms/stroke."""
    pre = StrokePreprocessor(num_points=64)
    clf = ShapeMLClassifier()
    pts = pre.preprocess(_make_superellipse((320.0, 240.0), 110.0, 95.0, p=4.0)).points

    # Warm-up
    for _ in range(10):
        clf.predict_proba(pts)

    iters = 300
    t0 = time.perf_counter()
    for _ in range(iters):
        probs = clf.predict_proba(pts)
        assert probs.best_class == "RECTANGLE"
    ms_per_stroke = (time.perf_counter() - t0) * 1000.0 / float(iters)
    assert ms_per_stroke < 0.5, f"ShapeMLClassifier too slow: {ms_per_stroke:.4f} ms/stroke"


def test_shape_debug_mode_parity_reasons_card_and_snap_integration():
    """Verify recognize_with_debug parity, clear reject reasons, visual card rendering, and SnapController hook."""
    # 1. Zero-cv2 import check for debug_view symbols
    code = (
        "import sys; "
        "from src.shapes import CandidateDebug, ShapeDebugInfo, draw_shape_debug_card, format_shape_debug_line; "
        "assert 'cv2' not in sys.modules"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr

    rec = ShapeRecognizer()
    samples = [
        _make_line((100.0, 200.0), (420.0, 205.0), n=50),
        _make_circle(center=(320.0, 240.0), radius=100.0, n=80),
        _make_superellipse((320.0, 240.0), 110.0, 110.0, p=4.0),
        _make_polygon([(200.0, 320.0), (440.0, 320.0), (320.0, 130.0)], points_per_edge=22),
        # Open arc (gap > 20%) -> OPEN reject
        _make_circle(center=(320.0, 240.0), radius=100.0, n=70, sweep_deg=210.0),
        # Asymmetric crossed loop (closed positive net area, interior self-intersection!)
        np.vstack((
            _make_circle(center=(320.0, 240.0), radius=100.0, n=70, sweep_deg=310.0),
            np.linspace([384.0, 163.0], [180.0, 320.0], 20),
            np.linspace([180.0, 320.0], [420.0, 240.0], 20),
        )),
        # Pentagon -> ML scribble reject
        _make_polygon(
            [(320.0 + 110.0 * math.cos(a), 240.0 + 110.0 * math.sin(a)) for a in np.linspace(0.0, 2.0 * math.pi, 5, endpoint=False)],
            points_per_edge=16,
        ),
    ]

    canvas = np.zeros((720, 1280, 3), dtype=np.uint8)
    # Standby card (info=None)
    rect_idle = draw_shape_debug_card(canvas, None)
    assert rect_idle[2] > rect_idle[0] and rect_idle[3] > rect_idle[1]
    assert int(canvas[rect_idle[1]:rect_idle[3], rect_idle[0]:rect_idle[2]].sum()) > 0

    for pts in samples:
        fit_std = rec.recognize(pts)
        fit_dbg, info = rec.recognize_with_debug(pts)
        assert fit_dbg == fit_std
        assert isinstance(info, ShapeDebugInfo)
        assert all(isinstance(c, CandidateDebug) for c in info.candidates)
        assert info.reason != ""
        line_str = format_shape_debug_line(info)
        assert "[SHAPE DEBUG" in line_str

        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        rx1, ry1, rx2, ry2 = draw_shape_debug_card(frame, info, anchor="bottom_right")
        assert 0 <= rx1 < rx2 <= 1280 and 0 <= ry1 < ry2 <= 720
        assert int(frame[ry1:ry2, rx1:rx2].sum()) > 0
        # Nothing drawn outside card ROI
        mask = np.ones((720, 1280), dtype=bool)
        mask[ry1:ry2, rx1:rx2] = False
        assert int(frame[mask].sum()) == 0

    # Specific human-readable reason checks
    _, info_open = rec.recognize_with_debug(samples[4])
    assert info_open.topology == "OPEN" and "OPEN" in info_open.reason
    _, info_cross = rec.recognize_with_debug(samples[5])
    assert info_cross.self_intersect is True and "Self-intersect" in info_cross.reason
    _, info_pent = rec.recognize_with_debug(samples[6])
    assert info_pent.ml_probs is not None and info_pent.ml_probs.none > 0.70

    # Symmetric figure-8 (zero net signed area) reports crossed/flat area instead of misleading >20% gap
    fig8 = np.column_stack((
        320.0 + 90.0 * np.sin(np.linspace(0.0, 2.0 * math.pi, 90)),
        240.0 + 110.0 * np.sin(np.linspace(0.0, 2.0 * math.pi, 90)) * np.cos(np.linspace(0.0, 2.0 * math.pi, 90)),
    ))
    _, info_fig8 = rec.recognize_with_debug(fig8)
    assert info_fig8.topology == "OPEN" and "crossed/flat area" in info_fig8.reason

    # 2. SnapController debug_enabled hook captures BOTH valid snaps and NONE rejections & persists across PINCH_STOP
    ctrl = SnapController(hold_threshold_sec=0.55, debug_enabled=True)
    assert ctrl.debug_enabled and ctrl.last_debug is None and ctrl.debug_sequence == 0
    sq = _make_superellipse((320.0, 240.0), 100.0, 100.0, p=4.0, n=80)
    ctrl.update(_make_tracking_frame(PinchState.PINCH_START, (float(sq[0, 0]), float(sq[0, 1]))))
    for x, y in sq[1:]:
        ctrl.update(_make_tracking_frame(PinchState.PINCHING, (float(x), float(y)), dwell_duration_sec=0.05))
    snapped = ctrl.update(_make_tracking_frame(PinchState.PINCHING, (float(sq[-1, 0]), float(sq[-1, 1])), dwell_duration_sec=0.60))
    assert snapped is not None and snapped.shape_type == ShapeType.RECTANGLE
    assert ctrl.last_debug is not None and ctrl.debug_sequence == 1
    assert "SQUARE" in ctrl.last_debug.decision
    ctrl.update(_make_tracking_frame(PinchState.PINCH_STOP, (float(sq[-1, 0]), float(sq[-1, 1]))))
    assert ctrl.last_debug is not None  # persists after release for easy reading!

    # Rejected scribble still updates last_debug & debug_sequence
    fig8 = samples[5]
    ctrl.update(_make_tracking_frame(PinchState.PINCH_START, (float(fig8[0, 0]), float(fig8[0, 1]))))
    for x, y in fig8[1:]:
        ctrl.update(_make_tracking_frame(PinchState.PINCHING, (float(x), float(y)), dwell_duration_sec=0.05))
    assert ctrl.update(_make_tracking_frame(PinchState.PINCHING, (float(fig8[-1, 0]), float(fig8[-1, 1])), dwell_duration_sec=0.60)) is None
    assert ctrl.debug_sequence == 2 and ctrl.last_debug is not None
    assert ctrl.last_debug.decision == "REJECTED: NONE"
    ctrl.clear_debug()
    assert ctrl.last_debug is None

    # 3. ShapesDemoApp live ML toggle [M] and ml_weight [,/.] hotkeys
    from src.shapes.demo import ShapesDemoApp

    demo_app = ShapesDemoApp(width=1280, height=720)
    demo_app.inject_synthetic_sample()
    assert demo_app.records[-1].debug_info is not None
    assert demo_app.recognizer.use_ml_classifier is True
    demo_app.handle_key(ord("m"))
    assert demo_app.recognizer.use_ml_classifier is False
    assert demo_app.records[-1].debug_info is not None and demo_app.records[-1].debug_info.ml_enabled is False
    demo_app.handle_key(ord("m"))
    assert demo_app.recognizer.use_ml_classifier is True
    w_before = demo_app.recognizer.ml_weight
    demo_app.handle_key(ord("."))
    assert demo_app.recognizer.ml_weight > w_before
    demo_app.handle_key(ord(","))
    assert math.isclose(demo_app.recognizer.ml_weight, w_before, abs_tol=1e-6)
    rendered = demo_app.render_frame()
    assert rendered.shape == (720, 1280, 3)


def test_snap_controller_aim_pause_and_small_shapes_recognition():
    """Aim-pause before drawing must never lock out Hold-to-Snap, and small 45-65px shapes snap cleanly."""
    ctrl = SnapController(hold_threshold_sec=0.55, debug_enabled=True)

    # 1. User raises finger (PINCH_START) and hesitates 0.70s while aiming (only 2 points, < 25 px).
    ctrl.update(_make_tracking_frame(PinchState.PINCH_START, (320.0, 240.0), dwell_duration_sec=0.0))
    for k in range(1, 20):
        res = ctrl.update(
            _make_tracking_frame(
                PinchState.PINCHING,
                (320.0 + (k % 2) * 1.0, 240.0),
                dwell_duration_sec=0.55 + 0.02 * k,
            ),
            raw_points=[(320.0, 240.0), (321.0, 240.0)],
        )
        assert res is None
    # Must NOT have locked out the stroke during the aim pause!
    assert ctrl.stroke_evaluated is False
    assert ctrl.debug_sequence == 0

    # Now user actually draws a small 52 px square (with 2 px SceneManager decimation) and holds 0.58s!
    small_sq = _make_rounded_polygon(
        [(320.0, 240.0), (372.0, 240.0), (372.0, 292.0), (320.0, 292.0)],
        corner_blend_frac=0.16,
        points_per_edge=12,
    )
    decimated = [small_sq[0]]
    for pt in small_sq[1:]:
        if (pt[0] - decimated[-1][0]) ** 2 + (pt[1] - decimated[-1][1]) ** 2 >= 4.0:
            decimated.append(pt)
    raw_small_sq = [(float(p[0]), float(p[1])) for p in decimated]

    for p in raw_small_sq:
        ctrl.update(_make_tracking_frame(PinchState.PINCHING, p, dwell_duration_sec=0.02), raw_points=raw_small_sq)
    snapped = ctrl.update(
        _make_tracking_frame(PinchState.PINCHING, raw_small_sq[-1], dwell_duration_sec=0.58),
        raw_points=raw_small_sq,
    )
    assert snapped is not None and snapped.shape_type == ShapeType.RECTANGLE
    ctrl.update(_make_tracking_frame(PinchState.PINCH_STOP, raw_small_sq[-1]))

    # 2. Mid-stroke pause -> returns NONE, then user resumes drawing >= 20 px -> re-arms and snaps!
    full_circle = _make_circle(center=(400.0, 300.0), radius=32.0, n=64)  # small 64px diameter circle!
    half_pts = [(float(x), float(y)) for x, y in full_circle[:24]]
    ctrl.update(_make_tracking_frame(PinchState.PINCH_START, half_pts[0]))
    for p in half_pts[1:]:
        ctrl.update(_make_tracking_frame(PinchState.PINCHING, p, dwell_duration_sec=0.05), raw_points=half_pts)
    # Pause halfway -> open arc returns NONE
    assert ctrl.update(
        _make_tracking_frame(PinchState.PINCHING, half_pts[-1], dwell_duration_sec=0.60),
        raw_points=half_pts,
    ) is None
    assert ctrl.stroke_evaluated is True

    # Resume drawing the rest of the circle (dwell resets < 0.15s and moves >= 20 px)
    all_pts = [(float(x), float(y)) for x, y in full_circle]
    for p in all_pts[24:]:
        ctrl.update(_make_tracking_frame(PinchState.PINCHING, p, dwell_duration_sec=0.02), raw_points=all_pts)
    assert ctrl.stroke_evaluated is False  # re-armed automatically!
    snapped_small_c = ctrl.update(
        _make_tracking_frame(PinchState.PINCHING, all_pts[-1], dwell_duration_sec=0.60),
        raw_points=all_pts,
    )
    assert snapped_small_c is not None and snapped_small_c.shape_type == ShapeType.CIRCLE

    # 3. Direct small-shape recognition check across small 48-65px Circle, Square, Triangle, Line
    rec = ShapeRecognizer()
    assert rec.recognize(_make_circle(center=(300.0, 240.0), radius=26.0, n=55)).shape_type == ShapeType.CIRCLE
    assert rec.recognize(raw_small_sq).shape_type == ShapeType.RECTANGLE
    small_tri = _make_polygon([(280.0, 270.0), (336.0, 270.0), (308.0, 220.0)], points_per_edge=12)
    assert rec.recognize(small_tri).shape_type == ShapeType.TRIANGLE
    assert rec.recognize(_make_line((200.0, 200.0), (248.0, 202.0), n=20)).shape_type == ShapeType.LINE
