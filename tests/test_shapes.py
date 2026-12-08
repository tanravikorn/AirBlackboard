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
"""

from __future__ import annotations

import math
import subprocess
import sys
import time
from typing import List, Tuple

import numpy as np
import pytest

from src.contracts import ShapeFitResult, ShapeRecognizerProtocol, ShapeType
from src.shapes import PreprocessedStroke, ShapeRecognizer, StrokePreprocessor, StrokeTopology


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
