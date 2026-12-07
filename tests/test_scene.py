"""
test_scene.py - Unit tests for Dev 2 (`src.scene`) vector scene graph module.

Covers Ticket [T07] (`src/scene/elements.py`):
    - Lossless float translation and anchor-based scaling with zero cumulative drift.
    - Constant stroke thickness across scale transforms.
    - `ShapeElement.from_fit_result()` construction and validation for all 5 primitives.
    - Circle-to-ellipse promotion on non-uniform scaling and exact affine transforms
      for rotated ellipses.
    - Analytic bounding boxes and densified ~8 px `hit_points()`.
    - Deep `clone()` isolation and anti-aliased BGRA uint8 rendering.
    - Module boundary guarantee (zero imports from `src.legacy_*`).
"""

from __future__ import annotations

import ast
import math
from pathlib import Path
import time
from typing import List, Tuple

import cv2
import numpy as np
import pytest

from src.contracts import (
    CanvasMode,
    PALETTE,
    PinchState,
    ResizeHandle,
    SceneManagerProtocol,
    SelectionBox,
    ShapeFitResult,
    ShapeType,
)
from src.scene import (
    LassoController,
    LassoState,
    PartialEraser,
    SceneElement,
    SceneManager,
    ShapeElement,
    StrokeElement,
)
from src.scene.demo import SceneDemoApp


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _ellipse_implicit_residual(
    pt: Tuple[float, float],
    center: Tuple[float, float],
    axes: Tuple[float, float],
    angle_deg: float,
) -> float:
    """Evaluate `(x_local / rx)^2 + (y_local / ry)^2 - 1.0` for boundary validation."""
    dx = pt[0] - center[0]
    dy = pt[1] - center[1]
    theta = math.radians(angle_deg)
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)
    x_local = dx * cos_t + dy * sin_t
    y_local = -dx * sin_t + dy * cos_t
    rx, ry = axes
    return (x_local / rx) ** 2 + (y_local / ry) ** 2 - 1.0


def _sample_ellipse_boundary(
    center: Tuple[float, float],
    axes: Tuple[float, float],
    angle_deg: float,
    count: int = 24,
) -> List[Tuple[float, float]]:
    """Sample analytical points around an ellipse perimeter."""
    cx, cy = center
    rx, ry = axes
    theta = math.radians(angle_deg)
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)
    pts: List[Tuple[float, float]] = []
    for i in range(count):
        t = (2.0 * math.pi * i) / count
        lx = rx * math.cos(t)
        ly = ry * math.sin(t)
        pts.append((cx + lx * cos_t - ly * sin_t, cy + lx * sin_t + ly * cos_t))
    return pts


# ---------------------------------------------------------------------------
# [T07] StrokeElement Tests
# ---------------------------------------------------------------------------

def test_stroke_lossless_translate_scale_and_constant_thickness() -> None:
    """Repeated translate/scale/inverse-scale keeps exact float coordinates and constant thickness."""
    orig_points = [(10.25, 20.5), (45.75, 88.125), (120.5, 42.25)]
    stroke = StrokeElement(points=orig_points, color_bgr=PALETTE["cyan"], thickness=7)
    anchor = (33.5, 55.25)

    # Apply multiple forward transforms
    stroke.translate(18.75, -11.5)
    stroke.scale(2.5, 0.75, anchor=anchor)
    stroke.translate(-4.25, 9.5)

    assert stroke.thickness == 7

    # Exact inverse transforms in reverse order
    stroke.translate(4.25, -9.5)
    stroke.scale(1.0 / 2.5, 1.0 / 0.75, anchor=anchor)
    stroke.translate(-18.75, 11.5)

    assert stroke.thickness == 7
    assert len(stroke.points) == len(orig_points)
    for actual, expected in zip(stroke.points, orig_points):
        assert actual[0] == pytest.approx(expected[0], abs=1e-9)
        assert actual[1] == pytest.approx(expected[1], abs=1e-9)


def test_stroke_bbox_empty_single_and_multi_point() -> None:
    """StrokeElement.bbox() handles empty, 1-point, and N-point strokes with half-thickness padding."""
    empty = StrokeElement(thickness=6)
    assert empty.bbox() == (0.0, 0.0, 0.0, 0.0)

    single = StrokeElement(points=[(50.0, 60.0)], thickness=6)
    assert single.bbox() == pytest.approx((47.0, 57.0, 53.0, 63.0), abs=1e-9)

    thin = StrokeElement(points=[(10.0, 20.0), (110.0, 80.0)], thickness=1)
    # pad = max(1.0, 1 * 0.5) = 1.0
    assert thin.bbox() == pytest.approx((9.0, 19.0, 111.0, 81.0), abs=1e-9)


def test_stroke_hit_points_densifies_long_sparse_segment() -> None:
    """hit_points() samples along long 2-point segments at <= ~8 px spacing including endpoints."""
    stroke = StrokeElement(points=[(0.0, 100.0), (200.0, 100.0)], thickness=4)
    pts = stroke.hit_points(max_step_px=8.0)

    assert len(pts) >= 26
    assert pts[0] == pytest.approx((0.0, 100.0), abs=1e-9)
    assert pts[-1] == pytest.approx((200.0, 100.0), abs=1e-9)

    for p1, p2 in zip(pts, pts[1:]):
        dist = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
        assert dist <= 8.0 + 1e-6


def test_stroke_clone_isolation_and_id_preservation() -> None:
    """clone() preserves element_id and creates an independent point list."""
    orig = StrokeElement(points=[(10.0, 20.0), (30.0, 40.0)], color_bgr=PALETTE["green"], thickness=5)
    cloned = orig.clone()

    assert isinstance(cloned, SceneElement)
    assert cloned is not orig
    assert cloned.element_id == orig.element_id
    assert cloned.color_bgr == orig.color_bgr
    assert cloned.thickness == orig.thickness

    cloned.add_point((90.0, 90.0))
    cloned.translate(50.0, -25.0)
    cloned.scale(2.0, 3.0, anchor=(0.0, 0.0))

    assert orig.points == [(10.0, 20.0), (30.0, 40.0)]


def test_stroke_render_bgra() -> None:
    """StrokeElement.render() draws alpha=255 anti-aliased BGRA pixels cleanly."""
    canvas = np.zeros((160, 160, 4), dtype=np.uint8)

    # Empty stroke is a safe no-op
    StrokeElement().render(canvas)
    assert int(canvas[:, :, 3].max()) == 0

    # 1-point dot
    dot_color = PALETTE["magenta"]
    StrokeElement(points=[(30.0, 30.0)], color_bgr=dot_color, thickness=6).render(canvas)
    assert canvas[30, 30, 3] == 255
    assert tuple(int(c) for c in canvas[30, 30, :3]) == dot_color

    # Multi-point stroke
    line_color = PALETTE["yellow"]
    StrokeElement(
        points=[(20.0, 100.0), (140.0, 100.0)],
        color_bgr=line_color,
        thickness=5,
    ).render(canvas)
    assert canvas[100, 80, 3] == 255
    assert tuple(int(c) for c in canvas[100, 80, :3]) == line_color


# ---------------------------------------------------------------------------
# [T07] ShapeElement Tests
# ---------------------------------------------------------------------------

def test_shape_from_fit_result_all_primitives_and_invalid_inputs() -> None:
    """ShapeElement.from_fit_result() handles all 5 valid primitives and rejects invalid fits."""
    fits = [
        ShapeFitResult(
            shape_type=ShapeType.LINE,
            confidence=0.98,
            vertices=[(10.0, 20.0), (150.0, 80.0)],
        ),
        ShapeFitResult(
            shape_type=ShapeType.TRIANGLE,
            confidence=0.95,
            vertices=[(50.0, 20.0), (120.0, 140.0), (20.0, 140.0)],
        ),
        ShapeFitResult(
            shape_type=ShapeType.RECTANGLE,
            confidence=0.97,
            vertices=[(20.0, 20.0), (140.0, 20.0), (140.0, 100.0), (20.0, 100.0)],
        ),
        ShapeFitResult(
            shape_type=ShapeType.CIRCLE,
            confidence=0.96,
            center=(80.0, 80.0),
            axes=(40.0, 42.0),
        ),
        ShapeFitResult(
            shape_type=ShapeType.ELLIPSE,
            confidence=0.94,
            center=(90.0, 70.0),
            axes=(55.0, 30.0),
            angle_deg=25.0,
        ),
    ]

    for fit in fits:
        el = ShapeElement.from_fit_result(fit, color_bgr=PALETTE["green"], thickness=4)
        assert el.shape_type == fit.shape_type
        assert el.color_bgr == PALETTE["green"]
        assert el.thickness == 4

    # CIRCLE radius normalization
    circle_el = ShapeElement.from_fit_result(fits[3], color_bgr=PALETTE["cyan"], thickness=5)
    assert circle_el.axes == pytest.approx((41.0, 41.0), abs=1e-9)

    # Invalid ShapeFitResult rejections
    invalid_cases = [
        ShapeFitResult(shape_type=ShapeType.NONE, confidence=1.0),
        ShapeFitResult(shape_type=ShapeType.CIRCLE, confidence=0.0, center=(10.0, 10.0), axes=(5.0, 5.0)),
        ShapeFitResult(shape_type=ShapeType.TRIANGLE, confidence=0.9, vertices=[(0.0, 0.0), (1.0, 1.0)]),
        ShapeFitResult(shape_type=ShapeType.CIRCLE, confidence=0.9, center=None, axes=(10.0, 10.0)),
        ShapeFitResult(shape_type=ShapeType.ELLIPSE, confidence=0.9, center=(50.0, 50.0), axes=(0.0, 20.0)),
    ]
    for bad_fit in invalid_cases:
        with pytest.raises(ValueError):
            ShapeElement.from_fit_result(bad_fit)


def test_circle_uniform_and_nonuniform_scale_promotion() -> None:
    """Uniform scale preserves CIRCLE; non-uniform scale promotes CIRCLE -> ELLIPSE."""
    circle = ShapeElement(
        shape_type=ShapeType.CIRCLE,
        color_bgr=PALETTE["red"],
        thickness=6,
        center=(100.0, 100.0),
        axes=(30.0, 30.0),
    )
    anchor = (70.0, 70.0)

    # Uniform scale stays CIRCLE
    circle.scale(2.0, 2.0, anchor=anchor)
    assert circle.shape_type == ShapeType.CIRCLE
    assert circle.center == pytest.approx((130.0, 130.0), abs=1e-9)
    assert circle.axes == pytest.approx((60.0, 60.0), abs=1e-9)
    assert circle.thickness == 6

    # Non-uniform scale promotes to ELLIPSE
    circle.scale(1.5, 0.5, anchor=anchor)
    assert circle.shape_type == ShapeType.ELLIPSE
    assert circle.center == pytest.approx((160.0, 100.0), abs=1e-9)
    assert circle.axes == pytest.approx((90.0, 30.0), abs=1e-9)
    assert circle.angle_deg == pytest.approx(0.0, abs=1e-9)
    assert circle.thickness == 6


def test_rotated_ellipse_exact_affine_scale_and_inverse() -> None:
    """Non-uniform scaling of a rotated ELLIPSE matches affine boundary points & is invertible."""
    orig_center = (200.0, 150.0)
    orig_axes = (80.0, 35.0)
    orig_angle = 35.0
    anchor = (120.0, 100.0)

    ellipse = ShapeElement(
        shape_type=ShapeType.ELLIPSE,
        color_bgr=PALETTE["blue"],
        thickness=4,
        center=orig_center,
        axes=orig_axes,
        angle_deg=orig_angle,
    )
    orig_bbox = ellipse.bbox()
    orig_boundary = _sample_ellipse_boundary(orig_center, orig_axes, orig_angle, count=36)

    sx, sy = 2.5, 0.6
    ellipse.scale(sx, sy, anchor=anchor)

    assert ellipse.center is not None and ellipse.axes is not None
    expected_center = (
        anchor[0] + (orig_center[0] - anchor[0]) * sx,
        anchor[1] + (orig_center[1] - anchor[1]) * sy,
    )
    assert ellipse.center[0] == pytest.approx(expected_center[0], abs=1e-9)
    assert ellipse.center[1] == pytest.approx(expected_center[1], abs=1e-9)

    # Every transformed original boundary point must lie strictly on the new ellipse
    for ox, oy in orig_boundary:
        tx = anchor[0] + (ox - anchor[0]) * sx
        ty = anchor[1] + (oy - anchor[1]) * sy
        residual = _ellipse_implicit_residual(
            (tx, ty), ellipse.center, ellipse.axes, ellipse.angle_deg
        )
        assert abs(residual) < 1e-9

    # Inverse scale restores exact original geometry
    ellipse.scale(1.0 / sx, 1.0 / sy, anchor=anchor)
    assert ellipse.center[0] == pytest.approx(orig_center[0], abs=1e-9)
    assert ellipse.center[1] == pytest.approx(orig_center[1], abs=1e-9)
    assert sorted(ellipse.axes, reverse=True) == pytest.approx(
        sorted(orig_axes, reverse=True), abs=1e-9
    )
    assert ellipse.angle_deg == pytest.approx(orig_angle, abs=1e-7)
    assert ellipse.bbox() == pytest.approx(orig_bbox, abs=1e-9)


def test_polygonal_shapes_translate_scale_bbox_and_hit_points() -> None:
    """LINE, TRIANGLE, RECTANGLE support exact transforms, bbox, and ~8 px hit_points."""
    rect = ShapeElement(
        shape_type=ShapeType.RECTANGLE,
        color_bgr=PALETTE["orange"],
        thickness=8,
        vertices=[(10.0, 20.0), (110.0, 20.0), (110.0, 80.0), (10.0, 80.0)],
    )
    rect.translate(15.0, -5.0)
    rect.scale(2.0, 1.5, anchor=(25.0, 15.0))
    expected_verts = [(25.0, 15.0), (225.0, 15.0), (225.0, 105.0), (25.0, 105.0)]
    assert rect.vertices is not None
    for actual_v, expected_v in zip(rect.vertices, expected_verts):
        assert actual_v == pytest.approx(expected_v, abs=1e-9)
    # pad = 8 * 0.5 = 4.0
    assert rect.bbox() == pytest.approx((21.0, 11.0, 229.0, 109.0), abs=1e-9)

    rect_pts = rect.hit_points(max_step_px=8.0)
    assert len(rect_pts) > 20
    bx1, by1, bx2, by2 = rect.bbox()
    for px, py in rect_pts:
        assert bx1 <= px <= bx2
        assert by1 <= py <= by2

    # LINE includes both endpoints in hit_points
    line = ShapeElement(
        shape_type=ShapeType.LINE,
        vertices=[(0.0, 0.0), (100.0, 0.0)],
        thickness=2,
    )
    line_pts = line.hit_points(max_step_px=8.0)
    assert line_pts[0] == pytest.approx((0.0, 0.0), abs=1e-9)
    assert line_pts[-1] == pytest.approx((100.0, 0.0), abs=1e-9)


def test_shape_bbox_encloses_all_rotated_ellipse_hit_points() -> None:
    """Rotated ellipse bbox() encloses every sampled perimeter point within stroke pad."""
    ellipse = ShapeElement(
        shape_type=ShapeType.ELLIPSE,
        color_bgr=PALETTE["white"],
        thickness=4,
        center=(150.0, 150.0),
        axes=(75.0, 28.0),
        angle_deg=42.0,
    )
    pts = ellipse.hit_points(max_step_px=8.0)
    assert len(pts) >= 32

    bx1, by1, bx2, by2 = ellipse.bbox()
    for px, py in pts:
        assert bx1 <= px <= bx2
        assert by1 <= py <= by2


def test_shape_clone_isolation_and_render_all_five_primitives() -> None:
    """ShapeElement.clone() isolates mutations and render() draws alpha=255 pixels for all 5 types."""
    tri = ShapeElement(
        shape_type=ShapeType.TRIANGLE,
        color_bgr=PALETTE["green"],
        thickness=4,
        vertices=[(50.0, 20.0), (90.0, 90.0), (10.0, 90.0)],
    )
    tri_clone = tri.clone()
    assert tri_clone is not tri
    assert tri_clone.element_id == tri.element_id
    tri_clone.translate(100.0, 100.0)
    assert tri.vertices == [(50.0, 20.0), (90.0, 90.0), (10.0, 90.0)]

    shapes = [
        ShapeElement(ShapeType.LINE, PALETTE["cyan"], 4, vertices=[(20.0, 20.0), (120.0, 20.0)]),
        ShapeElement(ShapeType.TRIANGLE, PALETTE["green"], 4, vertices=[(60.0, 40.0), (110.0, 120.0), (20.0, 120.0)]),
        ShapeElement(ShapeType.RECTANGLE, PALETTE["yellow"], 4, vertices=[(150.0, 20.0), (260.0, 20.0), (260.0, 90.0), (150.0, 90.0)]),
        ShapeElement(ShapeType.CIRCLE, PALETTE["magenta"], 4, center=(80.0, 220.0), axes=(40.0, 40.0)),
        ShapeElement(ShapeType.ELLIPSE, PALETTE["red"], 4, center=(210.0, 210.0), axes=(60.0, 30.0), angle_deg=30.0),
    ]
    for shape in shapes:
        layer = np.zeros((300, 300, 4), dtype=np.uint8)
        shape.render(layer)
        assert int((layer[:, :, 3] == 255).sum()) > 20
        opaque_bgr = layer[layer[:, :, 3] == 255][:, :3]
        assert np.any(np.all(opaque_bgr == np.array(shape.color_bgr, dtype=np.uint8), axis=1))


# ---------------------------------------------------------------------------
# [T08] SceneManager Tests
# ---------------------------------------------------------------------------

def test_scene_manager_protocol_and_stroke_lifecycle() -> None:
    """SceneManager satisfies SceneManagerProtocol and deduplicates <2 px stroke points."""
    mgr = SceneManager(width=200, height=150)
    assert isinstance(mgr, SceneManagerProtocol)

    mgr.start_stroke((20.0, 40.0), PALETTE["cyan"], thickness=5)
    mgr.continue_stroke((21.0, 40.5))  # < 2 px -> skipped
    mgr.continue_stroke((80.0, 40.0))  # >= 2 px -> added
    assert mgr.active_stroke_points == [(20.0, 40.0), (80.0, 40.0)]

    # Live drawing layer includes active stroke before end_stroke
    live_layer = mgr.render_drawing_layer()
    assert live_layer.shape == (150, 200, 4)
    assert live_layer.dtype == np.uint8
    assert live_layer[40, 50, 3] == 255
    live_layer.fill(0)  # caller mutation must not corrupt internal cache

    mgr.end_stroke()
    assert len(mgr.elements) == 1
    assert mgr.active_stroke_points == []
    assert mgr.can_undo

    committed = mgr.render_drawing_layer()
    assert committed[40, 50, 3] == 255


def test_scene_manager_dirty_flag_cache_avoids_redundant_redraws() -> None:
    """Static frames reuse cached layers without re-invoking element.render()."""
    mgr = SceneManager(width=160, height=120)
    stroke = StrokeElement(points=[(10.0, 60.0), (140.0, 60.0)], color_bgr=PALETTE["green"], thickness=4)

    render_calls = 0
    orig_render = stroke.render

    def counted_render(buf: np.ndarray) -> None:
        nonlocal render_calls
        render_calls += 1
        orig_render(buf)

    stroke.render = counted_render  # type: ignore[method-assign]
    mgr.elements.append(stroke)
    mgr.mark_dirty()

    cam = np.zeros((120, 160, 3), dtype=np.uint8)
    for _ in range(5):
        mgr.compose(cam, CanvasMode.OVERLAY)
    assert render_calls == 1

    mgr.mark_dirty()
    mgr.compose(cam, CanvasMode.OVERLAY)
    assert render_calls == 2


def test_scene_manager_replace_active_with_shape_and_live_preview() -> None:
    """replace_active_with_shape supports live preview updates and post-commit replacement."""
    mgr = SceneManager(width=200, height=200)
    mgr.start_stroke((50.0, 100.0), PALETTE["yellow"], thickness=4)
    mgr.continue_stroke((150.0, 100.0))

    invalid = ShapeFitResult(shape_type=ShapeType.NONE, confidence=0.0)
    assert mgr.replace_active_with_shape(invalid) is False

    fit1 = ShapeFitResult(shape_type=ShapeType.CIRCLE, confidence=0.95, center=(100.0, 100.0), axes=(30.0, 30.0))
    fit2 = ShapeFitResult(shape_type=ShapeType.CIRCLE, confidence=0.98, center=(100.0, 100.0), axes=(50.0, 50.0))
    assert mgr.replace_active_with_shape(fit1) is True
    assert mgr.replace_active_with_shape(fit2) is True  # live drag-resize update

    mgr.end_stroke()
    assert len(mgr.elements) == 1
    assert isinstance(mgr.elements[0], ShapeElement)
    assert mgr.elements[0].axes == pytest.approx((50.0, 50.0), abs=1e-9)

    # Single undo removes the snapped shape cleanly
    assert mgr.undo() is True
    assert len(mgr.elements) == 0

    # Post-commit replacement also works on last committed element
    mgr.redo()
    rect_fit = ShapeFitResult(
        shape_type=ShapeType.RECTANGLE,
        confidence=0.97,
        vertices=[(20.0, 20.0), (120.0, 20.0), (120.0, 100.0), (20.0, 100.0)],
    )
    assert mgr.replace_active_with_shape(rect_fit) is True
    assert mgr.elements[-1].shape_type == ShapeType.RECTANGLE


def test_scene_manager_undo_redo_clear_and_history_cap() -> None:
    """Undo/Redo restores Draw and Clear steps accurately and honors max_history."""
    mgr = SceneManager(width=160, height=120, max_history=3)
    assert not mgr.can_undo and not mgr.can_redo
    assert mgr.undo() is False and mgr.redo() is False

    # Empty clear adds no history entry
    mgr.clear()
    assert not mgr.can_undo

    for idx in range(5):
        mgr.start_stroke((10.0 + idx * 15, 20.0), PALETTE["cyan"], thickness=4)
        mgr.continue_stroke((10.0 + idx * 15, 90.0))
        mgr.end_stroke()

    assert len(mgr.elements) == 5
    # Cap of 3 allows 3 undos -> leaves 2 elements
    undo_steps = 0
    while mgr.undo():
        undo_steps += 1
    assert undo_steps == 3
    assert len(mgr.elements) == 2

    assert mgr.redo() is True
    assert len(mgr.elements) == 3

    # Clear + Undo restores elements; new draw invalidates redo stack
    mgr.clear()
    assert len(mgr.elements) == 0
    assert mgr.undo() is True
    assert len(mgr.elements) == 3

    mgr.start_stroke((5.0, 5.0), PALETTE["red"], thickness=3)
    mgr.end_stroke()
    assert not mgr.can_redo


def test_scene_manager_compose_all_modes_and_resize() -> None:
    """compose() produces valid BGR frames across OVERLAY, FULL_CANVAS, SPLIT, and resizes."""
    mgr = SceneManager(width=200, height=120)
    mgr.start_stroke((40.0, 60.0), PALETTE["magenta"], thickness=6)
    mgr.continue_stroke((160.0, 60.0))
    mgr.end_stroke()

    cam = np.full((120, 200, 3), 80, dtype=np.uint8)
    overlay = mgr.compose(cam, CanvasMode.OVERLAY)
    assert overlay.shape == (120, 200, 3) and overlay.dtype == np.uint8
    assert tuple(int(c) for c in overlay[60, 100]) == PALETTE["magenta"]
    assert tuple(int(c) for c in overlay[10, 10]) == (80, 80, 80)

    full_dark = mgr.compose(cam, CanvasMode.FULL_CANVAS)
    assert tuple(int(c) for c in full_dark[10, 10]) == (25, 25, 30)
    assert tuple(int(c) for c in full_dark[60, 100]) == PALETTE["magenta"]

    mgr.dark_canvas = False
    full_light = mgr.compose(cam, CanvasMode.FULL_CANVAS)
    assert tuple(int(c) for c in full_light[10, 10]) == (245, 245, 248)

    # Odd width SPLIT mode check
    odd_cam = np.full((120, 201, 3), 50, dtype=np.uint8)
    split = mgr.compose(odd_cam, CanvasMode.SPLIT)
    assert split.shape == (120, 201, 3)
    assert mgr.width == 201 and mgr.height == 120
    # Left half reflects camera, right half reflects light canvas background
    assert tuple(int(c) for c in split[10, 20]) == (50, 50, 50)
    assert tuple(int(c) for c in split[10, 180]) == (245, 245, 248)


def test_scene_manager_compose_720p_benchmark() -> None:
    """compose() averages < 2.0 ms/frame at 1280x720 across all 3 CanvasModes."""
    mgr = SceneManager(width=1280, height=720)
    for i in range(6):
        mgr.start_stroke((100.0 + i * 160, 120.0), PALETTE["cyan"], thickness=5)
        mgr.continue_stroke((180.0 + i * 160, 520.0))
        mgr.end_stroke()
    mgr.elements.append(
        ShapeElement(ShapeType.CIRCLE, PALETTE["yellow"], 4, center=(640.0, 360.0), axes=(140.0, 140.0))
    )
    mgr.mark_dirty()

    cam = np.full((720, 1280, 3), 60, dtype=np.uint8)
    for mode in (CanvasMode.OVERLAY, CanvasMode.FULL_CANVAS, CanvasMode.SPLIT):
        for _ in range(3):
            mgr.compose(cam, mode)  # warm up dirty cache and OS allocations
        t0 = time.perf_counter()
        for _ in range(40):
            mgr.compose(cam, mode)
        avg_ms = (time.perf_counter() - t0) / 40.0 * 1000.0
        assert avg_ms < 2.0, f"{mode.value} compose averaged {avg_ms:.3f} ms (>= 2.0 ms)"


# ---------------------------------------------------------------------------
# [T09] Partial Segment Eraser & Mouse Sandbox Tests
# ---------------------------------------------------------------------------

def test_partial_eraser_splits_sparse_stroke_into_two_independent_fragments() -> None:
    """Erasing across the middle of a sparse 2-point stroke splits it cleanly with no stray connector."""
    mgr = SceneManager(width=400, height=300)
    target = StrokeElement(points=[(20.0, 100.0), (320.0, 100.0)], color_bgr=PALETTE["cyan"], thickness=6)
    untouched = StrokeElement(points=[(20.0, 220.0), (320.0, 220.0)], color_bgr=PALETTE["green"], thickness=4)
    untouched_id = untouched.element_id
    target_id = target.element_id
    mgr.elements.extend([target, untouched])
    mgr.mark_dirty()

    assert mgr.erase_at((170.0, 100.0), radius=24.0) is True
    assert len(mgr.elements) == 3

    left, right, kept = mgr.elements
    assert isinstance(left, StrokeElement) and isinstance(right, StrokeElement)
    assert len(left.points) == 2 and len(right.points) == 2  # analytic split, zero point bloat
    assert left.element_id != right.element_id
    assert left.element_id != target_id and right.element_id != target_id
    assert kept.element_id == untouched_id
    assert left.color_bgr == PALETTE["cyan"] and left.thickness == 6
    assert max(x for x, _ in left.points) < 150.0
    assert min(x for x, _ in right.points) > 190.0

    # Exact tangent kiss leaves stroke untouched with original ID
    assert mgr.erase_at((260.0, 220.0 + 2.0 + 10.0), radius=10.0) is False
    assert mgr.elements[-1].element_id == untouched_id

    # Rendered layer has transparent gap where erased
    layer = mgr.render_drawing_layer()
    assert layer[100, 170, 3] == 0
    assert layer[100, 60, 3] == 255
    assert layer[100, 280, 3] == 255


def test_partial_eraser_removes_shapes_only_when_outline_is_hit() -> None:
    """PartialEraser deletes ShapeElements on outline intersection, not hollow interior misses."""
    eraser = PartialEraser()
    shapes = [
        ShapeElement(ShapeType.LINE, PALETTE["cyan"], 4, vertices=[(20.0, 20.0), (120.0, 20.0)]),
        ShapeElement(ShapeType.TRIANGLE, PALETTE["green"], 4, vertices=[(150.0, 20.0), (210.0, 110.0), (90.0, 110.0)]),
        ShapeElement(ShapeType.RECTANGLE, PALETTE["yellow"], 4, vertices=[(240.0, 20.0), (360.0, 20.0), (360.0, 120.0), (240.0, 120.0)]),
        ShapeElement(ShapeType.CIRCLE, PALETTE["magenta"], 4, center=(100.0, 220.0), axes=(50.0, 50.0)),
        ShapeElement(ShapeType.ELLIPSE, PALETTE["red"], 4, center=(260.0, 220.0), axes=(60.0, 30.0), angle_deg=25.0),
    ]

    # Hollow centers miss circle & rectangle outlines
    _, hit_circle_center = eraser.apply([shapes[3]], (100.0, 220.0), radius=15.0)
    _, hit_rect_center = eraser.apply([shapes[2]], (300.0, 70.0), radius=15.0)
    assert hit_circle_center is False and hit_rect_center is False

    # Outline hits remove each primitive cleanly
    outline_pts = [
        (70.0, 20.0),      # LINE
        (150.0, 110.0),    # TRIANGLE bottom edge
        (240.0, 70.0),     # RECTANGLE left edge
        (150.0, 220.0),    # CIRCLE right perimeter
        shapes[4].hit_points()[0],  # ELLIPSE perimeter
    ]
    for shape, hit_pt in zip(shapes, outline_pts):
        remaining, hit = eraser.apply([shape], hit_pt, radius=12.0)
        assert hit is True and remaining == []


def test_scene_manager_continuous_erase_gesture_single_undo() -> None:
    """A continuous eraser drag records exactly 1 Undo snapshot and ignores empty misses."""
    mgr = SceneManager(width=400, height=200)
    mgr.start_stroke((30.0, 100.0), PALETTE["cyan"], thickness=5)
    mgr.continue_stroke((330.0, 100.0))
    mgr.end_stroke()
    orig_id = mgr.elements[0].element_id

    # Miss on empty canvas creates no Undo snapshot
    mgr.begin_erase_gesture()
    assert mgr.erase_at((200.0, 20.0), radius=15.0) is False
    assert len(mgr._undo_stack) == 1  # only the initial draw snapshot

    # Dragging across multiple points splits once and takes only 1 additional snapshot
    assert mgr.erase_at((180.0, 100.0), radius=18.0) is True
    assert mgr.erase_at((195.0, 100.0), radius=18.0) is True
    assert mgr.erase_at((210.0, 100.0), radius=18.0) is True
    mgr.end_erase_gesture()

    assert len(mgr.elements) == 2
    assert len(mgr._undo_stack) == 2

    # 1 Undo restores the entire original stroke intact
    assert mgr.undo() is True
    assert len(mgr.elements) == 1
    assert mgr.elements[0].element_id == orig_id
    assert mgr.redo() is True
    assert len(mgr.elements) == 2


def test_demo_sandbox_headless_mouse_pen_erase_undo_render() -> None:
    """SceneDemoApp works headlessly with mouse Pen/Erase drags, Undo/Redo, and rendering."""
    app = SceneDemoApp(width=400, height=300)

    # Draw horizontal line via mouse
    app.handle_mouse(cv2.EVENT_LBUTTONDOWN, 40, 150)
    app.handle_mouse(cv2.EVENT_MOUSEMOVE, 200, 150)
    app.handle_mouse(cv2.EVENT_MOUSEMOVE, 340, 150)
    app.handle_mouse(cv2.EVENT_LBUTTONUP, 340, 150)
    assert len(app.scene.elements) == 1

    # Switch to Eraser ('E') and split stroke via mouse drag
    assert app.handle_key(ord("e")) is True
    app.handle_mouse(cv2.EVENT_LBUTTONDOWN, 190, 150)
    app.handle_mouse(cv2.EVENT_MOUSEMOVE, 195, 150)
    app.handle_mouse(cv2.EVENT_LBUTTONUP, 195, 150)
    assert len(app.scene.elements) == 2

    # Undo ('Z') -> 1 stroke; insert sample shape ('S') -> 2 elements; cycle CanvasMode ('T')
    assert app.handle_key(ord("z")) is True
    assert len(app.scene.elements) == 1
    assert app.handle_key(ord("s")) is True
    assert len(app.scene.elements) == 2
    assert app.handle_key(ord("t")) is True

    frame = app.render_frame()
    assert frame.shape == (300, 400, 3) and frame.dtype == np.uint8
    assert app.handle_key(ord("q")) is False


# ---------------------------------------------------------------------------
# [T10] Lasso Polygon Selection & 1-Hand Move Tests
# ---------------------------------------------------------------------------

def _draw_lasso_loop(
    mgr: SceneManager,
    pts: List[Tuple[float, float]],
) -> Optional[SelectionBox]:
    """Drive a full Lasso polygon gesture through SceneManager."""
    mgr.handle_lasso(pts[0], PinchState.PINCH_START)
    for pt in pts[1:]:
        mgr.handle_lasso(pt, PinchState.PINCHING)
    return mgr.handle_lasso(pts[-1], PinchState.PINCH_STOP)


def test_lasso_selects_two_strokes_and_one_shape_with_padded_selection_box() -> None:
    """Circling 2 strokes + 1 shape captures all 3 IDs in SelectionBox with 12 px padding."""
    mgr = SceneManager(width=600, height=500)
    s1 = StrokeElement([(100.0, 120.0), (180.0, 120.0)], PALETTE["cyan"], thickness=4)
    s2 = StrokeElement([(110.0, 160.0), (170.0, 180.0)], PALETTE["green"], thickness=6)
    sh_in = ShapeElement(ShapeType.CIRCLE, PALETTE["yellow"], thickness=4, center=(150.0, 220.0), axes=(25.0, 25.0))
    sh_out = ShapeElement(ShapeType.RECTANGLE, PALETTE["red"], thickness=4, vertices=[(420.0, 40.0), (500.0, 40.0), (500.0, 120.0), (420.0, 120.0)])
    mgr.elements.extend([s1, s2, sh_in, sh_out])

    box = _draw_lasso_loop(mgr, [(60.0, 80.0), (240.0, 80.0), (240.0, 280.0), (60.0, 280.0)])
    assert box is not None
    assert set(box.element_ids) == {s1.element_id, s2.element_id, sh_in.element_id}
    assert sh_out.element_id not in box.element_ids
    assert mgr.lasso.state == LassoState.SELECTED

    # Expected union bbox + 12.0 px padding
    expected_boxes = [s1.bbox(), s2.bbox(), sh_in.bbox()]
    assert box.x1 == pytest.approx(min(b[0] for b in expected_boxes) - 12.0, abs=1e-9)
    assert box.y1 == pytest.approx(min(b[1] for b in expected_boxes) - 12.0, abs=1e-9)
    assert box.x2 == pytest.approx(max(b[2] for b in expected_boxes) + 12.0, abs=1e-9)
    assert box.y2 == pytest.approx(max(b[3] for b in expected_boxes) + 12.0, abs=1e-9)


def test_lasso_touch_to_select_and_strict_ratio_modes() -> None:
    """Default min_inside_ratio=0.0 selects on >=1 touched point; 0.5 enforces >=50% coverage."""
    mgr = SceneManager(width=500, height=300)
    long_stroke = StrokeElement([(50.0, 150.0), (250.0, 150.0)], PALETTE["cyan"], thickness=4)
    mgr.elements.append(long_stroke)

    # Loop covers only x=[210..270] (~20% of the 200 px stroke)
    partial_loop = [(210.0, 110.0), (270.0, 110.0), (270.0, 190.0), (210.0, 190.0)]
    box_touch = _draw_lasso_loop(mgr, partial_loop)
    assert box_touch is not None and box_touch.element_ids == [long_stroke.element_id]

    strict_lasso = LassoController(min_inside_ratio=0.5)
    strict_lasso.handle_input(partial_loop[0], PinchState.PINCH_START, mgr)
    for pt in partial_loop[1:]:
        strict_lasso.handle_input(pt, PinchState.PINCHING, mgr)
    assert strict_lasso.handle_input(partial_loop[-1], PinchState.PINCH_STOP, mgr) is None


def test_lasso_one_hand_move_and_single_undo() -> None:
    """Dragging inside SelectionBox shifts selected elements by exact (dx, dy) with 1 Undo."""
    mgr = SceneManager(width=600, height=500)
    s1 = StrokeElement([(100.0, 100.0), (160.0, 140.0)], PALETTE["cyan"], thickness=4)
    sh = ShapeElement(ShapeType.RECTANGLE, PALETTE["yellow"], 4, vertices=[(120.0, 160.0), (180.0, 160.0), (180.0, 210.0), (120.0, 210.0)])
    fixed = StrokeElement([(450.0, 400.0), (500.0, 420.0)], PALETTE["red"], thickness=4)
    mgr.elements.extend([s1, sh, fixed])

    box = _draw_lasso_loop(mgr, [(70.0, 70.0), (220.0, 70.0), (220.0, 240.0), (70.0, 240.0)])
    assert box is not None
    orig_box = (box.x1, box.y1, box.x2, box.y2)

    cx, cy = box.center
    # Tap without moving inside SelectionBox must not push an empty Undo snapshot
    mgr.handle_lasso((cx, cy), PinchState.PINCH_START)
    mgr.handle_lasso((cx, cy), PinchState.PINCH_STOP)
    assert not mgr.can_undo

    mgr.handle_lasso((cx, cy), PinchState.PINCH_START)
    assert mgr.lasso.state == LassoState.DRAGGING_MOVE
    mgr.handle_lasso((cx + 15.0, cy - 10.0), PinchState.PINCHING)
    mgr.handle_lasso((cx + 45.0, cy - 30.0), PinchState.PINCHING)
    mgr.handle_lasso((cx + 45.0, cy - 30.0), PinchState.PINCH_STOP)

    assert mgr.lasso.state == LassoState.SELECTED
    assert s1.points[0] == pytest.approx((145.0, 70.0), abs=1e-9)
    assert s1.points[1] == pytest.approx((205.0, 110.0), abs=1e-9)
    assert sh.vertices is not None and sh.vertices[0] == pytest.approx((165.0, 130.0), abs=1e-9)
    assert fixed.points == [(450.0, 400.0), (500.0, 420.0)]
    assert (box.x1, box.y1, box.x2, box.y2) == pytest.approx(
        (orig_box[0] + 45.0, orig_box[1] - 30.0, orig_box[2] + 45.0, orig_box[3] - 30.0), abs=1e-9
    )

    # Single undo restores original coordinates and clears selection box
    assert mgr.undo() is True
    assert mgr.selection_box is None
    assert mgr.elements[0].points[0] == pytest.approx((100.0, 100.0), abs=1e-9)  # type: ignore[attr-defined]


def test_lasso_tap_outside_clears_selection_and_starts_new_loop() -> None:
    """Tapping outside SelectionBox immediately clears selection and begins a new loop."""
    mgr = SceneManager(width=500, height=400)
    mgr.elements.append(StrokeElement([(100.0, 100.0), (150.0, 150.0)], PALETTE["cyan"], 4))
    assert _draw_lasso_loop(mgr, [(70.0, 70.0), (190.0, 70.0), (190.0, 190.0), (70.0, 190.0)]) is not None

    # Tap outside starts fresh loop and clears selection immediately
    mgr.handle_lasso((400.0, 350.0), PinchState.PINCH_START)
    assert mgr.selection_box is None
    assert mgr.lasso.state == LassoState.DRAWING_LOOP
    mgr.handle_lasso((400.0, 350.0), PinchState.PINCH_STOP)
    assert mgr.selection_box is None and mgr.lasso.state == LassoState.IDLE


# ---------------------------------------------------------------------------
# [T11] Lasso 4-Corner Resize, Delete Handle & Combined E2E Integration Tests
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "handle, opposite_handle, drag_offset",
    [
        (ResizeHandle.TL, ResizeHandle.BR, (-40.0, -30.0)),
        (ResizeHandle.TR, ResizeHandle.BL, (50.0, -20.0)),
        (ResizeHandle.BL, ResizeHandle.TR, (-30.0, 40.0)),
        (ResizeHandle.BR, ResizeHandle.TL, (60.0, 50.0)),
    ],
)
def test_lasso_four_corner_resize_pins_opposite_and_is_lossless(
    handle: ResizeHandle,
    opposite_handle: ResizeHandle,
    drag_offset: Tuple[float, float],
) -> None:
    """Dragging any of TL/TR/BL/BR pins opposite corner, avoids float drift, and undoes in 1 step."""
    mgr = SceneManager(width=800, height=600)
    stroke = StrokeElement([(200.0, 200.0), (300.0, 280.0)], PALETTE["cyan"], thickness=4)
    circle = ShapeElement(ShapeType.CIRCLE, PALETTE["yellow"], thickness=4, center=(250.0, 240.0), axes=(30.0, 30.0))
    mgr.elements.extend([stroke, circle])

    box = _draw_lasso_loop(mgr, [(160.0, 160.0), (340.0, 160.0), (340.0, 320.0), (160.0, 320.0)])
    assert box is not None
    orig_anchor = box.corner_handles()[opposite_handle]
    start_corner = box.corner_handles()[handle]
    orig_w, orig_h = box.width, box.height

    # Tapping a corner without dragging must NOT push an empty Undo snapshot
    mgr.handle_lasso(start_corner, PinchState.PINCH_START)
    mgr.handle_lasso(start_corner, PinchState.PINCH_STOP)
    assert not mgr.can_undo

    # Multi-frame drag: out -> back to 1.0x -> final target (verifies 1.0x snap-back & zero drift)
    mgr.handle_lasso(start_corner, PinchState.PINCH_START)
    assert mgr.lasso.state == LassoState.DRAGGING_RESIZE
    mgr.handle_lasso((start_corner[0] + drag_offset[0] * 0.4, start_corner[1] + drag_offset[1] * 0.4), PinchState.PINCHING)
    mgr.handle_lasso(start_corner, PinchState.PINCHING)
    assert mgr.elements[0].points[0] == pytest.approx((200.0, 200.0), abs=1e-9)  # type: ignore[attr-defined]
    final_pt = (start_corner[0] + drag_offset[0], start_corner[1] + drag_offset[1])
    mgr.handle_lasso(final_pt, PinchState.PINCHING)
    mgr.handle_lasso(final_pt, PinchState.PINCH_STOP)

    assert mgr.lasso.state == LassoState.SELECTED
    new_box = mgr.selection_box
    assert new_box is not None
    assert new_box.corner_handles()[opposite_handle] == pytest.approx(orig_anchor, abs=1e-9)

    expected_sx = new_box.width / orig_w
    expected_sy = new_box.height / orig_h
    expected_p0 = (
        orig_anchor[0] + (200.0 - orig_anchor[0]) * expected_sx,
        orig_anchor[1] + (200.0 - orig_anchor[1]) * expected_sy,
    )
    assert mgr.elements[0].points[0] == pytest.approx(expected_p0, abs=1e-9)  # type: ignore[attr-defined]
    # Non-uniform resize promotes CIRCLE -> ELLIPSE cleanly
    if abs(expected_sx - expected_sy) > 1e-6:
        assert mgr.elements[1].shape_type == ShapeType.ELLIPSE  # type: ignore[attr-defined]

    # Single Undo restores original coordinates and shape type
    assert mgr.undo() is True
    assert mgr.elements[0].points[0] == pytest.approx((200.0, 200.0), abs=1e-9)  # type: ignore[attr-defined]
    assert mgr.elements[1].shape_type == ShapeType.CIRCLE  # type: ignore[attr-defined]


def test_lasso_resize_clamps_minimum_size_and_delete_handle() -> None:
    """Resize clamps >= 24 px past opposite corner, and Delete removes only selected elements."""
    mgr = SceneManager(width=600, height=500)
    sel_stroke = StrokeElement([(100.0, 100.0), (180.0, 160.0)], PALETTE["cyan"], thickness=4)
    keep_stroke = StrokeElement([(400.0, 350.0), (480.0, 390.0)], PALETTE["green"], thickness=4)
    mgr.elements.extend([sel_stroke, keep_stroke])

    box = _draw_lasso_loop(mgr, [(70.0, 70.0), (210.0, 70.0), (210.0, 200.0), (70.0, 200.0)])
    assert box is not None

    # Drag BR past TL -> clamped safely to >= 24 px with no inversion/crash
    br = box.corner_handles()[ResizeHandle.BR]
    mgr.handle_lasso(br, PinchState.PINCH_START)
    mgr.handle_lasso((10.0, 10.0), PinchState.PINCHING)
    mgr.handle_lasso((10.0, 10.0), PinchState.PINCH_STOP)

    clamped = mgr.selection_box
    assert clamped is not None
    assert clamped.width == pytest.approx(24.0, abs=1e-9)
    assert clamped.height == pytest.approx(24.0, abs=1e-9)

    # Tap Delete ('x') button -> deletes only selected stroke, keeps keep_stroke
    dx1, dy1, dx2, dy2 = clamped.delete_button_rect()
    del_pt = ((dx1 + dx2) * 0.5, (dy1 + dy2) * 0.5)
    mgr.handle_lasso(del_pt, PinchState.PINCH_START)
    assert mgr.selection_box is None
    assert mgr.lasso.state == LassoState.IDLE
    assert [el.element_id for el in mgr.elements] == [keep_stroke.element_id]

    # Undo restores the deleted stroke
    assert mgr.undo() is True
    assert len(mgr.elements) == 2


def test_combined_dev2_end_to_end_workflow() -> None:
    """Combined integration: Draw -> Snap -> Erase split -> Lasso Select -> Move -> Resize -> Delete -> Undo/Redo -> Render."""
    app = SceneDemoApp(width=800, height=600)

    # 1. Draw a horizontal stroke and snap a circle via mouse + Replace
    app.handle_mouse(cv2.EVENT_LBUTTONDOWN, 100, 400)
    app.handle_mouse(cv2.EVENT_MOUSEMOVE, 250, 400)
    app.handle_mouse(cv2.EVENT_MOUSEMOVE, 400, 400)
    app.handle_mouse(cv2.EVENT_LBUTTONUP, 400, 400)
    app.scene.start_stroke((200.0, 160.0), PALETTE["yellow"], 5)
    assert app.scene.replace_active_with_shape(
        ShapeFitResult(ShapeType.CIRCLE, 0.99, center=(200.0, 160.0), axes=(40.0, 40.0))
    )
    app.scene.end_stroke()
    assert len(app.scene.elements) == 2

    # 2. Partial Erase splits the horizontal stroke into 2 independent segments
    app.handle_key(ord("e"))
    app.handle_mouse(cv2.EVENT_LBUTTONDOWN, 250, 400)
    app.handle_mouse(cv2.EVENT_LBUTTONUP, 250, 400)
    assert len(app.scene.elements) == 3  # 2 stroke halves + 1 circle

    # 3. Lasso selects left half + circle, moves (+50, +20), resizes BR (+40, +30)
    app.handle_key(ord("l"))
    loop = [(60, 100), (260, 100), (260, 440), (60, 440)]
    app.handle_mouse(cv2.EVENT_LBUTTONDOWN, *loop[0])
    for lx, ly in loop[1:]:
        app.handle_mouse(cv2.EVENT_MOUSEMOVE, lx, ly)
    app.handle_mouse(cv2.EVENT_LBUTTONUP, *loop[-1])
    assert app.scene.selection_box is not None and len(app.scene.selection_box.element_ids) == 2

    cx, cy = app.scene.selection_box.center
    app.handle_mouse(cv2.EVENT_LBUTTONDOWN, int(cx), int(cy))
    app.handle_mouse(cv2.EVENT_MOUSEMOVE, int(cx + 50), int(cy + 20))
    app.handle_mouse(cv2.EVENT_LBUTTONUP, int(cx + 50), int(cy + 20))

    brx, bry = app.scene.selection_box.corner_handles()[ResizeHandle.BR]
    app.handle_mouse(cv2.EVENT_LBUTTONDOWN, int(round(brx)), int(round(bry)))
    app.handle_mouse(cv2.EVENT_MOUSEMOVE, int(round(brx + 40)), int(round(bry + 30)))
    app.handle_mouse(cv2.EVENT_LBUTTONUP, int(round(brx + 40)), int(round(bry + 30)))

    # Verify visual frame rendering with active SelectionBox + handles + Delete button
    demo_frame = app.render_frame()
    assert demo_frame.shape == (600, 800, 3)

    # 4. Delete selected 2 elements via Delete ('x') handle, leaving only right stroke half
    dx1, dy1, dx2, dy2 = app.scene.selection_box.delete_button_rect()
    app.handle_mouse(cv2.EVENT_LBUTTONDOWN, int(round((dx1 + dx2) * 0.5)), int(round((dy1 + dy2) * 0.5)))
    app.handle_mouse(cv2.EVENT_LBUTTONUP, int(round((dx1 + dx2) * 0.5)), int(round((dy1 + dy2) * 0.5)))
    assert len(app.scene.elements) == 1

    # 5. Undo back through Delete -> Resize -> Move -> Erase split -> Snap -> Draw, then Redo all
    steps_undone = 0
    while app.scene.undo():
        steps_undone += 1
    assert steps_undone == 6 and len(app.scene.elements) == 0

    steps_redone = 0
    while app.scene.redo():
        steps_redone += 1
    assert steps_redone == 6 and len(app.scene.elements) == 1

    # Clean BGRA layer and all 3 CanvasModes work at the end
    assert app.scene.render_drawing_layer().shape == (600, 800, 4)
    cam = np.zeros((600, 800, 3), dtype=np.uint8)
    for mode in (CanvasMode.OVERLAY, CanvasMode.SPLIT, CanvasMode.FULL_CANVAS):
        assert app.scene.compose(cam, mode).shape == (600, 800, 3)


def test_scene_module_has_no_legacy_imports() -> None:
    """Files inside src/scene/ must never import src.legacy_* modules."""
    scene_dir = Path(__file__).resolve().parent.parent / "src" / "scene"
    for py_file in scene_dir.rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("src.legacy_"), f"{py_file} imports {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("src.legacy_"), f"{py_file} imports {node.module}"
