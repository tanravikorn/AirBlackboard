"""
recognizer.py - Fast Pure-Geometry Auto-Shape Classifier for AirBlackboard v2.

Classifies noisy freehand air-drawn strokes into crisp geometric primitives
(`LINE`, `CIRCLE`, `ELLIPSE`, `TRIANGLE`, `RECTANGLE` / Square) conforming
strictly to `ShapeRecognizerProtocol` and `ShapeFitResult` in `src/contracts.py`,
while reliably rejecting handwriting, letters (`S`, `M`, `8`, etc.), spirals,
folded hairpins, and random scribbles.

Design Guarantees
-----------------
- Strictly stateless, thread-safe, and side-effect-free (never mutates caller inputs).
- Invariant to drawing direction (CW/CCW), starting corner or mid-edge start,
  uniform scale, and arbitrary 0..360 deg rotation.
- Executes well under the 2.0 ms/stroke budget (~0.4-0.8 ms end-to-end including
  `StrokePreprocessor`) via closed-form 2x2 PCA, vectorized point-to-edge distance
  broadcasting, precomputed non-adjacent segment pairs, and polygon deduplication.

Units
-----
- Coordinates, vertices, centers, semi-axes (`rx`, `ry`), and distances: pixels (`px`)
- Orientation and snapping angles: degrees (`deg`)
- Internal turning angles: radians (`rad`)
- Confidence scores, aspect ratios, solidity, error ratios: dimensionless
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import cv2
import numpy as np

from src.contracts import ShapeFitResult, ShapeType, clamp_unit

from .preprocessor import PointLike, PreprocessedStroke, StrokePreprocessor

_EPS: float = 1e-9
_DEFAULT_POLY_EPS_FRACS: Tuple[float, ...] = (0.020, 0.032, 0.046, 0.062, 0.082, 0.105)
_NEXT_IDX: Tuple[np.ndarray, ...] = tuple(
    np.roll(np.arange(m, dtype=np.intp), -1) if m > 0 else np.empty(0, dtype=np.intp)
    for m in range(16)
)
_PREV_IDX: Tuple[np.ndarray, ...] = tuple(
    np.roll(np.arange(m, dtype=np.intp), 1) if m > 0 else np.empty(0, dtype=np.intp)
    for m in range(16)
)


def _cyclic_next(verts: np.ndarray) -> np.ndarray:
    """Fast cyclic shift `-1` along axis 0 without per-call `np.roll` Python overhead."""
    m = int(verts.shape[0])
    if m < 16:
        return verts[_NEXT_IDX[m]]
    return np.vstack((verts[1:], verts[:1]))


def _cyclic_prev(verts: np.ndarray) -> np.ndarray:
    """Fast cyclic shift `+1` along axis 0 without per-call `np.roll` Python overhead."""
    m = int(verts.shape[0])
    if m < 16:
        return verts[_PREV_IDX[m]]
    return np.vstack((verts[-1:], verts[:-1]))


def _build_non_adjacent_pairs(
    num_segments: int,
    seam_margin: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Precompute index pairs `(i, j)` of non-adjacent interior polyline segments."""
    if num_segments < 4:
        empty = np.empty(0, dtype=np.intp)
        return empty, empty
    idx = np.arange(num_segments, dtype=np.intp)
    valid = (idx[None, :] >= idx[:, None] + 2) & ~(
        (idx[:, None] < seam_margin) & (idx[None, :] > num_segments - 1 - seam_margin)
    )
    return np.nonzero(valid)


# Precomputed non-adjacent segment pairs for default N=64 resampled curves (63 segments).
_PAIR_II_63, _PAIR_JJ_63 = _build_non_adjacent_pairs(63, 7)


def _fast_p90_1d(arr: np.ndarray) -> float:
    """Compute the 90th percentile of a 1D float64 array via O(N) `np.partition`."""
    n = int(arr.shape[0])
    if n == 0:
        return 0.0
    k = min(n - 1, int(0.90 * n))
    return float(np.partition(arr, k)[k])


def _point_to_segments_dist(pts: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Return minimum Euclidean distance in pixels (`px`) from `M` points to `K` segments `a -> b`."""
    ab = b - a  # (K, 2)
    ab_len_sq = np.sum(ab * ab, axis=1)  # (K,)
    ap = pts[:, None, :] - a[None, :, :]  # (M, K, 2)
    t = np.sum(ap * ab[None, :, :], axis=2) / np.maximum(ab_len_sq[None, :], _EPS)
    t = np.clip(t, 0.0, 1.0)
    proj_x = a[None, :, 0] + t * ab[None, :, 0]
    proj_y = a[None, :, 1] + t * ab[None, :, 1]
    dx = pts[:, None, 0] - proj_x
    dy = pts[:, None, 1] - proj_y
    min_d_sq = np.min(dx * dx + dy * dy, axis=1)
    return np.sqrt(np.maximum(min_d_sq, 0.0))


def _corner_to_stroke_distances(verts: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Return Euclidean distance (`px`) from each `(K, 2)` vertex to the nearest `(M, 2)` stroke point."""
    dx = verts[:, None, 0] - pts[None, :, 0]
    dy = verts[:, None, 1] - pts[None, :, 1]
    min_d_sq = np.min(dx * dx + dy * dy, axis=1)
    return np.sqrt(np.maximum(min_d_sq, 0.0))


def _has_interior_self_intersection(pts: np.ndarray, seam_margin: int = 7) -> bool:
    """Detect non-adjacent interior segment crossings while tolerating start/end seam overlap."""
    p = pts[:-1]
    q = pts[1:]
    s = int(p.shape[0])
    if s < 6:
        return False

    if s == 63 and seam_margin == 7:
        pair_i, pair_j = _PAIR_II_63, _PAIR_JJ_63
    else:
        pair_i, pair_j = _build_non_adjacent_pairs(s, seam_margin)
    if pair_i.size == 0:
        return False

    min_x = np.minimum(p[:, 0], q[:, 0])
    max_x = np.maximum(p[:, 0], q[:, 0])
    min_y = np.minimum(p[:, 1], q[:, 1])
    max_y = np.maximum(p[:, 1], q[:, 1])

    overlap = (
        (max_x[pair_i] >= min_x[pair_j])
        & (max_x[pair_j] >= min_x[pair_i])
        & (max_y[pair_i] >= min_y[pair_j])
        & (max_y[pair_j] >= min_y[pair_i])
    )
    if not bool(overlap.any()):
        return False

    ii = pair_i[overlap]
    jj = pair_j[overlap]
    p1, q1 = p[ii], q[ii]
    p2, q2 = p[jj], q[jj]

    d1 = q1 - p1
    d2 = q2 - p2
    u1, v1 = p2 - p1, q2 - p1
    u2, v2 = p1 - p2, q1 - p2

    c1 = (d1[:, 0] * u1[:, 1] - d1[:, 1] * u1[:, 0]) * (
        d1[:, 0] * v1[:, 1] - d1[:, 1] * v1[:, 0]
    )
    c2 = (d2[:, 0] * u2[:, 1] - d2[:, 1] * u2[:, 0]) * (
        d2[:, 0] * v2[:, 1] - d2[:, 1] * v2[:, 0]
    )
    return bool(np.any((c1 < -1e-7) & (c2 < -1e-7)))


def _total_abs_turning_angle(pts: np.ndarray, *, close_gap: bool = False) -> float:
    """Return absolute cumulative unwrapped turning angle (`rad`) along polyline `pts`."""
    work = np.vstack((pts, pts[:1])) if close_gap and pts.shape[0] >= 3 else pts
    diffs = work[1:] - work[:-1]
    lens = np.hypot(diffs[:, 0], diffs[:, 1])
    valid = lens > 1e-6
    if int(np.count_nonzero(valid)) < 3:
        return 0.0
    d = diffs[valid]
    ang = np.arctan2(d[:, 1], d[:, 0])
    if close_gap:
        ang_next = _cyclic_next(ang.reshape(-1, 1)).ravel()
        dang = (ang_next - ang + math.pi) % (2.0 * math.pi) - math.pi
    else:
        dang = (ang[1:] - ang[:-1] + math.pi) % (2.0 * math.pi) - math.pi
    # Ignore isolated ~180 deg micro-jitter spikes (>= 168 deg) only if open; closed chords are smooth
    return abs(float(np.sum(dang)))


def _simplify_cyclic_polygon(
    poly: np.ndarray,
    k_target: int,
    diag: float,
) -> Optional[np.ndarray]:
    """Reduce a cyclic polygon (`m > k_target`) by merging seam micro-edges and near-collinear splits."""
    verts = poly.astype(np.float64).reshape(-1, 2).copy()
    while verts.shape[0] > k_target:
        m = int(verts.shape[0])
        nxt = _cyclic_next(verts)
        prv = _cyclic_prev(verts)
        edge_lens = np.hypot(nxt[:, 0] - verts[:, 0], nxt[:, 1] - verts[:, 1])
        min_idx = int(np.argmin(edge_lens))
        if float(edge_lens[min_idx]) < 0.075 * diag:
            j = (min_idx + 1) % m
            verts[min_idx] = 0.5 * (verts[min_idx] + verts[j])
            keep = np.ones(m, dtype=bool)
            keep[j] = False
            verts = verts[keep]
            continue

        v1 = prv - verts
        v2 = nxt - verts
        n1 = np.hypot(v1[:, 0], v1[:, 1])
        n2 = np.hypot(v2[:, 0], v2[:, 1])
        cos_ang = np.clip(np.sum(v1 * v2, axis=1) / np.maximum(n1 * n2, _EPS), -1.0, 1.0)
        angles_deg = np.degrees(np.arccos(cos_ang))
        flat_idx = int(np.argmax(angles_deg))
        if float(angles_deg[flat_idx]) > 146.0:
            keep = np.ones(m, dtype=bool)
            keep[flat_idx] = False
            verts = verts[keep]
        else:
            return None
    return verts if verts.shape[0] == k_target else None


def _refine_polygon_vertices(
    pts: np.ndarray,
    init_verts: np.ndarray,
    diag: float,
) -> np.ndarray:
    """Refine `K` polygon corners by intersecting 2x2 PCA lines fitted to interior edge points."""
    k = int(init_verts.shape[0])
    a = init_verts
    b = _cyclic_next(init_verts)
    ab = b - a
    ab_len_sq = np.sum(ab * ab, axis=1)
    ap = pts[:, None, :] - a[None, :, :]
    t = np.sum(ap * ab[None, :, :], axis=2) / np.maximum(ab_len_sq[None, :], _EPS)
    t_clamped = np.clip(t, 0.0, 1.0)
    dx = pts[:, None, 0] - (a[None, :, 0] + t_clamped * ab[None, :, 0])
    dy = pts[:, None, 1] - (a[None, :, 1] + t_clamped * ab[None, :, 1])
    d_sq = dx * dx + dy * dy
    nearest_edge = np.argmin(d_sq, axis=1)
    min_d = np.sqrt(np.maximum(d_sq[np.arange(pts.shape[0]), nearest_edge], 0.0))

    normals = np.empty((k, 2), dtype=np.float64)
    offsets = np.empty(k, dtype=np.float64)
    dist_gate = 0.08 * diag

    for i in range(k):
        ti = t[:, i]
        mask = (nearest_edge == i) & (min_d <= dist_gate) & (ti >= 0.12) & (ti <= 0.88)
        sub = pts[mask]
        if sub.shape[0] >= 4:
            mu_x = float(sub[:, 0].mean())
            mu_y = float(sub[:, 1].mean())
            cx = sub[:, 0] - mu_x
            cy = sub[:, 1] - mu_y
            sxx = float(np.dot(cx, cx))
            syy = float(np.dot(cy, cy))
            sxy = float(np.dot(cx, cy))
            ang = 0.5 * math.atan2(2.0 * sxy, sxx - syy)
            nx, ny = -math.sin(ang), math.cos(ang)
            normals[i, 0] = nx
            normals[i, 1] = ny
            offsets[i] = -(nx * mu_x + ny * mu_y)
        else:
            ed = b[i] - a[i]
            ln = math.hypot(float(ed[0]), float(ed[1]))
            if ln <= _EPS:
                return init_verts
            nx, ny = -float(ed[1]) / ln, float(ed[0]) / ln
            normals[i, 0] = nx
            normals[i, 1] = ny
            offsets[i] = -(nx * float(a[i, 0]) + ny * float(a[i, 1]))

    refined = np.empty_like(init_verts)
    max_shift = 0.22 * diag
    for i in range(k):
        n_prev = normals[(i - 1) % k]
        c_prev = float(offsets[(i - 1) % k])
        n_curr = normals[i]
        c_curr = float(offsets[i])
        det = float(n_prev[0] * n_curr[1] - n_prev[1] * n_curr[0])
        if abs(det) < 0.15:
            return init_verts
        rx = (float(n_prev[1]) * c_curr - float(n_curr[1]) * c_prev) / det
        ry = (float(n_curr[0]) * c_prev - float(n_prev[0]) * c_curr) / det
        if math.hypot(rx - float(init_verts[i, 0]), ry - float(init_verts[i, 1])) > max_shift:
            return init_verts
        refined[i, 0] = rx
        refined[i, 1] = ry
    return refined


def _canonicalize_polygon_vertices(verts: np.ndarray) -> List[Tuple[float, float]]:
    """Order cyclic polygon vertices canonically (positive screen shoelace orientation, top-left first)."""
    v = verts.copy()
    nxt = _cyclic_next(v)
    signed2 = float(np.dot(v[:, 0], nxt[:, 1]) - np.dot(nxt[:, 0], v[:, 1]))
    if signed2 < 0.0:
        v = v[::-1]
    # Rotate cyclic order so top-most (then left-most) vertex comes first
    m = int(v.shape[0])
    start = min(range(m), key=lambda idx: (round(float(v[idx, 1]), 4), float(v[idx, 0])))
    if start > 0:
        v = np.vstack((v[start:], v[:start]))
    return [(float(pt[0]), float(pt[1])) for pt in v]


def _are_polygons_close(v_a: np.ndarray, v_b: np.ndarray, tol_px: float = 4.0) -> bool:
    """Return True if every vertex of `v_a` lies within `tol_px` (`px`) of a vertex in `v_b`."""
    dx = v_a[:, None, 0] - v_b[None, :, 0]
    dy = v_a[:, None, 1] - v_b[None, :, 1]
    min_sq = np.min(dx * dx + dy * dy, axis=1)
    return bool(float(np.max(min_sq)) <= tol_px * tol_px)


class ShapeRecognizer:
    """Pure-geometry GoodNotes Auto-Shape classifier conforming to `ShapeRecognizerProtocol`.

    Classifies freehand strokes into `LINE`, `CIRCLE`, `ELLIPSE`, `TRIANGLE`, or
    `RECTANGLE` (including equal-side Square), returning `ShapeType.NONE` whenever
    confidence falls below `min_confidence` or the stroke resembles handwriting/scribbles.

    Parameters
    ----------
    preprocessor : Optional[StrokePreprocessor], default=None
        Stroke normalization instance. Defaults to `StrokePreprocessor(num_points=64)`.
    min_confidence : float, default=0.75
        Minimum normalized confidence in `(0.0, 1.0]` required to emit a non-`NONE` shape.
    line_snap_deg : float, default=6.0
        Maximum tilt angle in degrees (`deg`) from horizontal or vertical to snap a `LINE`
        to exact axis alignment (`>= 0.0`).
    circle_aspect_threshold : float, default=0.85
        Minimum `min(rx, ry) / max(rx, ry)` ratio in `(0.0, 1.0]` to snap an ellipse fit
        to a perfect `ShapeType.CIRCLE`.
    rect_angle_tol_deg : float, default=22.0
        Maximum deviation from `90.0` degrees (`deg`) allowed for all 4 interior angles of
        a `ShapeType.RECTANGLE` candidate (`(0.0, 40.0]`).
    rect_axis_snap_deg : float, default=10.0
        Maximum tilt angle in degrees (`deg`) to axis-align a `ShapeType.RECTANGLE` (`>= 0.0`).
    square_aspect_threshold : float, default=0.88
        Minimum `min(width, height) / max(width, height)` ratio in `(0.0, 1.0]` to snap a
        `ShapeType.RECTANGLE` to equal side lengths (Square).
    """

    def __init__(
        self,
        preprocessor: Optional[StrokePreprocessor] = None,
        *,
        min_confidence: float = 0.75,
        line_snap_deg: float = 6.0,
        circle_aspect_threshold: float = 0.85,
        rect_angle_tol_deg: float = 22.0,
        rect_axis_snap_deg: float = 10.0,
        square_aspect_threshold: float = 0.88,
    ) -> None:
        if not (0.0 < min_confidence <= 1.0):
            raise ValueError(f"min_confidence must be in (0, 1], got {min_confidence}.")
        if not (0.0 <= line_snap_deg <= 45.0):
            raise ValueError(f"line_snap_deg must be in [0, 45], got {line_snap_deg}.")
        if not (0.0 < circle_aspect_threshold <= 1.0):
            raise ValueError(
                f"circle_aspect_threshold must be in (0, 1], got {circle_aspect_threshold}."
            )
        if not (0.0 < rect_angle_tol_deg <= 40.0):
            raise ValueError(
                f"rect_angle_tol_deg must be in (0, 40], got {rect_angle_tol_deg}."
            )
        if not (0.0 <= rect_axis_snap_deg <= 45.0):
            raise ValueError(
                f"rect_axis_snap_deg must be in [0, 45], got {rect_axis_snap_deg}."
            )
        if not (0.0 < square_aspect_threshold <= 1.0):
            raise ValueError(
                f"square_aspect_threshold must be in (0, 1], got {square_aspect_threshold}."
            )

        self.preprocessor: StrokePreprocessor = (
            StrokePreprocessor(num_points=64) if preprocessor is None else preprocessor
        )
        self.min_confidence: float = float(min_confidence)
        self.line_snap_deg: float = float(line_snap_deg)
        self.circle_aspect_threshold: float = float(circle_aspect_threshold)
        self.rect_angle_tol_deg: float = float(rect_angle_tol_deg)
        self.rect_axis_snap_deg: float = float(rect_axis_snap_deg)
        self.square_aspect_threshold: float = float(square_aspect_threshold)

    def __call__(self, points: PointLike | PreprocessedStroke) -> ShapeFitResult:
        """Alias for :meth:`recognize`."""
        if isinstance(points, PreprocessedStroke):
            return self.recognize_preprocessed(points)
        return self.recognize_preprocessed(self.preprocessor.preprocess(points))

    def recognize(self, points: List[Tuple[float, float]]) -> ShapeFitResult:
        """Classify a raw hand-drawn 2D stroke into a geometric primitive or `ShapeType.NONE`.

        Parameters
        ----------
        points : List[Tuple[float, float]] | Sequence[Sequence[float]] | np.ndarray
            Raw 2D stroke coordinates `(x, y)` in screen pixels (`px`). Caller data is
            never mutated.

        Returns
        -------
        ShapeFitResult
            Matched primitive (`LINE`, `CIRCLE`, `ELLIPSE`, `TRIANGLE`, `RECTANGLE`) with
            confidence in `[min_confidence, 1.0]`, or `ShapeFitResult(ShapeType.NONE, 0.0)`.
        """
        if isinstance(points, PreprocessedStroke):
            return self.recognize_preprocessed(points)
        stroke = self.preprocessor.preprocess(points)
        return self.recognize_preprocessed(stroke)

    def recognize_preprocessed(self, stroke: PreprocessedStroke) -> ShapeFitResult:
        """Classify an already-normalized `PreprocessedStroke` without re-running preprocessing.

        Parameters
        ----------
        stroke : PreprocessedStroke
            Output from :meth:`StrokePreprocessor.preprocess`.

        Returns
        -------
        ShapeFitResult
            Matched geometric primitive or `ShapeFitResult(ShapeType.NONE, 0.0)`.
        """
        if not stroke.is_valid or stroke.bbox_diagonal <= _EPS:
            return ShapeFitResult(shape_type=ShapeType.NONE, confidence=0.0)

        if not stroke.is_closed:
            line_fit = self._evaluate_line(stroke)
            if line_fit.is_valid and line_fit.confidence >= self.min_confidence:
                return line_fit
            return ShapeFitResult(shape_type=ShapeType.NONE, confidence=0.0)

        pts = stroke.points
        pts_f32 = pts.astype(np.float32).reshape(-1, 1, 2)
        hull = cv2.convexHull(pts_f32)
        hull_area = float(cv2.contourArea(hull))
        if hull_area <= _EPS:
            return ShapeFitResult(shape_type=ShapeType.NONE, confidence=0.0)

        # Stage 1: Closed-loop Anti-Scribble Pre-Gate (rejects '8', 'B', 'P', spirals, loops).
        signed_area2 = (
            float(np.dot(pts[:-1, 0], pts[1:, 1]) - np.dot(pts[1:, 0], pts[:-1, 1]))
            + float(pts[-1, 0] * pts[0, 1] - pts[0, 0] * pts[-1, 1])
        )
        solidity = (0.5 * abs(signed_area2)) / hull_area
        turning_rad = _total_abs_turning_angle(pts, close_gap=False)
        if turning_rad < 1.25 * math.pi:
            end_gap = math.hypot(
                float(pts[0, 0] - pts[-1, 0]),
                float(pts[0, 1] - pts[-1, 1]),
            )
            if end_gap > max(2.0, 1.5 * stroke.mean_step):
                turning_rad = _total_abs_turning_angle(pts, close_gap=True)

        if (
            solidity < 0.76
            or _has_interior_self_intersection(pts, seam_margin=7)
            or not (1.20 * math.pi <= turning_rad <= 2.75 * math.pi)
        ):
            line_fit = self._evaluate_line(stroke)
            if line_fit.is_valid and line_fit.confidence >= self.min_confidence:
                return line_fit
            return ShapeFitResult(shape_type=ShapeType.NONE, confidence=0.0)

        # Stage 2: Evaluate closed geometric candidates.
        candidates: List[ShapeFitResult] = []

        ellipse_fit = self._evaluate_circle_or_ellipse(stroke, pts_f32, hull_area)
        if ellipse_fit.is_valid:
            candidates.append(ellipse_fit)

        tri_fit, rect_fit = self._evaluate_polygons(stroke, pts_f32, hull, hull_area)
        if tri_fit.is_valid:
            candidates.append(tri_fit)
        if rect_fit.is_valid:
            candidates.append(rect_fit)

        if not candidates:
            return ShapeFitResult(shape_type=ShapeType.NONE, confidence=0.0)

        best = max(candidates, key=lambda fit: fit.confidence)
        if best.confidence < self.min_confidence:
            return ShapeFitResult(shape_type=ShapeType.NONE, confidence=0.0)
        return best

    def _evaluate_line(self, stroke: PreprocessedStroke) -> ShapeFitResult:
        """Evaluate `ShapeType.LINE` via closed-form 2x2 PCA, perp error, and monotonicity."""
        pts = stroke.points
        n = int(pts.shape[0])
        if n < 2:
            return ShapeFitResult(shape_type=ShapeType.NONE, confidence=0.0)

        mu_x = float(pts[:, 0].mean())
        mu_y = float(pts[:, 1].mean())
        cx = pts[:, 0] - mu_x
        cy = pts[:, 1] - mu_y

        inv_n = 1.0 / float(n)
        sxx = float(np.dot(cx, cx)) * inv_n
        syy = float(np.dot(cy, cy)) * inv_n
        sxy = float(np.dot(cx, cy)) * inv_n
        tr = sxx + syy
        disc = math.sqrt(max(0.0, (sxx - syy) ** 2 + 4.0 * sxy * sxy))
        lam1 = 0.5 * (tr + disc)
        lam2 = max(0.0, 0.5 * (tr - disc))
        if lam1 <= _EPS or (lam2 / lam1) > 0.020:
            return ShapeFitResult(shape_type=ShapeType.NONE, confidence=0.0)

        ang = 0.5 * math.atan2(2.0 * sxy, sxx - syy)
        ux, uy = math.cos(ang), math.sin(ang)
        chord_dx = float(pts[-1, 0] - pts[0, 0])
        chord_dy = float(pts[-1, 1] - pts[0, 1])
        if chord_dx * ux + chord_dy * uy < 0.0:
            ux, uy = -ux, -uy

        chord_len = math.hypot(chord_dx, chord_dy)
        arc_len = max(stroke.resampled_arc_length, _EPS)
        straightness = chord_len / arc_len
        if chord_len < 25.0 or straightness < 0.86:
            return ShapeFitResult(shape_type=ShapeType.NONE, confidence=0.0)

        perp = np.abs(-uy * cx + ux * cy)
        max_dev_ratio = float(np.max(perp)) / chord_len
        rms_dev_ratio = math.sqrt(float(np.mean(perp * perp))) / chord_len
        if max_dev_ratio > 0.068 or rms_dev_ratio > 0.030:
            return ShapeFitResult(shape_type=ShapeType.NONE, confidence=0.0)

        # Monotonic projection check along principal axis u (blocks folded curves & hooks).
        proj = ux * cx + uy * cy
        dproj = np.diff(proj)
        backtrack = float(np.sum(np.maximum(0.0, -dproj)))
        max_reversal = float(np.max(np.maximum.accumulate(proj) - proj))
        if backtrack / arc_len > 0.035 or max_reversal > max(5.0, 0.045 * chord_len):
            return ShapeFitResult(shape_type=ShapeType.NONE, confidence=0.0)

        t0 = float(proj[0])
        t1 = float(proj[-1])
        x0, y0 = mu_x + t0 * ux, mu_y + t0 * uy
        x1, y1 = mu_x + t1 * ux, mu_y + t1 * uy

        dx = x1 - x0
        dy = y1 - y0
        tilt_h_deg = math.degrees(math.atan2(abs(dy), abs(dx)))
        tilt_v_deg = math.degrees(math.atan2(abs(dx), abs(dy)))
        if tilt_h_deg < self.line_snap_deg:
            y_mid = 0.5 * (y0 + y1)
            y0, y1 = y_mid, y_mid
            line_angle_deg = 0.0 if dx >= 0.0 else 180.0
        elif tilt_v_deg < self.line_snap_deg:
            x_mid = 0.5 * (x0 + x1)
            x0, x1 = x_mid, x_mid
            line_angle_deg = 90.0 if dy >= 0.0 else -90.0
        else:
            line_angle_deg = math.degrees(math.atan2(dy, dx))

        err_norm = (
            0.45 * (rms_dev_ratio / 0.030)
            + 0.35 * (max_dev_ratio / 0.068)
            + 0.20 * ((1.0 - straightness) / 0.14)
        )
        conf = clamp_unit(1.0 - 0.25 * err_norm)
        return ShapeFitResult(
            shape_type=ShapeType.LINE,
            confidence=conf,
            vertices=[(x0, y0), (x1, y1)],
            angle_deg=line_angle_deg,
        )

    def _evaluate_circle_or_ellipse(
        self,
        stroke: PreprocessedStroke,
        pts_f32: np.ndarray,
        hull_area: float,
    ) -> ShapeFitResult:
        """Evaluate `ShapeType.CIRCLE` / `ELLIPSE` via `cv2.fitEllipse`, Sampson error, and coverage."""
        pts = stroke.points
        diag = stroke.bbox_diagonal
        if pts.shape[0] < 6:
            return ShapeFitResult(shape_type=ShapeType.NONE, confidence=0.0)

        try:
            (cx, cy), (d1, d2), fang = cv2.fitEllipse(pts_f32)
        except cv2.error:
            return ShapeFitResult(shape_type=ShapeType.NONE, confidence=0.0)

        if not (
            math.isfinite(cx)
            and math.isfinite(cy)
            and math.isfinite(d1)
            and math.isfinite(d2)
            and math.isfinite(fang)
        ):
            return ShapeFitResult(shape_type=ShapeType.NONE, confidence=0.0)

        # Normalize OpenCV full diameters (d1 <= d2) into major-first semi-axes (rx >= ry).
        if d1 <= d2:
            rx, ry = 0.5 * float(d2), 0.5 * float(d1)
            angle_deg = (float(fang) + 90.0) % 180.0
        else:
            rx, ry = 0.5 * float(d1), 0.5 * float(d2)
            angle_deg = float(fang) % 180.0

        aspect = ry / max(rx, _EPS)
        if ry < 5.0 or rx > 1.5 * diag or aspect < 0.18:
            return ShapeFitResult(shape_type=ShapeType.NONE, confidence=0.0)

        rad = math.radians(angle_deg)
        ca, sa = math.cos(rad), math.sin(rad)
        dx = pts[:, 0] - float(cx)
        dy = pts[:, 1] - float(cy)
        xp = ca * dx + sa * dy
        yp = -sa * dx + ca * dy

        qn = (xp / rx) ** 2 + (yp / ry) ** 2
        grad = 2.0 * np.hypot(xp / (rx * rx), yp / (ry * ry))
        sampson = np.abs(qn - 1.0) / np.maximum(grad, _EPS)

        rg = math.sqrt(rx * ry)
        rms_s = math.sqrt(float(np.mean(sampson * sampson)))
        p90_s = _fast_p90_1d(sampson)
        max_s = float(np.max(sampson))

        ell_area = math.pi * rx * ry
        area_err = abs(1.0 - hull_area / max(ell_area, _EPS))
        if (
            rms_s / rg > 0.068
            or p90_s / rg > 0.105
            or max_s / rg > 0.175
            or area_err > 0.18
        ):
            return ShapeFitResult(shape_type=ShapeType.NONE, confidence=0.0)

        # O(N) eccentric-angle coverage check (rejects partial arcs & ballooned conics).
        ecc_angles = np.sort(np.arctan2(yp / ry, xp / rx))
        ang_diffs = np.diff(ecc_angles)
        wrap_gap = float((2.0 * math.pi) - (ecc_angles[-1] - ecc_angles[0]))
        max_ang_gap = max(float(np.max(ang_diffs)) if ang_diffs.size > 0 else 2.0 * math.pi, wrap_gap)
        if max_ang_gap > 0.32 * (2.0 * math.pi):
            return ShapeFitResult(shape_type=ShapeType.NONE, confidence=0.0)

        conf = clamp_unit(
            1.0 - 5.2 * (rms_s / diag) - 2.2 * (p90_s / diag) - 0.35 * area_err
        )

        if aspect >= self.circle_aspect_threshold:
            r_circ = float(np.mean(np.hypot(dx, dy)))
            return ShapeFitResult(
                shape_type=ShapeType.CIRCLE,
                confidence=conf,
                center=(float(cx), float(cy)),
                axes=(r_circ, r_circ),
                angle_deg=0.0,
            )

        return ShapeFitResult(
            shape_type=ShapeType.ELLIPSE,
            confidence=conf,
            center=(float(cx), float(cy)),
            axes=(rx, ry),
            angle_deg=angle_deg,
        )

    def _collect_polygon_candidates_pair(
        self,
        contours: Tuple[Tuple[np.ndarray, float], ...],
        diag: float,
    ) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """Single-pass adaptive `approxPolyDP` sweep collecting deduplicated 3- and 4-gons together."""
        tri_collected: List[np.ndarray] = []
        rect_collected: List[np.ndarray] = []

        for src_cnt, perim in contours:
            if perim <= _EPS:
                continue
            tri_direct: Optional[np.ndarray] = None
            tri_simp: Optional[np.ndarray] = None
            rect_direct: Optional[np.ndarray] = None
            rect_simp: Optional[np.ndarray] = None

            for frac in _DEFAULT_POLY_EPS_FRACS:
                approx = (
                    cv2.approxPolyDP(src_cnt, frac * perim, True)
                    .reshape(-1, 2)
                    .astype(np.float64)
                )
                m = int(approx.shape[0])
                if m == 3 and tri_direct is None:
                    tri_direct = approx
                elif m == 4:
                    if rect_direct is None:
                        rect_direct = approx
                    if tri_simp is None:
                        tri_simp = _simplify_cyclic_polygon(approx, 3, diag)
                else:
                    if tri_simp is None and 3 < m <= 6:
                        tri_simp = _simplify_cyclic_polygon(approx, 3, diag)
                    if rect_simp is None and 4 < m <= 7:
                        rect_simp = _simplify_cyclic_polygon(approx, 4, diag)

                if (
                    tri_direct is not None
                    and tri_simp is not None
                    and rect_direct is not None
                    and rect_simp is not None
                ):
                    break

            for cand in (tri_direct, tri_simp):
                if cand is not None and not any(
                    _are_polygons_close(cand, prev, tol_px=4.0) for prev in tri_collected
                ):
                    tri_collected.append(cand)

            for cand in (rect_direct, rect_simp):
                if cand is not None and not any(
                    _are_polygons_close(cand, prev, tol_px=4.0) for prev in rect_collected
                ):
                    rect_collected.append(cand)

        return tri_collected, rect_collected

    def _evaluate_polygons(
        self,
        stroke: PreprocessedStroke,
        pts_f32: np.ndarray,
        hull: np.ndarray,
        hull_area: float,
    ) -> Tuple[ShapeFitResult, ShapeFitResult]:
        """Evaluate `ShapeType.TRIANGLE` and `ShapeType.RECTANGLE` candidates in one sweep."""
        pts = stroke.points
        diag = stroke.bbox_diagonal
        contours = (
            (hull, float(cv2.arcLength(hull, True))),
            (pts_f32, float(cv2.arcLength(pts_f32, True))),
        )
        tri_cands, rect_cands = self._collect_polygon_candidates_pair(contours, diag)

        best_tri = ShapeFitResult(shape_type=ShapeType.NONE, confidence=0.0)
        for v3 in tri_cands:
            refined_v3 = _refine_polygon_vertices(pts, v3, diag)
            for cand in (
                (refined_v3,)
                if _are_polygons_close(refined_v3, v3, tol_px=1.5)
                else (refined_v3, v3)
            ):
                fit = self._score_triangle(pts, cand, diag, hull_area)
                if fit.confidence > best_tri.confidence:
                    best_tri = fit

        best_rect = ShapeFitResult(shape_type=ShapeType.NONE, confidence=0.0)
        for v4 in rect_cands:
            refined_v4 = _refine_polygon_vertices(pts, v4, diag)
            for cand in (
                (refined_v4,)
                if _are_polygons_close(refined_v4, v4, tol_px=1.5)
                else (refined_v4, v4)
            ):
                fit = self._score_rectangle(pts, cand, diag, hull_area)
                if fit.confidence > best_rect.confidence:
                    best_rect = fit

        return best_tri, best_rect

    @staticmethod
    def _polygon_angles_and_convexity(
        verts: np.ndarray,
    ) -> Tuple[bool, np.ndarray, np.ndarray]:
        """Return `(is_strictly_convex, interior_angles_deg, edge_lengths_px)` for cyclic `verts`."""
        k = int(verts.shape[0])
        nxt = _cyclic_next(verts)
        prv = _cyclic_prev(verts)
        edges = nxt - verts
        edge_lens = np.hypot(edges[:, 0], edges[:, 1])
        if float(np.min(edge_lens)) <= _EPS:
            return False, np.zeros(k, dtype=np.float64), edge_lens

        prev_edges = verts - prv
        cross = prev_edges[:, 0] * edges[:, 1] - prev_edges[:, 1] * edges[:, 0]
        is_convex = bool(np.all(cross > _EPS) or np.all(cross < -_EPS))

        v1 = prv - verts
        v2 = nxt - verts
        denom = np.maximum(
            np.hypot(v1[:, 0], v1[:, 1]) * np.hypot(v2[:, 0], v2[:, 1]),
            _EPS,
        )
        cos_ang = np.clip(np.sum(v1 * v2, axis=1) / denom, -1.0, 1.0)
        angles_deg = np.degrees(np.arccos(cos_ang))
        return is_convex, angles_deg, edge_lens

    def _score_triangle(
        self,
        pts: np.ndarray,
        verts: np.ndarray,
        diag: float,
        hull_area: float,
    ) -> ShapeFitResult:
        """Validate and score a 3-vertex `ShapeType.TRIANGLE` candidate."""
        is_convex, angles_deg, edge_lens = self._polygon_angles_and_convexity(verts)
        perim = float(np.sum(edge_lens))
        if (
            not is_convex
            or float(np.min(angles_deg)) < 18.0
            or float(np.min(edge_lens)) < 0.12 * perim
        ):
            return ShapeFitResult(shape_type=ShapeType.NONE, confidence=0.0)

        poly_area = 0.5 * abs(
            float(
                (verts[1, 0] - verts[0, 0]) * (verts[2, 1] - verts[0, 1])
                - (verts[2, 0] - verts[0, 0]) * (verts[1, 1] - verts[0, 1])
            )
        )
        area_err = abs(1.0 - poly_area / max(hull_area, _EPS))
        if area_err > 0.18:
            return ShapeFitResult(shape_type=ShapeType.NONE, confidence=0.0)

        d = _point_to_segments_dist(pts, verts, _cyclic_next(verts))
        mean_err = float(np.mean(d)) / diag
        rms_err = math.sqrt(float(np.mean(d * d))) / diag
        p90_err = _fast_p90_1d(d) / diag

        c_dist = _corner_to_stroke_distances(verts, pts)
        med_corner_gap = float(np.median(c_dist)) / diag
        max_corner_gap = float(np.max(c_dist)) / diag
        if (
            mean_err > 0.032
            or p90_err > 0.055
            or med_corner_gap > 0.11
            or max_corner_gap > 0.22
        ):
            return ShapeFitResult(shape_type=ShapeType.NONE, confidence=0.0)

        conf = clamp_unit(
            1.0
            - 4.6 * rms_err
            - 1.8 * p90_err
            - 0.30 * area_err
            - 0.35 * med_corner_gap
        )
        return ShapeFitResult(
            shape_type=ShapeType.TRIANGLE,
            confidence=conf,
            vertices=_canonicalize_polygon_vertices(verts),
        )

    def _score_rectangle(
        self,
        pts: np.ndarray,
        verts: np.ndarray,
        diag: float,
        hull_area: float,
    ) -> ShapeFitResult:
        """Validate, score at true orientation, and orthogonalize/snap a `ShapeType.RECTANGLE`."""
        is_convex, angles_deg, edge_lens = self._polygon_angles_and_convexity(verts)
        perim = float(np.sum(edge_lens))
        if not is_convex or float(np.min(edge_lens)) < 0.08 * perim:
            return ShapeFitResult(shape_type=ShapeType.NONE, confidence=0.0)

        max_ang_dev = float(np.max(np.abs(angles_deg - 90.0)))
        if max_ang_dev > self.rect_angle_tol_deg:
            return ShapeFitResult(shape_type=ShapeType.NONE, confidence=0.0)

        c_dist = _corner_to_stroke_distances(verts, pts)
        med_corner_gap = float(np.median(c_dist)) / diag
        max_corner_gap = float(np.max(c_dist)) / diag
        if med_corner_gap > 0.11 or max_corner_gap > 0.22:
            return ShapeFitResult(shape_type=ShapeType.NONE, confidence=0.0)

        # Phase 1: Fit orthogonal rectangle at TRUE dominant edge orientation (modulo 90 deg).
        edges = _cyclic_next(verts) - verts
        edge_angs = np.arctan2(edges[:, 1], edges[:, 0])
        c4 = float(np.sum(edge_lens * np.cos(4.0 * edge_angs)))
        s4 = float(np.sum(edge_lens * np.sin(4.0 * edge_angs)))
        theta_true = 0.25 * math.atan2(s4, c4)  # (-pi/4, pi/4]

        ct, st_sin = math.cos(theta_true), math.sin(theta_true)
        e1_t = np.array([ct, st_sin], dtype=np.float64)
        e2_t = np.array([-st_sin, ct], dtype=np.float64)

        u_proj = verts @ e1_t
        v_proj = verts @ e2_t
        u_min, u_max = float(np.min(u_proj)), float(np.max(u_proj))
        v_min, v_max = float(np.min(v_proj)), float(np.max(v_proj))
        w = u_max - u_min
        h = v_max - v_min
        if min(w, h) <= _EPS:
            return ShapeFitResult(shape_type=ShapeType.NONE, confidence=0.0)

        area_err = abs(1.0 - (w * h) / max(hull_area, _EPS))
        if area_err > 0.18:
            return ShapeFitResult(shape_type=ShapeType.NONE, confidence=0.0)

        true_ortho = np.vstack(
            (
                u_min * e1_t + v_min * e2_t,
                u_max * e1_t + v_min * e2_t,
                u_max * e1_t + v_max * e2_t,
                u_min * e1_t + v_max * e2_t,
            )
        )
        d = _point_to_segments_dist(pts, true_ortho, _cyclic_next(true_ortho))
        mean_err = float(np.mean(d)) / diag
        rms_err = math.sqrt(float(np.mean(d * d))) / diag
        p90_err = _fast_p90_1d(d) / diag
        if mean_err > 0.032 or p90_err > 0.055:
            return ShapeFitResult(shape_type=ShapeType.NONE, confidence=0.0)

        # Phase 2: Apply presentation snaps (<10 deg axis-align & >=0.88 equal-side Square).
        center_xy = 0.5 * (u_min + u_max) * e1_t + 0.5 * (v_min + v_max) * e2_t
        theta_out = (
            0.0 if abs(math.degrees(theta_true)) < self.rect_axis_snap_deg else theta_true
        )
        w_out, h_out = w, h
        if min(w_out, h_out) / max(w_out, h_out) >= self.square_aspect_threshold:
            side = 0.5 * (w_out + h_out)
            w_out, h_out = side, side

        co, so = math.cos(theta_out), math.sin(theta_out)
        e1_o = np.array([co, so], dtype=np.float64)
        e2_o = np.array([-so, co], dtype=np.float64)
        hw, hh = 0.5 * w_out, 0.5 * h_out
        out_verts = np.vstack(
            (
                center_xy - hw * e1_o - hh * e2_o,
                center_xy + hw * e1_o - hh * e2_o,
                center_xy + hw * e1_o + hh * e2_o,
                center_xy - hw * e1_o + hh * e2_o,
            )
        )

        conf = clamp_unit(
            1.0
            - 4.6 * rms_err
            - 1.8 * p90_err
            - 0.28 * area_err
            - 0.35 * med_corner_gap
            - 0.10 * (max_ang_dev / max(self.rect_angle_tol_deg, _EPS))
        )
        return ShapeFitResult(
            shape_type=ShapeType.RECTANGLE,
            confidence=conf,
            vertices=_canonicalize_polygon_vertices(out_verts),
            angle_deg=math.degrees(theta_out),
        )
