"""
preprocessor.py - Pure-NumPy Stroke Preprocessor for GoodNotes Auto-Shape Recognition.

Normalizes noisy, unevenly sampled freehand air-drawn strokes into clean,
uniformly spaced geometric curves with accurate open/closed topology
classification prior to geometric primitive fitting (`src/shapes/recognizer.py`).

Design Guarantees
-----------------
- Pure NumPy + Python standard library only (zero OpenCV, SciPy, MediaPipe, or Pillow).
- Strictly side-effect-free: never mutates caller inputs and holds no per-stroke state.
- Executes well under 0.5 ms per stroke via fully vectorized NumPy operations.

Units
-----
- Coordinates, arc lengths, step lengths, radii, and bounding boxes: pixels (`px`)
- Closure ratios, straightness, step coefficient of variation: dimensionless
- Hold-to-Snap pause reference duration: seconds (`s`, ~0.55 s)
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from typing import Optional, Sequence, Tuple, Union

import numpy as np

PointLike = Union[Sequence[Tuple[float, float]], Sequence[Sequence[float]], np.ndarray]

_EPS: float = 1e-9
_VALID_SMOOTHING_METHODS = frozenset({"savgol", "moving_average", "gaussian", "none"})


class StrokeTopology(Enum):
    """Open vs. closed stroke topology for auto-shape candidate routing."""

    OPEN = "OPEN"      # Line candidate only
    CLOSED = "CLOSED"  # Circle / Ellipse / Triangle / Rectangle candidates


@dataclass(frozen=True)
class PreprocessedStroke:
    """Normalized, uniformly resampled representation of a freehand stroke.

    All spatial coordinates, lengths, distances, and step statistics are in
    screen pixels (`px`). Ratios and coefficients of variation are dimensionless.
    """

    is_valid: bool
    points: np.ndarray
    resampled_points: np.ndarray
    trimmed_points: np.ndarray
    is_closed: bool
    arc_length: float
    resampled_arc_length: float
    bbox: Tuple[float, float, float, float]
    bbox_diagonal: float
    centroid: Tuple[float, float]
    start_end_distance: float
    closure_ratio_diag: float
    closure_ratio_perimeter: float
    mean_step: float
    step_std: float
    raw_point_count: int
    distinct_point_count: int
    trimmed_tail_count: int
    rejection_reason: Optional[str] = None

    @property
    def topology(self) -> StrokeTopology:
        """Return `StrokeTopology.CLOSED` for closed loops, else `StrokeTopology.OPEN`."""
        return StrokeTopology.CLOSED if self.is_closed else StrokeTopology.OPEN

    @property
    def step_cv(self) -> float:
        """Coefficient of variation (`step_std / mean_step`) of point spacing (dimensionless)."""
        if self.mean_step <= 0.0:
            return 0.0
        return self.step_std / self.mean_step


def _build_smoothing_kernel(method: str, window: int) -> Optional[np.ndarray]:
    """Precompute a normalized 1D symmetric smoothing kernel (pure NumPy).

    Parameters
    ----------
    method : str
        One of `"savgol"`, `"moving_average"`, `"gaussian"`, or `"none"`.
    window : int
        Odd kernel width (`>= 1`). Values `<= 1` or `method == "none"` disable smoothing.

    Returns
    -------
    Optional[np.ndarray]
        1D `float64` kernel summing to 1.0, or `None` if smoothing is disabled.
    """
    if method not in _VALID_SMOOTHING_METHODS:
        raise ValueError(
            f"Unsupported smoothing_method {method!r}; expected one of "
            f"{sorted(_VALID_SMOOTHING_METHODS)}."
        )
    if method == "none" or window <= 1:
        return None
    if window % 2 == 0:
        raise ValueError(f"smoothing_window must be an odd integer >= 1, got {window}.")

    if method == "moving_average":
        return np.full(window, 1.0 / float(window), dtype=np.float64)

    if method == "gaussian":
        coeffs = np.array([1.0], dtype=np.float64)
        step = np.array([1.0, 1.0], dtype=np.float64)
        for _ in range(window - 1):
            coeffs = np.convolve(coeffs, step)
        return coeffs / float(coeffs.sum())

    # method == "savgol"
    if window == 3:
        # Degree-1 Savitzky-Golay on 3 points equals a 3-point uniform average;
        # degree-2 on 3 points would be the identity [0, 1, 0].
        return np.array([1.0, 1.0, 1.0], dtype=np.float64) / 3.0
    if window == 5:
        # Exact closed-form quadratic/cubic Savitzky-Golay kernel on [-2, -1, 0, 1, 2].
        return np.array([-3.0, 12.0, 17.0, 12.0, -3.0], dtype=np.float64) / 35.0

    # General odd window >= 7: degree-2 least-squares polynomial projection at x = 0.
    half = window // 2
    offsets = np.arange(-half, half + 1, dtype=np.float64)
    vandermonde = np.column_stack((np.ones_like(offsets), offsets, offsets * offsets))
    pinv = np.linalg.pinv(vandermonde)
    kernel = pinv[0].astype(np.float64)
    return kernel / float(kernel.sum())


def _segment_lengths(pts: np.ndarray) -> np.ndarray:
    """Return 1D array of consecutive Euclidean segment lengths in pixels (`px`)."""
    return np.hypot(pts[1:, 0] - pts[:-1, 0], pts[1:, 1] - pts[:-1, 1])


def _fast_median_1d(arr: np.ndarray) -> float:
    """Fast pure-NumPy median for a 1D finite float64 array (avoids `np.median` dispatch overhead)."""
    n = int(arr.shape[0])
    if n == 0:
        return 0.0
    if n == 1:
        return float(arr[0])
    sorted_arr = np.sort(arr)
    mid = n >> 1
    if n & 1:
        return float(sorted_arr[mid])
    return 0.5 * (float(sorted_arr[mid - 1]) + float(sorted_arr[mid]))


def _fast_mean_xy(pts: np.ndarray) -> Tuple[float, float]:
    """Return `(mean_x, mean_y)` of a non-empty `(N, 2)` float64 array without wrapper overhead."""
    inv_n = 1.0 / float(pts.shape[0])
    return float(pts[:, 0].sum()) * inv_n, float(pts[:, 1].sum()) * inv_n


def _step_stats(segs: np.ndarray) -> Tuple[float, float, float]:
    """Return `(total_length, mean_step, step_std)` in pixels (`px`) for non-empty segment lengths."""
    n = int(segs.shape[0])
    total = float(segs.sum())
    mean = total / float(n)
    diff = segs - mean
    variance = float((diff * diff).sum()) / float(n)
    return total, mean, math.sqrt(variance) if variance > 0.0 else 0.0


def _count_distinct_points(pts: np.ndarray, quantization_px: float) -> int:
    """Count spatially distinct 2D points quantized to `quantization_px` (px).

    Uses a collision-free packed int64 sort for typical screen coordinates
    (`|coord| < 1e6 px`) and falls back to exact lexicographic sorting for
    arbitrarily large coordinates.
    """
    n = int(pts.shape[0])
    if n <= 1:
        return n

    inv_q = 1.0 / quantization_px
    max_abs = max(abs(float(pts.min())), abs(float(pts.max())))
    if max_abs * inv_q < 2_000_000_000.0:
        qx = np.rint(pts[:, 0] * inv_q).astype(np.int64)
        qy = np.rint(pts[:, 1] * inv_q).astype(np.int64)
        packed = (qx << np.int64(32)) | (qy & np.int64(0xFFFFFFFF))
        packed.sort()
        return int(1 + np.count_nonzero(packed[1:] != packed[:-1]))

    qx = np.rint(pts[:, 0] * inv_q)
    qy = np.rint(pts[:, 1] * inv_q)
    order = np.lexsort((qy, qx))
    sx = qx[order]
    sy = qy[order]
    changed = (sx[1:] != sx[:-1]) | (sy[1:] != sy[:-1])
    return int(1 + np.count_nonzero(changed))


def _has_min_distinct_points(
    pts: np.ndarray,
    quantization_px: float,
    min_count: int,
) -> bool:
    """Fast O(1) early-exit check for at least `min_count` spatially distinct points."""
    n = int(pts.shape[0])
    if n < min_count:
        return False
    if min_count <= 1:
        return n >= 1

    inv_q = 1.0 / quantization_px
    seen: set[Tuple[int, int]] = set()
    xs = pts[:, 0]
    ys = pts[:, 1]
    for i in range(n):
        seen.add((int(round(float(xs[i]) * inv_q)), int(round(float(ys[i]) * inv_q))))
        if len(seen) >= min_count:
            return True
    return False


def _find_tail_cut(dists: np.ndarray, r_hold: float) -> int:
    """Return the start index of the contiguous tail suffix within `r_hold` (px).

    Tolerates isolated single-frame jitter excursions up to `1.5 * r_hold` while
    immediately stopping at genuine departure (either a point beyond `1.5 * r_hold`
    or two consecutive points beyond `r_hold`).
    """
    hard_out = dists > (1.5 * r_hold)
    soft_out = dists > r_hold
    consec_out = np.empty_like(soft_out)
    consec_out[0] = soft_out[0]
    consec_out[1:] = soft_out[1:] & soft_out[:-1]
    outside = np.flatnonzero(hard_out | consec_out)
    return int(outside[-1]) + 1 if outside.size > 0 else 0


def _compute_bbox(pts: np.ndarray) -> Tuple[Tuple[float, float, float, float], float]:
    """Return `((x_min, y_min, x_max, y_max), diagonal_px)` for a non-empty `(N, 2)` array."""
    xs = pts[:, 0]
    ys = pts[:, 1]
    x_min = float(xs.min())
    y_min = float(ys.min())
    x_max = float(xs.max())
    y_max = float(ys.max())
    diag = math.hypot(x_max - x_min, y_max - y_min)
    return (x_min, y_min, x_max, y_max), diag


class StrokePreprocessor:
    """Pure-NumPy, side-effect-free stroke normalization pipeline for Auto-Shape.

    Transforms raw hand-tracked `(x, y)` stroke samples into uniformly spaced,
    lightly smoothed curves with reliable open/closed topology classification.

    Parameters
    ----------
    num_points : int, default=64
        Number of uniformly spaced samples in the output curve (`>= 5`).
    min_arc_length_px : float, default=30.0
        Minimum total stroke arc length in pixels required to accept a stroke.
    min_distinct_points : int, default=5
        Minimum number of spatially distinct points required before and after tail trim.
    min_bbox_diagonal_px : float, default=10.0
        Minimum bounding-box diagonal in pixels to reject stationary jitter clouds.
    duplicate_tol_px : float, default=1e-6
        Distance threshold (px) below which consecutive points are treated as duplicates.
    distinct_quantization_px : float, default=1e-3
        Spatial grid quantization (px) used when counting spatially distinct points.
    min_tail_radius_px : float, default=8.0
        Minimum spatial radius (px) for detecting stationary Hold-to-Snap tail clusters.
    max_tail_radius_px : float, default=18.0
        Maximum spatial radius (px) for detecting stationary Hold-to-Snap tail clusters.
    tail_radius_ratio : float, default=0.045
        Adaptive tail cluster radius as a fraction of bounding-box diagonal.
    tail_max_diag_fraction : float, default=0.30
        Safety upper bound on tail cluster radius as a fraction of bounding-box diagonal
        (`< 0.35`), guaranteeing tail trimming can never swallow a valid small closed loop.
    min_tail_points : int, default=3
        Minimum number of clustered tail points required to activate spatial tail trimming.
    tail_straightness_threshold : float, default=0.60
        Upper bound on `net_displacement / tail_arc_length` for jitter/oscillation tail
        detection (strictly below `1/sqrt(2) ≈ 0.707` so clean 90-degree corners are safe).
    tail_step_ratio_threshold : float, default=0.35
        Upper bound on `median_tail_step / median_body_step` for slow-drift stall detection.
    tail_micro_step_px : float, default=0.8
        Absolute step length (px) below which dense tail samples are treated as stalled.
    smoothing_method : str, default="savgol"
        Gentle smoothing filter: `"savgol"` (Savitzky-Golay, zero circle shrinkage and
        minimal corner rounding), `"gaussian"` (binomial weighted average),
        `"moving_average"` (uniform average), or `"none"`.
    smoothing_window : int, default=5
        Odd smoothing kernel width (recommended 3 or 5).
    closure_diag_threshold : float, default=0.22
        Maximum `start_end_distance / bbox_diagonal` ratio classified as closed
        (comfortably accepts imperfect closed loops with gaps up to ~15–20% of diagonal).
    closure_perimeter_threshold : float, default=0.15
        Maximum `start_end_distance / arc_length` ratio classified as closed.
    min_closed_area_diag_ratio : float, default=0.035
        Minimum `|signed_enclosed_area| / bbox_diagonal**2` ratio required to classify a
        stroke as closed, preventing flat out-and-back folded lines or symmetric figure-8s
        from being misclassified as closed loops.
    max_spacing_refinement_iters : int, default=4
        Maximum number of adaptive arc-length re-equalization passes triggered only when
        severe noise hairpins push initial spacing CV above `spacing_refinement_cv`.
    spacing_refinement_cv : float, default=0.025
        Target spacing coefficient of variation (`step_std / mean_step`) that terminates
        adaptive spacing refinement early (zero overhead on clean curves).
    """

    def __init__(
        self,
        num_points: int = 64,
        min_arc_length_px: float = 30.0,
        min_distinct_points: int = 5,
        min_bbox_diagonal_px: float = 10.0,
        duplicate_tol_px: float = 1e-6,
        distinct_quantization_px: float = 1e-3,
        min_tail_radius_px: float = 8.0,
        max_tail_radius_px: float = 18.0,
        tail_radius_ratio: float = 0.045,
        tail_max_diag_fraction: float = 0.30,
        min_tail_points: int = 3,
        tail_straightness_threshold: float = 0.60,
        tail_step_ratio_threshold: float = 0.35,
        tail_micro_step_px: float = 0.8,
        smoothing_method: str = "savgol",
        smoothing_window: int = 5,
        closure_diag_threshold: float = 0.22,
        closure_perimeter_threshold: float = 0.15,
        min_closed_area_diag_ratio: float = 0.035,
        max_spacing_refinement_iters: int = 4,
        spacing_refinement_cv: float = 0.025,
    ) -> None:
        if num_points < 5:
            raise ValueError(f"num_points must be >= 5, got {num_points}.")
        if min_arc_length_px <= 0.0:
            raise ValueError(f"min_arc_length_px must be > 0, got {min_arc_length_px}.")
        if min_distinct_points < 2:
            raise ValueError(f"min_distinct_points must be >= 2, got {min_distinct_points}.")
        if min_bbox_diagonal_px < 0.0:
            raise ValueError(f"min_bbox_diagonal_px must be >= 0, got {min_bbox_diagonal_px}.")
        if duplicate_tol_px < 0.0:
            raise ValueError(f"duplicate_tol_px must be >= 0, got {duplicate_tol_px}.")
        if distinct_quantization_px <= 0.0:
            raise ValueError(
                f"distinct_quantization_px must be > 0, got {distinct_quantization_px}."
            )
        if min_tail_radius_px < 0.0 or max_tail_radius_px < min_tail_radius_px:
            raise ValueError(
                "Expected 0 <= min_tail_radius_px <= max_tail_radius_px, got "
                f"({min_tail_radius_px}, {max_tail_radius_px})."
            )
        if not (0.0 < tail_max_diag_fraction < 0.35):
            raise ValueError(
                f"tail_max_diag_fraction must be in (0, 0.35), got {tail_max_diag_fraction}."
            )
        if min_tail_points < 2:
            raise ValueError(f"min_tail_points must be >= 2, got {min_tail_points}.")
        if not (0.0 < closure_diag_threshold <= 1.0):
            raise ValueError(
                f"closure_diag_threshold must be in (0, 1], got {closure_diag_threshold}."
            )
        if not (0.0 < closure_perimeter_threshold <= 1.0):
            raise ValueError(
                "closure_perimeter_threshold must be in (0, 1], got "
                f"{closure_perimeter_threshold}."
            )
        if not (0.0 <= min_closed_area_diag_ratio < 0.25):
            raise ValueError(
                "min_closed_area_diag_ratio must be in [0, 0.25), got "
                f"{min_closed_area_diag_ratio}."
            )
        if max_spacing_refinement_iters < 0:
            raise ValueError(
                f"max_spacing_refinement_iters must be >= 0, got {max_spacing_refinement_iters}."
            )
        if spacing_refinement_cv <= 0.0:
            raise ValueError(
                f"spacing_refinement_cv must be > 0, got {spacing_refinement_cv}."
            )

        kernel = _build_smoothing_kernel(smoothing_method, smoothing_window)
        if kernel is not None and num_points <= smoothing_window:
            raise ValueError(
                f"num_points ({num_points}) must exceed smoothing_window ({smoothing_window})."
            )

        self.num_points: int = int(num_points)
        self.min_arc_length_px: float = float(min_arc_length_px)
        self.min_distinct_points: int = int(min_distinct_points)
        self.min_bbox_diagonal_px: float = float(min_bbox_diagonal_px)
        self.duplicate_tol_px: float = float(duplicate_tol_px)
        self.distinct_quantization_px: float = float(distinct_quantization_px)
        self.min_tail_radius_px: float = float(min_tail_radius_px)
        self.max_tail_radius_px: float = float(max_tail_radius_px)
        self.tail_radius_ratio: float = float(tail_radius_ratio)
        self.tail_max_diag_fraction: float = float(tail_max_diag_fraction)
        self.min_tail_points: int = int(min_tail_points)
        self.tail_straightness_threshold: float = float(tail_straightness_threshold)
        self.tail_step_ratio_threshold: float = float(tail_step_ratio_threshold)
        self.tail_micro_step_px: float = float(tail_micro_step_px)
        self.smoothing_method: str = str(smoothing_method)
        self.smoothing_window: int = int(smoothing_window)
        self.closure_diag_threshold: float = float(closure_diag_threshold)
        self.closure_perimeter_threshold: float = float(closure_perimeter_threshold)
        self.min_closed_area_diag_ratio: float = float(min_closed_area_diag_ratio)
        self.max_spacing_refinement_iters: int = int(max_spacing_refinement_iters)
        self.spacing_refinement_cv: float = float(spacing_refinement_cv)
        self._smoothing_kernel: Optional[np.ndarray] = kernel
        self._unit_grid: np.ndarray = np.linspace(0.0, 1.0, self.num_points, dtype=np.float64)

    def __call__(self, points: PointLike) -> PreprocessedStroke:
        """Alias for :meth:`preprocess`."""
        return self.preprocess(points)

    def preprocess(self, points: PointLike) -> PreprocessedStroke:
        """Run the full stroke preprocessing pipeline without mutating input.

        Parameters
        ----------
        points : Sequence[Tuple[float, float]] | np.ndarray
            Raw 2D stroke samples `(x, y)` in screen pixels (`px`).

        Returns
        -------
        PreprocessedStroke
            Normalized curve, topology classification, and geometric diagnostics.
            When a stroke fails validation (`is_valid == False`), `points` and
            `resampled_points` have shape `(0, 2)` and `rejection_reason` explains why.
        """
        raw = self._coerce_points(points)
        raw_count = int(raw.shape[0])

        if raw_count < self.min_distinct_points:
            return self._invalid_result(
                raw_point_count=raw_count,
                distinct_point_count=_count_distinct_points(raw, self.distinct_quantization_px),
                trimmed_points=raw,
                trimmed_tail_count=0,
                reason="too_few_points",
            )

        distinct_raw = _count_distinct_points(raw, self.distinct_quantization_px)
        if distinct_raw < self.min_distinct_points:
            return self._invalid_result(
                raw_point_count=raw_count,
                distinct_point_count=distinct_raw,
                trimmed_points=raw,
                trimmed_tail_count=0,
                reason="too_few_distinct_points",
            )

        # Stage 1: Strip stationary Hold-to-Snap tail points & consecutive duplicates.
        trimmed, trimmed_tail_count = self._trim_tail_hold_array(raw)

        # Stage 2: Post-trim degenerate / short-stroke filter.
        if trimmed.shape[0] < self.min_distinct_points:
            return self._invalid_result(
                raw_point_count=raw_count,
                distinct_point_count=distinct_raw,
                trimmed_points=trimmed,
                trimmed_tail_count=trimmed_tail_count,
                reason="too_few_distinct_points",
            )

        if trimmed_tail_count > 0:
            if not _has_min_distinct_points(
                trimmed,
                self.distinct_quantization_px,
                self.min_distinct_points,
            ):
                return self._invalid_result(
                    raw_point_count=raw_count,
                    distinct_point_count=distinct_raw,
                    trimmed_points=trimmed,
                    trimmed_tail_count=trimmed_tail_count,
                    reason="too_few_distinct_points",
                )

        trimmed_segs = _segment_lengths(trimmed)
        arc_length = float(trimmed_segs.sum())
        bbox, bbox_diag = _compute_bbox(trimmed)

        if arc_length < self.min_arc_length_px:
            return self._invalid_result(
                raw_point_count=raw_count,
                distinct_point_count=distinct_raw,
                trimmed_points=trimmed,
                trimmed_tail_count=trimmed_tail_count,
                reason="stroke_too_short",
                arc_length=arc_length,
                bbox=bbox,
                bbox_diagonal=bbox_diag,
            )

        if bbox_diag < self.min_bbox_diagonal_px:
            return self._invalid_result(
                raw_point_count=raw_count,
                distinct_point_count=distinct_raw,
                trimmed_points=trimmed,
                trimmed_tail_count=trimmed_tail_count,
                reason="degenerate_bbox",
                arc_length=arc_length,
                bbox=bbox,
                bbox_diagonal=bbox_diag,
            )

        # Stage 3: Open vs. Closed topology classification on trimmed curve.
        is_closed, start_end_dist, ratio_diag, ratio_perim = self._detect_closure_array(
            trimmed,
            arc_length=arc_length,
            bbox_diagonal=bbox_diag,
        )

        # Stage 4: Uniform arc-length resample (establishes equal spacing for smoothing).
        resampled = self._resample_array(trimmed, self.num_points, seg_lengths=trimmed_segs)

        # Stage 5: Gentle geometry smoothing + Stage 6: Arc-length re-equalization.
        if self._smoothing_kernel is not None:
            smoothed = self._smooth_array(
                resampled,
                is_closed=is_closed,
                start_end_distance=start_end_dist,
            )
            final_points = self._resample_array(smoothed, self.num_points)
        else:
            final_points = resampled.copy()

        final_segs = _segment_lengths(final_points)
        resampled_arc_length, mean_step, step_std = _step_stats(final_segs)

        # Adaptive re-equalization: runs 0 extra iterations on clean strokes; heals
        # chord-shortening across severe noise hairpins so spacing CV stays tight (< 5%).
        for _ in range(self.max_spacing_refinement_iters):
            if mean_step <= _EPS or (step_std / mean_step) <= self.spacing_refinement_cv:
                break
            final_points = self._resample_array(
                final_points,
                self.num_points,
                seg_lengths=final_segs,
            )
            final_segs = _segment_lengths(final_points)
            resampled_arc_length, mean_step, step_std = _step_stats(final_segs)

        final_bbox, final_diag = _compute_bbox(final_points)
        end_gap_final = math.hypot(
            float(final_points[-1, 0] - final_points[0, 0]),
            float(final_points[-1, 1] - final_points[0, 1]),
        )
        # Exclude the coincident closing vertex from centroid on tightly closed loops
        # so the start/end seam does not bias the geometric center.
        if is_closed and end_gap_final <= 0.5 * mean_step and final_points.shape[0] > 1:
            centroid = _fast_mean_xy(final_points[:-1])
        else:
            centroid = _fast_mean_xy(final_points)

        return PreprocessedStroke(
            is_valid=True,
            points=final_points,
            resampled_points=resampled,
            trimmed_points=trimmed,
            is_closed=is_closed,
            arc_length=arc_length,
            resampled_arc_length=resampled_arc_length,
            bbox=final_bbox,
            bbox_diagonal=final_diag,
            centroid=centroid,
            start_end_distance=start_end_dist,
            closure_ratio_diag=ratio_diag,
            closure_ratio_perimeter=ratio_perim,
            mean_step=mean_step,
            step_std=step_std,
            raw_point_count=raw_count,
            distinct_point_count=distinct_raw,
            trimmed_tail_count=trimmed_tail_count,
            rejection_reason=None,
        )

    def trim_tail_hold(self, points: PointLike) -> Tuple[np.ndarray, int]:
        """Strip clustered stationary points at the tail of a stroke (pure, no mutation).

        Removes exact trailing duplicates as well as clustered jitter/slow-drift points
        accumulated during the ~0.55 s Hold-to-Snap pause, replacing a detected stationary
        cluster with a single clean endpoint centroid so PCA and ellipse fits are unskewed.
        Clean strokes moving steadily at normal drawing speed are left untouched.

        Parameters
        ----------
        points : Sequence[Tuple[float, float]] | np.ndarray
            Input 2D stroke points in pixels (`px`).

        Returns
        -------
        Tuple[np.ndarray, int]
            `(trimmed_points, trimmed_tail_count)` where `trimmed_points` is a fresh
            `(K, 2)` `float64` array and `trimmed_tail_count` is the count of stationary
            tail samples stripped.
        """
        pts = self._coerce_points(points)
        return self._trim_tail_hold_array(pts)

    def _trim_tail_hold_array(self, pts: np.ndarray) -> Tuple[np.ndarray, int]:
        """Internal vectorized tail-hold trimmer operating on a sanitized `(N, 2)` array."""
        n_raw = int(pts.shape[0])
        if n_raw <= 1:
            return pts.copy(), 0

        # 1. Strip exact / sub-tolerance trailing duplicates first.
        raw_steps = _segment_lengths(pts)
        nonzero_raw = np.flatnonzero(raw_steps > self.duplicate_tol_px)
        if nonzero_raw.size == 0:
            return pts[:1].copy(), n_raw - 1

        last_moving_end = int(nonzero_raw[-1]) + 1
        exact_tail_dups = (n_raw - 1) - last_moving_end
        working = pts[: last_moving_end + 1]

        # 2. Collapse any interior consecutive duplicates while tracking raw indices.
        if working.shape[0] > 1:
            work_steps = raw_steps[:last_moving_end]
            step_mask = work_steps > self.duplicate_tol_px
            if bool(step_mask.all()):
                dedup = working
                dedup_steps = work_steps
                raw_indices: Optional[np.ndarray] = None
            else:
                keep_mask = np.empty(working.shape[0], dtype=bool)
                keep_mask[0] = True
                keep_mask[1:] = step_mask
                raw_indices = np.flatnonzero(keep_mask)
                dedup = working[keep_mask]
                dedup_steps = _segment_lengths(dedup)
        else:
            return working.copy(), exact_tail_dups

        m = int(dedup.shape[0])
        if m < self.min_tail_points:
            return dedup.copy(), exact_tail_dups

        _, diag = _compute_bbox(dedup)
        if diag <= _EPS:
            return dedup[:1].copy(), n_raw - 1

        # Adaptive spatial hold radius bounded strictly below 0.35 * diag so a valid
        # small closed loop can never be swallowed by the tail ball.
        r_hold = min(
            self.max_tail_radius_px,
            max(self.min_tail_radius_px, self.tail_radius_ratio * diag),
            self.tail_max_diag_fraction * diag,
        )

        # Robust initial tail anchor: median of last up-to-5 points when they fall
        # within a single hold ball of radius r_hold. Also guards against a 1-3 frame
        # pinch-release flick at the very end after a sustained stationary hold.
        flick_drop = 0
        max_flick = min(3, max(0, m - (self.min_tail_points + 3)))
        cut_outer = m
        tail_len = 0

        for cand_drop in range(max_flick + 1):
            m_cand = m - cand_drop
            cand = dedup[:m_cand]
            cand_steps = dedup_steps[: m_cand - 1]
            k0 = min(5, m_cand)
            tail_probe = cand[-k0:]
            px = _fast_median_1d(tail_probe[:, 0])
            py = _fast_median_1d(tail_probe[:, 1])
            probe_dists = np.hypot(tail_probe[:, 0] - px, tail_probe[:, 1] - py)
            probe_compact = float(probe_dists.max()) <= r_hold
            if probe_compact:
                ax, ay = px, py
            elif cand_drop == 0:
                ax, ay = float(cand[-1, 0]), float(cand[-1, 1])
            else:
                continue

            dists = np.hypot(cand[:, 0] - ax, cand[:, 1] - ay)
            c_cut = _find_tail_cut(dists, r_hold)
            c_len = m_cand - c_cut

            # Refine anchor once using the back half of the candidate suffix to reduce outlier bias.
            if c_len >= self.min_tail_points:
                ax_ref, ay_ref = _fast_mean_xy(cand[c_cut + c_len // 2 :])
                dists_ref = np.hypot(cand[:, 0] - ax_ref, cand[:, 1] - ay_ref)
                c_cut = _find_tail_cut(dists_ref, r_hold)
                c_len = m_cand - c_cut

            min_req = self.min_tail_points if cand_drop == 0 else max(6, self.min_tail_points + 3)
            if c_len < min_req:
                if cand_drop == 0 and probe_compact:
                    break
                continue

            # Evaluate stagnation signatures on the candidate tail suffix.
            tail_pts = cand[c_cut:]
            tail_steps = cand_steps[c_cut:]
            tail_arc = float(tail_steps.sum())
            tail_disp = math.hypot(
                float(tail_pts[-1, 0] - tail_pts[0, 0]),
                float(tail_pts[-1, 1] - tail_pts[0, 1]),
            )
            straightness = tail_disp / tail_arc if tail_arc > _EPS else 0.0

            body_steps = cand_steps[:c_cut]
            median_body_step = (
                _fast_median_1d(body_steps)
                if body_steps.size > 0
                else _fast_median_1d(cand_steps)
            )
            median_tail_step = _fast_median_1d(tail_steps)

            is_jitter_cluster = straightness < self.tail_straightness_threshold
            is_slow_drift = (
                c_len >= 4
                and median_body_step > _EPS
                and median_tail_step < self.tail_step_ratio_threshold * median_body_step
            )
            has_decelerated = (
                body_steps.size == 0
                or (median_body_step > _EPS and median_tail_step < 0.65 * median_body_step)
            )
            is_micro_stall = (
                c_len >= 4
                and median_tail_step < self.tail_micro_step_px
                and (straightness < 0.80 or has_decelerated)
            )

            if is_jitter_cluster or is_slow_drift or is_micro_stall:
                flick_drop = cand_drop
                cut_outer = c_cut
                tail_len = c_len
                break
            if cand_drop == 0 and probe_compact:
                break
        else:
            return dedup.copy(), exact_tail_dups

        if tail_len < self.min_tail_points:
            return dedup.copy(), exact_tail_dups

        m_active = m - flick_drop
        active_dedup = dedup[:m_active]
        active_steps = dedup_steps[: m_active - 1]
        body_steps = active_steps[:cut_outer]
        median_body_step = (
            _fast_median_1d(body_steps)
            if body_steps.size > 0
            else _fast_median_1d(active_steps)
        )

        # Refine the exact start of the stationary hold by skipping any leading body points
        # that are still approaching the hold core monotonically at normal drawing speed.
        core_start = min(m_active - self.min_tail_points, cut_outer + tail_len // 2)
        cx_hold, cy_hold = _fast_mean_xy(active_dedup[core_start:])
        core_dists = np.hypot(
            active_dedup[core_start:, 0] - cx_hold,
            active_dedup[core_start:, 1] - cy_hold,
        )
        r_core = min(r_hold, max(2.0, float(core_dists.max()) * 1.15))

        d_to_core = np.hypot(
            active_dedup[cut_outer:, 0] - cx_hold,
            active_dedup[cut_outer:, 1] - cy_hold,
        )
        slow_step_limit = max(
            self.tail_micro_step_px,
            self.tail_step_ratio_threshold * median_body_step,
        )

        cut_refined = cut_outer
        while cut_refined < core_start:
            rel = cut_refined - cut_outer
            approaching = (
                float(d_to_core[rel]) > r_core
                and float(active_steps[cut_refined]) >= slow_step_limit
                and float(d_to_core[rel + 1]) < float(d_to_core[rel])
            )
            if not approaching:
                break
            cut_refined += 1

        # Replace the stationary cluster with a single representative endpoint centroid.
        ccx, ccy = _fast_mean_xy(active_dedup[cut_refined:])
        prefix = active_dedup[:cut_refined]

        if prefix.shape[0] > 0:
            gap_to_center = math.hypot(
                ccx - float(prefix[-1, 0]),
                ccy - float(prefix[-1, 1]),
            )
            if gap_to_center <= self.duplicate_tol_px:
                trimmed = prefix.copy()
            else:
                trimmed = np.empty((prefix.shape[0] + 1, 2), dtype=np.float64)
                trimmed[:-1] = prefix
                trimmed[-1, 0] = ccx
                trimmed[-1, 1] = ccy
        else:
            trimmed = np.array([[ccx, ccy]], dtype=np.float64)

        # Count raw stationary tail points removed (excluding the single retained endpoint).
        if raw_indices is None:
            cluster_raw_span = (m - 1) - cut_refined
        else:
            cluster_raw_span = int(raw_indices[-1] - raw_indices[cut_refined])
        trimmed_tail_count = exact_tail_dups + max(0, cluster_raw_span)
        return trimmed, trimmed_tail_count

    def resample_arc_length(
        self,
        points: PointLike,
        num_points: Optional[int] = None,
    ) -> np.ndarray:
        """Resample a 2D polyline at exact equal arc-length intervals (pure NumPy).

        Parameters
        ----------
        points : Sequence[Tuple[float, float]] | np.ndarray
            Input 2D polyline coordinates in pixels (`px`), length >= 2.
        num_points : Optional[int], default=None
            Number of output samples (`>= 2`). Defaults to `self.num_points`.

        Returns
        -------
        np.ndarray
            Fresh `(N, 2)` `float64` array sampled uniformly along cumulative arc length.
        """
        n_out = self.num_points if num_points is None else int(num_points)
        if n_out < 2:
            raise ValueError(f"num_points must be >= 2, got {n_out}.")

        pts = self._coerce_points(points)
        if pts.shape[0] < 2:
            raise ValueError(f"At least 2 points are required for resampling, got {pts.shape[0]}.")
        return self._resample_array(pts, n_out)

    def _resample_array(
        self,
        pts: np.ndarray,
        n_out: int,
        *,
        seg_lengths: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Internal arc-length resampler operating on a sanitized `(M, 2)` float64 array."""
        segs = _segment_lengths(pts) if seg_lengths is None else seg_lengths

        # Drop zero-length segments so cumulative arc length is strictly increasing.
        pos_mask = segs > _EPS
        if bool(pos_mask.all()):
            clean_pts = pts
            clean_segs = segs
        else:
            keep = np.empty(pts.shape[0], dtype=bool)
            keep[0] = True
            keep[1:] = pos_mask
            clean_pts = pts[keep]
            clean_segs = segs[pos_mask]
            if clean_pts.shape[0] < 2 or clean_segs.size == 0:
                return np.repeat(pts[:1], n_out, axis=0)

        cum_arc = np.empty(clean_pts.shape[0], dtype=np.float64)
        cum_arc[0] = 0.0
        np.cumsum(clean_segs, out=cum_arc[1:])
        total_length = float(cum_arc[-1])

        if n_out == self.num_points:
            target_s = self._unit_grid * total_length
        else:
            target_s = np.linspace(0.0, total_length, n_out, dtype=np.float64)

        out = np.empty((n_out, 2), dtype=np.float64)
        out[:, 0] = np.interp(target_s, cum_arc, clean_pts[:, 0])
        out[:, 1] = np.interp(target_s, cum_arc, clean_pts[:, 1])
        return out

    def smooth_points(
        self,
        points: PointLike,
        *,
        is_closed: bool = False,
        start_end_distance: Optional[float] = None,
    ) -> np.ndarray:
        """Apply gentle 1D geometry smoothing while preserving endpoints and corners.

        Uses periodic wrap-around smoothing for tightly closed loops (eliminating
        start/end seam kinks symmetrically) and odd-reflection boundary padding for
        open strokes or gapped closed loops (exact on straight lines with pinned endpoints).

        Parameters
        ----------
        points : Sequence[Tuple[float, float]] | np.ndarray
            Uniformly spaced 2D curve coordinates in pixels (`px`).
        is_closed : bool, default=False
            Whether the stroke has been classified as closed.
        start_end_distance : Optional[float], default=None
            Euclidean start-to-end distance in pixels (`px`). Computed automatically if omitted.

        Returns
        -------
        np.ndarray
            Fresh `(N, 2)` `float64` smoothed coordinates in pixels (`px`).
        """
        pts = self._coerce_points(points)
        return self._smooth_array(
            pts,
            is_closed=is_closed,
            start_end_distance=start_end_distance,
        )

    def _smooth_array(
        self,
        pts: np.ndarray,
        *,
        is_closed: bool = False,
        start_end_distance: Optional[float] = None,
    ) -> np.ndarray:
        """Internal 1D symmetric smoother operating on a sanitized `(N, 2)` float64 array."""
        kernel = self._smoothing_kernel
        n = int(pts.shape[0])
        if kernel is None or n <= 2:
            return pts.copy()

        w = int(kernel.shape[0])
        half = w // 2
        if n <= half + 1:
            return pts.copy()

        # Decide whether start & end coincide tightly enough for seamless periodic wrapping.
        use_periodic = False
        if is_closed and n > w:
            segs = _segment_lengths(pts)
            mean_step = float(segs.sum()) / float(segs.shape[0])
            gap = (
                math.hypot(
                    float(pts[-1, 0] - pts[0, 0]),
                    float(pts[-1, 1] - pts[0, 1]),
                )
                if start_end_distance is None
                else float(start_end_distance)
            )
            use_periodic = mean_step > _EPS and gap <= 0.5 * mean_step

        if use_periodic:
            # Exclude duplicate closing endpoint during wrap, then re-close symmetrically.
            ring = pts[:-1]
            m = int(ring.shape[0])
            padded = np.empty((m + 2 * half, 2), dtype=np.float64)
            padded[:half] = ring[-half:]
            padded[half : half + m] = ring
            padded[half + m :] = ring[:half]

            smoothed_ring = kernel[0] * padded[:m]
            for k in range(1, w):
                smoothed_ring += kernel[k] * padded[k : k + m]

            out = np.empty((n, 2), dtype=np.float64)
            out[:-1] = smoothed_ring
            out[-1] = smoothed_ring[0]
            return out

        # Odd-reflection padding: p[-k] = 2*p[0] - p[k], p[n-1+k] = 2*p[-1] - p[n-1-k].
        # Preserves endpoints identically and introduces zero bias on straight lines.
        padded = np.empty((n + 2 * half, 2), dtype=np.float64)
        padded[:half] = 2.0 * pts[0] - pts[1 : half + 1][::-1]
        padded[half : half + n] = pts
        padded[half + n :] = 2.0 * pts[-1] - pts[-2::-1][:half]

        out = kernel[0] * padded[:n]
        for k in range(1, w):
            out += kernel[k] * padded[k : k + n]
        return out

    def detect_closure(
        self,
        points: PointLike,
        *,
        arc_length: Optional[float] = None,
        bbox_diagonal: Optional[float] = None,
    ) -> Tuple[bool, float, float, float]:
        """Classify whether a stroke forms a closed loop or an open curve.

        Evaluates start-to-end Euclidean gap relative to both bounding-box diagonal
        and total stroke perimeter (`arc_length`).

        Parameters
        ----------
        points : Sequence[Tuple[float, float]] | np.ndarray
            2D stroke polyline in pixels (`px`), length >= 2.
        arc_length : Optional[float], default=None
            Precomputed stroke arc length in pixels (`px`).
        bbox_diagonal : Optional[float], default=None
            Precomputed bounding-box diagonal in pixels (`px`).

        Returns
        -------
        Tuple[bool, float, float, float]
            `(is_closed, start_end_distance_px, closure_ratio_diag, closure_ratio_perimeter)`.
        """
        pts = self._coerce_points(points)
        return self._detect_closure_array(
            pts,
            arc_length=arc_length,
            bbox_diagonal=bbox_diagonal,
        )

    def _detect_closure_array(
        self,
        pts: np.ndarray,
        *,
        arc_length: Optional[float] = None,
        bbox_diagonal: Optional[float] = None,
    ) -> Tuple[bool, float, float, float]:
        """Internal closure classifier operating on a sanitized `(N, 2)` float64 array."""
        if pts.shape[0] < 2:
            return False, 0.0, 1.0, 1.0

        start_end_dist = math.hypot(
            float(pts[-1, 0] - pts[0, 0]),
            float(pts[-1, 1] - pts[0, 1]),
        )

        arc_len = float(_segment_lengths(pts).sum()) if arc_length is None else float(arc_length)
        diag = _compute_bbox(pts)[1] if bbox_diagonal is None else float(bbox_diagonal)

        if diag <= _EPS or arc_len <= _EPS:
            return False, start_end_dist, 1.0, 1.0

        ratio_diag = start_end_dist / diag
        ratio_perim = start_end_dist / arc_len
        is_closed = (
            ratio_diag <= self.closure_diag_threshold
            and ratio_perim <= self.closure_perimeter_threshold
        )
        if is_closed and self.min_closed_area_diag_ratio > 0.0:
            if pts.shape[0] < 3:
                is_closed = False
            else:
                signed_area2 = (
                    float(np.dot(pts[:-1, 0], pts[1:, 1]) - np.dot(pts[1:, 0], pts[:-1, 1]))
                    + float(pts[-1, 0] * pts[0, 1] - pts[0, 0] * pts[-1, 1])
                )
                enclosed_area = 0.5 * abs(signed_area2)
                is_closed = enclosed_area >= self.min_closed_area_diag_ratio * (diag * diag)
        return is_closed, start_end_dist, ratio_diag, ratio_perim

    @staticmethod
    def _coerce_points(points: PointLike) -> np.ndarray:
        """Convert arbitrary 2D point sequence to a clean finite `(N, 2)` float64 copy."""
        arr = np.asarray(points, dtype=np.float64)
        if arr.ndim == 1 and arr.size == 0:
            return np.empty((0, 2), dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != 2:
            raise ValueError(
                f"Expected 2D points with shape (N, 2), got array with shape {arr.shape}."
            )
        if arr.shape[0] == 0:
            return np.empty((0, 2), dtype=np.float64)
        finite_mask = np.isfinite(arr[:, 0]) & np.isfinite(arr[:, 1])
        if not bool(finite_mask.all()):
            return np.array(arr[finite_mask], dtype=np.float64, copy=True)
        if isinstance(points, np.ndarray) and np.may_share_memory(arr, points):
            return arr.copy()
        return arr

    @staticmethod
    def _invalid_result(
        *,
        raw_point_count: int,
        distinct_point_count: int,
        trimmed_points: np.ndarray,
        trimmed_tail_count: int,
        reason: str,
        arc_length: float = 0.0,
        bbox: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0),
        bbox_diagonal: float = 0.0,
    ) -> PreprocessedStroke:
        """Construct a consistent invalid `PreprocessedStroke` payload."""
        empty = np.empty((0, 2), dtype=np.float64)
        return PreprocessedStroke(
            is_valid=False,
            points=empty,
            resampled_points=empty.copy(),
            trimmed_points=trimmed_points.copy(),
            is_closed=False,
            arc_length=arc_length,
            resampled_arc_length=0.0,
            bbox=bbox,
            bbox_diagonal=bbox_diagonal,
            centroid=(0.0, 0.0),
            start_end_distance=0.0,
            closure_ratio_diag=1.0,
            closure_ratio_perimeter=1.0,
            mean_step=0.0,
            step_std=0.0,
            raw_point_count=raw_point_count,
            distinct_point_count=distinct_point_count,
            trimmed_tail_count=trimmed_tail_count,
            rejection_reason=reason,
        )
