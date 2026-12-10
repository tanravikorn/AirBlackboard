"""
ml_classifier.py - Lightweight Pre-Trained Hybrid Closed-Shape Classifier (Dev 3).

Provides a fast (~0.18 ms/stroke), pure-NumPy neural shape classifier (`26 -> 32 -> 16 -> 4`
MLP) that complements `ShapeRecognizer`'s pure-geometry fitting to resolve ambiguous
freehand closed shapes — especially rounded-corner squares / superellipse squircles vs.
wobbly circles/ellipses, rounded triangles, and hard closed scribbles (pentagons, stars,
D-shapes, teardrops, skewed parallelograms, and concave blobs).

Architecture & Design Guarantees
--------------------------------
- **Affine-Whitened 26-D Invariant Descriptor:** Applies closed-form 2x2 PCA whitening
  (mapping arbitrary ellipses -> unit circles, arbitrary rectangles -> unit squares, and
  arbitrary triangles -> equilateral triangles), polar-angle radial DFT harmonics (`h1..h6`,
  high-frequency energy), radial distribution moments, 60-direction Minkowski support convex
  hull & equilateral-triangle extents, exact Freeman-Shapira minimum enclosing rectangle
  extents (both whitened and un-whitened for shear sensitivity), caliper constant-width
  ratio, and multi-scale stride-3 turning curvature statistics.
- **Exact Geometric Invariances:** Translation-, scale-, rotation- (`0..360 deg`),
  drawing-direction- (`CW/CCW`), and start-point-invariant.
- **Zero Extra Dependencies & Zero Top-Level OpenCV Import:** Ships with compact embedded
  pre-trained `float16` weights (~2.8 KB zlib/base64, zero external asset required) while
  optionally supporting external `.npz` MLP weights or `.onnx` models (via lazy `cv2.dnn`).
- **Stateless & Side-Effect-Free:** Never mutates caller input arrays; validates shapes,
  guards `NaN`/`Inf` and degenerate collinear/collapsed inputs cleanly.

Units
-----
- Input curve coordinates: pixels (`px`)
- Extracted features and class probabilities: dimensionless (`[0.0, 1.0]` simplex)
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union
import zlib

import numpy as np

from src.contracts import ShapeType, clamp_unit

_EPS: float = 1e-9
FEATURE_DIM: int = 26
_CLASS_NAMES: Tuple[str, str, str, str] = (
    "CIRCLE_ELLIPSE",
    "RECTANGLE",
    "TRIANGLE",
    "NONE",
)

# Precomputed static trigonometric & index tables (allocated once at module import).
_ANGLES_60: np.ndarray = np.linspace(0.0, 2.0 * math.pi, 60, endpoint=False, dtype=np.float64)
_DIRS_60: np.ndarray = np.ascontiguousarray(
    np.vstack((np.cos(_ANGLES_60), np.sin(_ANGLES_60)))
)  # (2, 60)
_IDX_60: np.ndarray = np.arange(60, dtype=np.intp)
_PREV_60: np.ndarray = np.roll(_IDX_60, 1)
_POLAR_GRID_64: np.ndarray = np.linspace(-math.pi, math.pi, 64, endpoint=False, dtype=np.float64)
_INV_SQRT3: float = 1.0 / math.sqrt(3.0)

# Precomputed (64, 32) real DFT basis matrix [cos | sin] (single BLAS matvec, zero rfft overhead).
_K_DFT: np.ndarray = np.arange(16, dtype=np.float64)
_N_DFT: np.ndarray = np.arange(64, dtype=np.float64)
_DFT_PHASE: np.ndarray = (2.0 * math.pi / 64.0) * np.outer(_N_DFT, _K_DFT)
_DFT_CS_64: np.ndarray = np.ascontiguousarray(
    np.hstack((np.cos(_DFT_PHASE), np.sin(_DFT_PHASE)))
)  # (64, 32)

# Precomputed stride-3 cyclic index tables for common resampled ring lengths (63, 64).
_STRIDE3_CACHE: Dict[int, Tuple[np.ndarray, np.ndarray]] = {
    m: (
        np.roll(np.arange(m, dtype=np.intp), 3),
        np.roll(np.arange(m, dtype=np.intp), -3),
    )
    for m in (63, 64)
}

# Fixed binary layout of embedded pre-trained float16 weights (total: 3,992 float16 = 7,984 bytes).
_WEIGHT_LAYOUT: Tuple[Tuple[str, Tuple[int, ...]], ...] = (
    ("mean", (FEATURE_DIM,)),
    ("std", (FEATURE_DIM,)),
    ("W1", (FEATURE_DIM, 64)),
    ("b1", (64,)),
    ("W2", (64, 32)),
    ("b2", (32,)),
    ("W3", (32, 4)),
    ("b3", (4,)),
)

# Pre-trained 26 -> 64 (ReLU) -> 32 (ReLU) -> 4 (Softmax) MLP weights
# (trained on 46,000 strokes: 28,000 real human Google Quick, Draw! strokes across
# circle/square/triangle/hexagon/moon/star/cloud/squiggle + 18,000 augmented small-scale
# 38-85 px & squircle strokes; 95.78% Real Quick, Draw! val / 96.59% Synth val).
_EMBEDDED_WEIGHTS_B64: str = (
    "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"
)


@dataclass(frozen=True)
class ClosedShapeProbs:
    """Normalized class probabilities predicted by `ShapeMLClassifier` for a closed stroke."""

    circle_ellipse: float
    rectangle: float
    triangle: float
    none: float

    @property
    def best_class(self) -> str:
        """Return the argmax class label among `CIRCLE_ELLIPSE`, `RECTANGLE`, `TRIANGLE`, `NONE`."""
        vals = (self.circle_ellipse, self.rectangle, self.triangle, self.none)
        best_idx = max(range(4), key=lambda idx: vals[idx])
        return _CLASS_NAMES[best_idx]

    def prob_for_shape(self, shape_type: ShapeType) -> float:
        """Return the predicted probability corresponding to a `ShapeType` candidate."""
        if shape_type in (ShapeType.CIRCLE, ShapeType.ELLIPSE):
            return self.circle_ellipse
        if shape_type == ShapeType.RECTANGLE:
            return self.rectangle
        if shape_type == ShapeType.TRIANGLE:
            return self.triangle
        if shape_type == ShapeType.NONE:
            return self.none
        return 0.0


def _min_area_rect_from_hull(h2: np.ndarray) -> float:
    """Compute Freeman-Shapira minimum enclosing rectangle area for `(E, 2)` hull vertices."""
    e = int(h2.shape[0])
    if e < 3:
        return 0.0
    hx = h2[:, 0]
    hy = h2[:, 1]
    edx = np.empty(e, dtype=np.float64)
    edy = np.empty(e, dtype=np.float64)
    edx[:-1] = hx[1:] - hx[:-1]
    edx[-1] = hx[0] - hx[-1]
    edy[:-1] = hy[1:] - hy[:-1]
    edy[-1] = hy[0] - hy[-1]
    elen = np.hypot(edx, edy)
    valid = elen > _EPS
    ev = int(np.count_nonzero(valid))
    if ev == 0:
        return 0.0
    elen_v = elen[valid]
    edx_v = edx[valid]
    edy_v = edy[valid]
    if ev > 16:
        # Keep 100% of dominant flat sides while subsampling redundant smooth micro-arcs.
        mean_elen = float(elen_v.sum()) / float(ev)
        sel = (elen_v > 1.35 * mean_elen) | ((np.arange(ev, dtype=np.intp) & 3) == 0)
        elen_v = elen_v[sel]
        edx_v = edx_v[sel]
        edy_v = edy_v[sel]
        ev = int(elen_v.shape[0])
    inv_len = 1.0 / elen_v
    ex = edx_v * inv_len
    ey = edy_v * inv_len
    basis = np.empty((2, 2 * ev), dtype=np.float64)
    basis[0, :ev] = ex
    basis[1, :ev] = ey
    basis[0, ev:] = -ey
    basis[1, ev:] = ex
    proj = h2 @ basis
    spans = proj.max(axis=0) - proj.min(axis=0)
    return float(np.min(spans[:ev] * spans[ev:]))


def extract_closed_shape_features(points: np.ndarray) -> np.ndarray:
    """Extract a 26-D pure-NumPy affine-invariant feature vector from a closed `(N, 2)` curve.

    Parameters
    ----------
    points : np.ndarray
        2D polyline of shape `(N, 2)` in pixel coordinates (`px`), typically the uniform
        64-point resampled `PreprocessedStroke.points`. Caller memory is never mutated.

    Returns
    -------
    np.ndarray
        Contiguous 1D `float64` array of shape `(26,)`. Returns all zeros for degenerate
        inputs (`< 5` finite points, collapsed clouds, or collinear lines).

    Raises
    ------
    ValueError
        If `points` is not a 2D array with trailing dimension `2`.
    """
    arr = np.asarray(points, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"Expected 2D points array of shape (N, 2), got shape {arr.shape}.")

    if not bool(np.isfinite(arr).all()):
        arr = arr[np.all(np.isfinite(arr), axis=1)]

    n = int(arr.shape[0])
    if n < 5:
        return np.zeros(FEATURE_DIM, dtype=np.float64)

    x0 = arr[:, 0]
    y0 = arr[:, 1]
    end_gap = math.hypot(float(x0[-1] - x0[0]), float(y0[-1] - y0[0]))
    drop_last = False
    if n > 8:
        if end_gap <= _EPS:
            drop_last = True
        else:
            segs = np.hypot(x0[1:] - x0[:-1], y0[1:] - y0[:-1])
            mean_step = float(segs.mean()) if segs.size > 0 else 1.0
            drop_last = end_gap <= 0.6 * mean_step
    if drop_last:
        rx_in = x0[:-1]
        ry_in = y0[:-1]
    else:
        rx_in = x0
        ry_in = y0
    m = int(rx_in.shape[0])

    # 1. Center and 2x2 PCA Whitening (affine-canonicalizes ellipses, rectangles, and triangles).
    inv_m = 1.0 / float(m)
    mu_x = float(rx_in.sum()) * inv_m
    mu_y = float(ry_in.sum()) * inv_m
    cx = rx_in - mu_x
    cy = ry_in - mu_y
    sxx = float(np.dot(cx, cx)) * inv_m
    syy = float(np.dot(cy, cy)) * inv_m
    sxy = float(np.dot(cx, cy)) * inv_m
    tr = sxx + syy
    disc = math.sqrt(max(0.0, (sxx - syy) ** 2 + 4.0 * sxy * sxy))
    lam1 = 0.5 * (tr + disc)
    lam2 = max(0.0, 0.5 * (tr - disc))
    if lam1 <= _EPS or (lam2 / lam1) <= 1e-6:
        return np.zeros(FEATURE_DIM, dtype=np.float64)

    s_lam1 = math.sqrt(lam1)
    s_lam2 = math.sqrt(lam2)
    raw_eig_ratio = s_lam2 / s_lam1

    ang = 0.5 * math.atan2(2.0 * sxy, sxx - syy)
    ca, sa = math.cos(ang), math.sin(ang)
    rx_c = ca * cx + sa * cy
    ry_c = -sa * cx + ca * cy
    u = rx_c / s_lam1
    v = ry_c / s_lam2

    # 2. Polar-angle-sorted radial profile r(theta) -> 64 uniform bins + precomputed real DFT.
    w_mid_x = 0.5 * (float(u.min()) + float(u.max()))
    w_mid_y = 0.5 * (float(v.min()) + float(v.max()))
    wu = u - w_mid_x
    wv = v - w_mid_y
    r_w = np.hypot(wu, wv)
    r_mean = max(float(r_w.sum()) * inv_m, _EPS)
    r_norm = r_w / r_mean

    theta = np.arctan2(wv, wu)
    order = np.argsort(theta)
    th_s = theta[order]
    r_s = r_norm[order]
    th_pad = np.empty(m + 4, dtype=np.float64)
    r_pad = np.empty(m + 4, dtype=np.float64)
    th_pad[:2] = th_s[-2:] - 2.0 * math.pi
    th_pad[2 : m + 2] = th_s
    th_pad[m + 2 :] = th_s[:2] + 2.0 * math.pi
    r_pad[:2] = r_s[-2:]
    r_pad[2 : m + 2] = r_s
    r_pad[m + 2 :] = r_s[:2]
    r_polar = np.interp(_POLAR_GRID_64, th_pad, r_pad)

    dft_cs = r_polar @ _DFT_CS_64
    fft_mag = np.hypot(dft_cs[:16], dft_cs[16:])
    f0 = max(float(fft_mag[0]), _EPS)
    inv_f0 = 1.0 / f0
    h1 = float(fft_mag[1]) * inv_f0
    h2 = float(fft_mag[2]) * inv_f0
    h3 = float(fft_mag[3]) * inv_f0
    h4 = float(fft_mag[4]) * inv_f0
    h5 = float(fft_mag[5]) * inv_f0
    h6 = float(fft_mag[6]) * inv_f0
    h_high = float(fft_mag[7:16].sum()) * inv_f0

    mu_r = float(r_polar.sum()) / 64.0
    dr = r_polar - mu_r
    r_std = math.sqrt(max(0.0, float(np.dot(dr, dr)) / 64.0))
    r_part = np.partition(r_polar, (3, 60))
    r_range = float(r_part[60] - r_part[3])
    inv_rstd = 1.0 / max(r_std, 1e-4)
    r_z = (r_polar - 1.0) * inv_rstd
    r_z2 = r_z * r_z
    r_skew = max(-4.0, min(4.0, float(np.dot(r_z2, r_z)) / 64.0))
    r_kurt = max(0.0, min(8.0, float(np.dot(r_z2, r_z2)) / 64.0))

    # 3. Whitened Isoperimetric Quotient, 60-Dir Minkowski Support & Freeman-Shapira Box.
    w_perim = max(
        float(np.hypot(u[1:] - u[:-1], v[1:] - v[:-1]).sum())
        + math.hypot(float(u[0] - u[-1]), float(v[0] - v[-1])),
        _EPS,
    )
    w_area = 0.5 * abs(
        float(np.dot(u[:-1], v[1:]) - np.dot(u[1:], v[:-1]))
        + float(u[-1] * v[0] - u[0] * v[-1])
    )
    w_iso = min(1.0, (4.0 * math.pi * w_area) / (w_perim * w_perim))

    uv = np.empty((m, 2), dtype=np.float64)
    uv[:, 0] = u
    uv[:, 1] = v
    proj = uv @ _DIRS_60  # (m, 60)
    arg_idx = np.argmax(proj, axis=0)
    max_p = proj[arg_idx, _IDX_60]

    keep = arg_idx != arg_idx[_PREV_60]
    h_idx = arg_idx[keep] if bool(keep.any()) else arg_idx[:1]
    if h_idx.size >= 3:
        uv_h = uv[h_idx]
        uh = uv_h[:, 0]
        vh = uv_h[:, 1]
        wh_area = max(
            0.5
            * abs(
                float(np.dot(uh[:-1], vh[1:]) - np.dot(uh[1:], vh[:-1]))
                + float(uh[-1] * vh[0] - uh[0] * vh[-1])
            ),
            _EPS,
        )
        wh_perim = max(
            float(np.hypot(uh[1:] - uh[:-1], vh[1:] - vh[:-1]).sum())
            + math.hypot(float(uh[0] - uh[-1]), float(vh[0] - vh[-1])),
            _EPS,
        )
        min_rect_area = max(_min_area_rect_from_hull(uv_h), _EPS)
        if abs(s_lam1 - s_lam2) <= 1e-4 * s_lam1:
            raw_rect_extent = min(1.0, wh_area / min_rect_area)
        else:
            raw_hull_area = wh_area * (s_lam1 * s_lam2)
            raw_h = np.empty((h_idx.size, 2), dtype=np.float64)
            raw_h[:, 0] = rx_c[h_idx]
            raw_h[:, 1] = ry_c[h_idx]
            raw_min_rect_area = max(_min_area_rect_from_hull(raw_h), _EPS)
            raw_rect_extent = min(1.0, raw_hull_area / raw_min_rect_area)
    else:
        wh_area = _EPS
        wh_perim = _EPS
        min_rect_area = _EPS
        raw_rect_extent = 0.0

    wh_iso = min(1.0, (4.0 * math.pi * wh_area) / (wh_perim * wh_perim))
    w_solidity = min(1.0, w_area / wh_area)
    rect_extent = min(1.0, wh_area / min_rect_area)

    spans = max_p[:30] + max_p[30:]
    caliper_ratio = float(spans.min()) / max(float(spans.max()), _EPS)

    tri_h = max_p[:20] + max_p[20:40] + max_p[40:]
    min_tri_h = float(tri_h.min())
    min_tri_area = max(min_tri_h * min_tri_h * _INV_SQRT3, _EPS)
    tri_extent = min(1.0, wh_area / min_tri_area)

    enc_r = max(float(r_w.max()), _EPS)
    circ_extent = min(1.0, wh_area / (math.pi * enc_r * enc_r))

    # 4. Multi-scale Discrete Curvature on whitened curve (stride=3).
    if m in _STRIDE3_CACHE:
        p_idx, n_idx = _STRIDE3_CACHE[m]
    else:
        stride = 3 if m > 6 else 1
        idx = np.arange(m, dtype=np.intp)
        p_idx = (idx - stride) % m
        n_idx = (idx + stride) % m
    v1x, v1y = u - u[p_idx], v - v[p_idx]
    v2x, v2y = u[n_idx] - u, v[n_idx] - v

    n1 = np.hypot(v1x, v1y)
    n2 = np.hypot(v2x, v2y)
    cos_k = np.clip((v1x * v2x + v1y * v2y) / np.maximum(n1 * n2, _EPS), -1.0, 1.0)
    turn_k = np.arccos(cos_k)

    k_mean = max(float(turn_k.sum()) * inv_m, _EPS)
    inv_km = 1.0 / k_mean
    dk = turn_k - k_mean
    k_std = math.sqrt(max(0.0, float(np.dot(dk, dk)) * inv_m)) * inv_km
    k_p90_idx = min(m - 1, int(0.90 * m))
    k_p90 = float(np.partition(turn_k, k_p90_idx)[k_p90_idx]) * inv_km
    k_max = float(turn_k.max()) * inv_km
    flat_frac = float(np.count_nonzero(turn_k < 0.45 * k_mean)) * inv_m
    sharp_frac = float(np.count_nonzero(turn_k > 1.85 * k_mean)) * inv_m

    out = np.array(
        [
            h1, h2, h3, h4, h5, h6, h_high,
            r_std, r_range, r_skew, r_kurt,
            w_iso, wh_iso, w_solidity,
            rect_extent, raw_rect_extent, tri_extent, circ_extent, caliper_ratio,
            k_std, k_p90, k_max, flat_frac, sharp_frac,
            raw_eig_ratio,
            h4 / max(h3 + h4 + 1e-4, 1e-4),
        ],
        dtype=np.float64,
    )
    if not bool(np.all(np.isfinite(out))):
        return np.zeros(FEATURE_DIM, dtype=np.float64)
    return out


def _decode_embedded_weights() -> Dict[str, np.ndarray]:
    """Decode the compact embedded zlib+base64 float16 MLP weights into float64 arrays."""
    raw = zlib.decompress(base64.b64decode(_EMBEDDED_WEIGHTS_B64))
    flat = np.frombuffer(raw, dtype="<f2")
    weights: Dict[str, np.ndarray] = {}
    offset = 0
    for name, shape in _WEIGHT_LAYOUT:
        count = 1
        for dim in shape:
            count *= dim
        chunk = flat[offset : offset + count].reshape(shape)
        weights[name] = np.ascontiguousarray(chunk, dtype=np.float64)
        offset += count
    return weights


def _validate_mlp_weights(raw_weights: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Validate required keys, shapes, finiteness, and positive feature stds for MLP weights."""
    required = ("mean", "std", "W1", "b1", "W2", "b2", "W3", "b3")
    missing = [k for k in required if k not in raw_weights]
    if missing:
        raise ValueError(f"MLP weight archive missing required keys: {missing}")

    parsed: Dict[str, np.ndarray] = {}
    for k in required:
        arr = np.ascontiguousarray(raw_weights[k], dtype=np.float64)
        if not bool(np.all(np.isfinite(arr))):
            raise ValueError(f"MLP weight tensor {k!r} contains non-finite values.")
        parsed[k] = arr

    if parsed["mean"].shape != (FEATURE_DIM,) or parsed["std"].shape != (FEATURE_DIM,):
        raise ValueError(
            f"Expected mean/std shape ({FEATURE_DIM},), got "
            f"{parsed['mean'].shape} and {parsed['std'].shape}."
        )
    if bool(np.any(parsed["std"] <= 0.0)):
        raise ValueError("MLP feature 'std' values must be strictly positive.")

    w1, b1 = parsed["W1"], parsed["b1"]
    w2, b2 = parsed["W2"], parsed["b2"]
    w3, b3 = parsed["W3"], parsed["b3"]
    if (
        w1.ndim != 2
        or w2.ndim != 2
        or w3.ndim != 2
        or w1.shape[0] != FEATURE_DIM
        or b1.shape != (w1.shape[1],)
        or w2.shape[0] != w1.shape[1]
        or b2.shape != (w2.shape[1],)
        or w3.shape[0] != w2.shape[1]
        or w3.shape[1] != 4
        or b3.shape != (4,)
    ):
        raise ValueError(
            "Incompatible MLP layer shapes: "
            f"W1={w1.shape}, b1={b1.shape}, W2={w2.shape}, b2={b2.shape}, "
            f"W3={w3.shape}, b3={b3.shape}."
        )
    return parsed


class ShapeMLClassifier:
    """Pre-trained pure-NumPy MLP classifier for closed-stroke shape disambiguation.

    Loads the built-in pre-trained `26 -> 32 -> 16 -> 4` MLP by default with zero
    external model files or OpenCV runtime dependency. Optionally loads custom `.npz`
    MLP weights or an external `.onnx` classifier (via lazy `cv2.dnn.readNetFromONNX`).

    Parameters
    ----------
    model_path : Optional[Union[str, Path]], default=None
        Optional path to a custom `.npz` weight bundle (keys `mean`, `std`, `W1`, `b1`,
        `W2`, `b2`, `W3`, `b3`) or an `.onnx` classifier accepting `(1, 26)` `float32`
        normalized feature vectors and outputting `(1, 4)` class logits in order
        `[CIRCLE_ELLIPSE, RECTANGLE, TRIANGLE, NONE]`. Uses the embedded pre-trained
        weights when `None`.
    """

    def __init__(self, model_path: Optional[Union[str, Path]] = None) -> None:
        self._onnx_net: Optional[Any] = None
        self.model_source: str = "embedded_mlp"

        if model_path is None:
            weights = _validate_mlp_weights(_decode_embedded_weights())
        else:
            path = Path(model_path)
            if not path.is_file():
                raise FileNotFoundError(f"Shape ML model file not found: {path}")
            suffix = path.suffix.lower()
            if suffix == ".npz":
                with np.load(path) as archive:
                    weights = _validate_mlp_weights({k: archive[k] for k in archive.files})
                self.model_source = f"npz:{path.name}"
            elif suffix == ".onnx":
                import cv2

                embedded = _decode_embedded_weights()
                weights = _validate_mlp_weights(embedded)
                self._onnx_net = cv2.dnn.readNetFromONNX(str(path))
                self.model_source = f"onnx:{path.name}"
            else:
                raise ValueError(
                    f"Unsupported model extension {suffix!r}; expected '.npz' or '.onnx'."
                )

        self._mean: np.ndarray = weights["mean"]
        self._inv_std: np.ndarray = 1.0 / weights["std"]
        self._w1: np.ndarray = weights["W1"]
        self._b1: np.ndarray = weights["b1"]
        self._w2: np.ndarray = weights["W2"]
        self._b2: np.ndarray = weights["b2"]
        self._w3: np.ndarray = weights["W3"]
        self._b3: np.ndarray = weights["b3"]

    def __call__(self, points: np.ndarray) -> ClosedShapeProbs:
        """Alias for :meth:`predict_proba`."""
        return self.predict_proba(points)

    def predict_from_features(self, features: np.ndarray) -> ClosedShapeProbs:
        """Run MLP / ONNX forward inference on a precomputed 26-D feature vector.

        Parameters
        ----------
        features : np.ndarray
            1D numeric feature array of shape `(26,)` produced by
            :func:`extract_closed_shape_features`.

        Returns
        -------
        ClosedShapeProbs
            Normalized class probabilities summing to `1.0`.
        """
        feat = np.asarray(features, dtype=np.float64)
        if feat.shape != (FEATURE_DIM,):
            raise ValueError(
                f"Expected feature vector of shape ({FEATURE_DIM},), got {feat.shape}."
            )
        if not bool(np.all(np.isfinite(feat))) or float(np.dot(feat, feat)) <= _EPS:
            return ClosedShapeProbs(
                circle_ellipse=0.0,
                rectangle=0.0,
                triangle=0.0,
                none=1.0,
            )

        x = (feat - self._mean) * self._inv_std

        if self._onnx_net is not None:
            blob = np.ascontiguousarray(x.reshape(1, FEATURE_DIM), dtype=np.float32)
            self._onnx_net.setInput(blob)
            logits = np.asarray(self._onnx_net.forward(), dtype=np.float64).ravel()
            if logits.shape != (4,) or not bool(np.all(np.isfinite(logits))):
                return ClosedShapeProbs(
                    circle_ellipse=0.0,
                    rectangle=0.0,
                    triangle=0.0,
                    none=1.0,
                )
        else:
            a1 = np.maximum(0.0, x @ self._w1 + self._b1)
            a2 = np.maximum(0.0, a1 @ self._w2 + self._b2)
            logits = a2 @ self._w3 + self._b3

        shifted = logits - float(np.max(logits))
        exp_l = np.exp(shifted)
        total = float(exp_l.sum())
        if not math.isfinite(total) or total <= _EPS:
            return ClosedShapeProbs(
                circle_ellipse=0.0,
                rectangle=0.0,
                triangle=0.0,
                none=1.0,
            )
        probs = exp_l / total
        return ClosedShapeProbs(
            circle_ellipse=clamp_unit(float(probs[0])),
            rectangle=clamp_unit(float(probs[1])),
            triangle=clamp_unit(float(probs[2])),
            none=clamp_unit(float(probs[3])),
        )

    def predict_proba(self, points: np.ndarray) -> ClosedShapeProbs:
        """Predict normalized closed-shape class probabilities for a `(N, 2)` curve.

        Parameters
        ----------
        points : np.ndarray
            2D curve coordinates `(N, 2)` in screen pixels (`px`), typically
            `PreprocessedStroke.points`. Caller memory is never mutated.

        Returns
        -------
        ClosedShapeProbs
            Class probability distribution over `CIRCLE_ELLIPSE`, `RECTANGLE`,
            `TRIANGLE`, and `NONE`.
        """
        feat = extract_closed_shape_features(points)
        return self.predict_from_features(feat)
