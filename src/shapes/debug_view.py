"""
debug_view.py - Human-Readable Auto-Shape Diagnostic Data & Visual Debug Card (Dev 3).

Provides structured, zero-mutation classification diagnostics (`ShapeDebugInfo`,
`CandidateDebug`) plus a compact, color-coded OpenCV HUD card (`draw_shape_debug_card`)
and 1-line terminal formatter (`format_shape_debug_line`) shared by both
`src/shapes/demo.py` and `run.py`.

Design Guarantees
-----------------
- Pure Python / stdlib at import time (`cv2` is imported lazily inside
  `draw_shape_debug_card`, preserving `src.shapes` zero-OpenCV import hygiene).
- Strictly read-only on `ShapeDebugInfo`; draws only inside its tight ROI on the
  display frame (never touches `CleanCaptureExporter` layers).

Units
-----
- Pixel coordinates and box dimensions: pixels (`px`)
- Closure gap percentage: `%` of bounding-box diagonal (`0..100+`)
- Turning angle: degrees (`deg`)
- Classification latency: milliseconds (`ms`)
- Confidence and ML probability scores: dimensionless (`[0.0, 1.0]`)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from src.contracts import ShapeFitResult, ShapeType

from .ml_classifier import ClosedShapeProbs

_Color = Tuple[int, int, int]

_BG_COLOR: _Color = (18, 20, 26)
_BORDER_OK: _Color = (75, 225, 130)
_BORDER_FAIL: _Color = (80, 95, 235)
_BORDER_IDLE: _Color = (110, 125, 145)
_TEXT_MAIN: _Color = (238, 242, 248)
_TEXT_DIM: _Color = (160, 170, 185)
_ACCENT: _Color = (255, 215, 70)
_GREEN: _Color = (85, 230, 135)
_RED: _Color = (85, 95, 240)
_YELLOW: _Color = (70, 215, 250)
_CYAN: _Color = (245, 210, 80)
_ORANGE: _Color = (70, 165, 255)
_BAR_BG: _Color = (46, 50, 62)


@dataclass(frozen=True)
class CandidateDebug:
    """Per-primitive geometric & fused score breakdown for one shape class."""

    name: str
    geom_conf: float
    ml_prob: Optional[float]
    fused_conf: float
    status: str


@dataclass(frozen=True)
class ShapeDebugInfo:
    """Complete human-readable diagnostic snapshot for one Auto-Shape evaluation."""

    fit: ShapeFitResult
    decision: str
    reason: str
    is_valid_stroke: bool
    topology: str
    closure_gap_pct: float
    trimmed_tail: int
    solidity: Optional[float]
    self_intersect: Optional[bool]
    turning_deg: Optional[float]
    ml_enabled: bool
    ml_weight: float
    ml_probs: Optional[ClosedShapeProbs]
    candidates: Tuple[CandidateDebug, ...]
    min_confidence: float
    latency_ms: float


def format_shape_debug_line(info: ShapeDebugInfo) -> str:
    """Format a compact 1-line console summary for real-time terminal inspection."""
    mode = f"HYBRID(w={info.ml_weight:.2f})" if info.ml_enabled else "PURE-GEOM"
    ml_str = "ML=OFF"
    if info.ml_probs is not None:
        p = info.ml_probs
        ml_str = (
            f"ML[C:{p.circle_ellipse * 100.0:.0f}% "
            f"R:{p.rectangle * 100.0:.0f}% "
            f"T:{p.triangle * 100.0:.0f}% "
            f"N:{p.none * 100.0:.0f}%]"
        )
    cand_parts = []
    for c in info.candidates:
        g_txt = f"{c.geom_conf:.2f}" if c.geom_conf > 0.0 else "--"
        f_txt = f"{c.fused_conf:.2f}" if c.fused_conf > 0.0 else "--"
        cand_parts.append(f"{c.name}:{g_txt}->{f_txt}({c.status})")
    cands_str = " ".join(cand_parts) if cand_parts else "none"
    sol_str = f"{info.solidity:.2f}" if info.solidity is not None else "--"
    return (
        f"[SHAPE DEBUG | {mode}] {info.decision} ({info.fit.confidence:.2f}) | "
        f"why={info.reason} | topo={info.topology} gap={info.closure_gap_pct:.0f}% "
        f"sol={sol_str} | {ml_str} | {cands_str} | {info.latency_ms:.2f}ms"
    )


def _blend_box(
    frame: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    color: _Color,
    alpha: float,
) -> None:
    """Alpha-blend a filled rectangle onto `frame` in place touching only its ROI."""
    import cv2

    h, w = frame.shape[:2]
    cx1, cy1 = max(0, x1), max(0, y1)
    cx2, cy2 = min(w, x2), min(h, y2)
    if cx2 <= cx1 or cy2 <= cy1:
        return
    roi = frame[cy1:cy2, cx1:cx2]
    fill = np.empty_like(roi)
    fill[:] = color
    cv2.addWeighted(fill, alpha, roi, 1.0 - alpha, 0.0, dst=roi)


def _draw_pill(
    frame: np.ndarray,
    x: int,
    y: int,
    text: str,
    ok: bool,
    neutral: bool = False,
) -> int:
    """Draw a compact colored status pill and return the next x cursor (`px`)."""
    import cv2

    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.37
    (tw, th), _ = cv2.getTextSize(text, font, scale, 1)
    pad_x = 6
    box_w = tw + 2 * pad_x
    box_h = th + 8
    bg: _Color = (44, 52, 64) if neutral else ((28, 72, 44) if ok else (36, 36, 95))
    fg: _Color = _TEXT_MAIN if neutral else (_GREEN if ok else _RED)
    cv2.rectangle(frame, (x, y), (x + box_w, y + box_h), bg, -1)
    cv2.rectangle(frame, (x, y), (x + box_w, y + box_h), fg, 1)
    cv2.putText(frame, text, (x + pad_x, y + th + 4), font, scale, fg, 1, cv2.LINE_AA)
    return x + box_w + 6


def draw_shape_debug_card(
    frame_bgr: np.ndarray,
    info: Optional[ShapeDebugInfo],
    *,
    anchor: str = "bottom_right",
    x: Optional[int] = None,
    y: Optional[int] = None,
    bottom_inset: int = 42,
    margin: int = 12,
) -> Tuple[int, int, int, int]:
    """Render an easy-to-read Auto-Shape debug card onto `frame_bgr` in place.

    Parameters
    ----------
    frame_bgr : np.ndarray
        Display BGR image `(H, W, 3)` `uint8`. Mutated in place inside the card ROI.
    info : Optional[ShapeDebugInfo]
        Latest shape diagnostic snapshot. When `None`, renders a compact standby badge
        confirming Shape Debug Mode is active and waiting for the next stroke.
    anchor : str, default="bottom_right"
        Placement anchor when explicit `(x, y)` is omitted (`"bottom_right"`,
        `"top_right"`, `"bottom_left"`, `"top_left"`).
    x : Optional[int], default=None
        Explicit left coordinate (`px`). Overrides `anchor` horizontal alignment.
    y : Optional[int], default=None
        Explicit top coordinate (`px`). Overrides `anchor` vertical alignment.
    bottom_inset : int, default=42
        Space reserved at bottom (`px`) for status/footer bars.
    margin : int, default=12
        Outer screen margin (`px`).

    Returns
    -------
    Tuple[int, int, int, int]
        Rendered card bounding rectangle `(x1, y1, x2, y2)` in pixels (`px`).
    """
    import cv2

    fh, fw = frame_bgr.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    aa = cv2.LINE_AA

    if info is None:
        card_w, card_h = min(360, max(220, fw - 2 * margin)), 56
        x1 = (fw - margin - card_w) if x is None else int(x)
        y1 = (fh - bottom_inset - card_h) if y is None else int(y)
        x1 = max(margin, min(fw - card_w - margin, x1))
        y1 = max(margin, min(fh - card_h - margin, y1))
        x2, y2 = x1 + card_w, y1 + card_h
        _blend_box(frame_bgr, x1, y1, x2, y2, _BG_COLOR, 0.84)
        cv2.rectangle(frame_bgr, (x1, y1), (x2 - 1, y2 - 1), _BORDER_IDLE, 1)
        cv2.putText(frame_bgr, "SHAPE DEBUG [ON]", (x1 + 12, y1 + 21), font, 0.48, _ACCENT, 1, aa)
        cv2.putText(
            frame_bgr,
            "Draw & hold 0.55s to inspect ML + Geometry",
            (x1 + 12, y1 + 42),
            font,
            0.40,
            _TEXT_DIM,
            1,
            aa,
        )
        return (x1, y1, x2, y2)

    has_ml_bars = info.ml_probs is not None
    n_cands = len(info.candidates)
    card_w = min(404, max(320, fw - 2 * margin))
    card_h = 118 + (84 if has_ml_bars else 24) + (24 + 18 * max(1, n_cands))

    if x is not None:
        x1 = int(x)
    elif "left" in anchor:
        x1 = margin
    else:
        x1 = fw - margin - card_w

    if y is not None:
        y1 = int(y)
    elif "top" in anchor:
        y1 = margin
    else:
        y1 = fh - bottom_inset - card_h

    x1 = max(margin, min(max(margin, fw - card_w - margin), x1))
    y1 = max(margin, min(max(margin, fh - card_h - margin), y1))
    x2, y2 = x1 + card_w, y1 + card_h

    snapped = info.fit.is_valid and info.fit.shape_type != ShapeType.NONE
    border_col = _BORDER_OK if snapped else _BORDER_FAIL

    _blend_box(frame_bgr, x1, y1, x2, y2, _BG_COLOR, 0.86)
    cv2.rectangle(frame_bgr, (x1 + 1, y1 + 1), (x2 - 2, y2 - 2), border_col, 2)

    # 1. Header bar: Mode + Latency
    mode_tag = f"HYBRID w={info.ml_weight:.2f}" if info.ml_enabled else "PURE GEOM"
    cy = y1 + 18
    cv2.putText(frame_bgr, f"SHAPE DEBUG [{mode_tag}]", (x1 + 10, cy), font, 0.44, _ACCENT, 1, aa)
    lat_txt = f"{info.latency_ms:.2f} ms"
    (lw, _), _ = cv2.getTextSize(lat_txt, font, 0.42, 1)
    cv2.putText(frame_bgr, lat_txt, (x2 - lw - 10, cy), font, 0.42, _TEXT_DIM, 1, aa)

    # 2. Big Verdict + Plain 1-line Reason
    cy += 24
    verdict_col = _GREEN if snapped else _RED
    cv2.putText(frame_bgr, info.decision, (x1 + 10, cy), font, 0.56, verdict_col, 2, aa)
    conf_txt = f"{info.fit.confidence:.2f} / {info.min_confidence:.2f}"
    (cw, _), _ = cv2.getTextSize(conf_txt, font, 0.42, 1)
    cv2.putText(frame_bgr, conf_txt, (x2 - cw - 10, cy), font, 0.42, verdict_col, 1, aa)

    cy += 18
    reason_col = _GREEN if snapped else _YELLOW
    cv2.putText(frame_bgr, f"Why: {info.reason[:44]}", (x1 + 10, cy), font, 0.41, reason_col, 1, aa)

    # 3. Color-coded Stage-1 Gate Pills
    cy += 10
    cv2.line(frame_bgr, (x1 + 8, cy), (x2 - 8, cy), (55, 60, 74), 1)
    cy += 8
    px = x1 + 10
    is_closed = info.topology == "CLOSED"
    topo_txt = f"{info.topology} {info.closure_gap_pct:.0f}%" if info.is_valid_stroke else "INVALID"
    px = _draw_pill(frame_bgr, px, cy, topo_txt, ok=info.is_valid_stroke, neutral=not is_closed)

    if info.solidity is not None and px + 76 < x2 - 8:
        px = _draw_pill(frame_bgr, px, cy, f"Sol {info.solidity:.2f}", ok=info.solidity >= 0.76)
    if info.self_intersect is not None and px + 72 < x2 - 8:
        px = _draw_pill(
            frame_bgr,
            px,
            cy,
            "Loop X" if info.self_intersect else "Loop OK",
            ok=not info.self_intersect,
        )
    if info.turning_deg is not None and px + 56 < x2 - 8:
        turn_ok = 216.0 <= info.turning_deg <= 495.0
        _draw_pill(frame_bgr, px, cy, f"{info.turning_deg:.0f}d", ok=turn_ok)

    cy += 26
    cv2.line(frame_bgr, (x1 + 8, cy), (x2 - 8, cy), (55, 60, 74), 1)

    # 4. ML Probability Bars (Visual at-a-glance comparison)
    cy += 16
    if info.ml_probs is not None:
        cv2.putText(frame_bgr, "ML NEURAL PRIOR:", (x1 + 10, cy), font, 0.39, _TEXT_DIM, 1, aa)
        probs = info.ml_probs
        top_cls = probs.best_class
        rows = (
            ("CIRC/ELL", probs.circle_ellipse, "CIRCLE_ELLIPSE", _CYAN),
            ("RECT", probs.rectangle, "RECTANGLE", _GREEN),
            ("TRI", probs.triangle, "TRIANGLE", _ORANGE),
            ("NONE", probs.none, "NONE", _RED),
        )
        bar_x = x1 + 86
        bar_w = max(90, card_w - 165)
        bar_h = 9
        for label, val, key_name, bar_col in rows:
            cy += 16
            is_top = key_name == top_cls
            lbl_col = _TEXT_MAIN if is_top else _TEXT_DIM
            cv2.putText(frame_bgr, label, (x1 + 12, cy), font, 0.38, lbl_col, 1, aa)
            by = cy - 8
            cv2.rectangle(frame_bgr, (bar_x, by), (bar_x + bar_w, by + bar_h), _BAR_BG, -1)
            fill = int(round(bar_w * max(0.0, min(1.0, val))))
            if fill > 0:
                cv2.rectangle(frame_bgr, (bar_x, by), (bar_x + fill, by + bar_h), bar_col, -1)
            pct_txt = f"{val * 100.0:4.0f}%" + (" *" if is_top else "")
            cv2.putText(frame_bgr, pct_txt, (bar_x + bar_w + 8, cy), font, 0.38, lbl_col, 1, aa)
    else:
        ml_msg = "ML: skipped (open/gate failed)" if info.ml_enabled else "ML: disabled (pure geometry)"
        cv2.putText(frame_bgr, ml_msg, (x1 + 10, cy), font, 0.39, _TEXT_DIM, 1, aa)

    # 5. Candidate Breakdown Table (Geom vs ML -> Final + Reject Reason)
    cy += 10
    cv2.line(frame_bgr, (x1 + 8, cy), (x2 - 8, cy), (55, 60, 74), 1)
    cy += 15
    col_g = x1 + 92
    col_m = x1 + 144
    col_f = x1 + 194
    col_s = x1 + 246
    cv2.putText(frame_bgr, "SHAPE", (x1 + 10, cy), font, 0.36, _TEXT_DIM, 1, aa)
    cv2.putText(frame_bgr, "GEOM", (col_g, cy), font, 0.36, _TEXT_DIM, 1, aa)
    cv2.putText(frame_bgr, "ML", (col_m, cy), font, 0.36, _TEXT_DIM, 1, aa)
    cv2.putText(frame_bgr, "FINAL", (col_f, cy), font, 0.36, _TEXT_DIM, 1, aa)
    cv2.putText(frame_bgr, "NOTE", (col_s, cy), font, 0.36, _TEXT_DIM, 1, aa)

    if not info.candidates:
        cy += 17
        cv2.putText(frame_bgr, "(no candidates evaluated)", (x1 + 12, cy), font, 0.38, _TEXT_DIM, 1, aa)
    else:
        for cand in info.candidates:
            cy += 17
            is_win = cand.status == "WIN"
            row_col = _GREEN if is_win else (_TEXT_MAIN if cand.fused_conf > 0.0 else _TEXT_DIM)
            prefix = ">" if is_win else " "
            g_str = f"{cand.geom_conf:.2f}" if cand.geom_conf > 0.0 else " -- "
            m_str = f"{cand.ml_prob:.2f}" if cand.ml_prob is not None else " -- "
            f_str = f"{cand.fused_conf:.2f}" if cand.fused_conf > 0.0 else " -- "
            cv2.putText(frame_bgr, f"{prefix}{cand.name}", (x1 + 8, cy), font, 0.38, row_col, 1, aa)
            cv2.putText(frame_bgr, g_str, (col_g, cy), font, 0.38, row_col, 1, aa)
            cv2.putText(frame_bgr, m_str, (col_m, cy), font, 0.38, row_col, 1, aa)
            cv2.putText(frame_bgr, f_str, (col_f, cy), font, 0.38, row_col, 1, aa)
            note_col = _GREEN if is_win else (_RED if cand.geom_conf == 0.0 else _TEXT_DIM)
            cv2.putText(frame_bgr, cand.status[:17], (col_s, cy), font, 0.36, note_col, 1, aa)

    return (x1, y1, x2, y2)
