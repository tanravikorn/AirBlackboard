"""
demo.py - [T14] Camera-free interactive OpenCV Mouse Sandbox for Dev 3 Auto-Shape.

Run:
    python -m src.shapes.demo
    python -m src.shapes.demo --width 1280 --height 720 --hold-sec 0.55
    python -m src.shapes.demo --self-test

Features
--------
- Freehand mouse drawing with live `0.55 s` Hold-to-Snap stationary dwell ring.
- Side-by-side comparison layout (raw freehand stroke on the left, crisp snapped
  vector primitive + dimmed raw ghost + `ShapeType` & confidence HUD on the right)
  plus toggleable direct `OVERLAY` mode (`V`).
- Instant threshold tuning (`[` / `]` for `min_confidence`, `-` / `+` for
  `circle_aspect_threshold`) that re-classifies drawn strokes live without redrawing.
- Strict module isolation: depends only on stdlib, `cv2`, `numpy`, `src.contracts`,
  and `src.shapes` (zero cross-module private or `legacy_*` imports).

Units
-----
- Screen coordinates, radii, thicknesses, dimensions: pixels (`px`)
- Dwell duration and timestamps: seconds (`s`)
- Recognition latency: milliseconds (`ms`)
- Orientation angles: degrees (`deg`)
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
import time
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from src.contracts import COLOR_ORDER, PALETTE, ShapeFitResult, ShapeType
from src.shapes import (
    PreprocessedStroke,
    ShapeDebugInfo,
    ShapeMLClassifier,
    ShapeRecognizer,
    StrokePreprocessor,
    draw_shape_debug_card,
)


@dataclass
class SandboxStrokeRecord:
    """Single evaluated stroke entry displayed in the Dev 3 Mouse Sandbox.

    All spatial points are stored in canonical left-pane coordinates (`px`) when
    recorded in `SIDE_BY_SIDE` mode so side-by-side translation (`+pane_width`)
    is exact and lossless.
    """

    raw_points: List[Tuple[float, float]]
    color_bgr: Tuple[int, int, int]
    thickness: int
    preprocessed: PreprocessedStroke
    fit: ShapeFitResult
    trigger_label: str
    latency_ms: float
    debug_info: Optional[ShapeDebugInfo] = None


def _is_equal_side_square(fit: ShapeFitResult, tol_ratio: float = 1e-3) -> bool:
    """Return `True` when a `ShapeType.RECTANGLE` result has 4 equal side lengths."""
    if fit.shape_type != ShapeType.RECTANGLE or not fit.vertices or len(fit.vertices) != 4:
        return False
    v = np.asarray(fit.vertices, dtype=np.float64)
    nxt = np.vstack((v[1:], v[:1]))
    sides = np.hypot(nxt[:, 0] - v[:, 0], nxt[:, 1] - v[:, 1])
    max_s = float(np.max(sides))
    if max_s <= 1e-9:
        return False
    return (float(np.max(sides) - np.min(sides)) / max_s) <= tol_ratio


def _draw_snapped_shape(
    canvas: np.ndarray,
    fit: ShapeFitResult,
    color_bgr: Tuple[int, int, int],
    thickness: int,
    offset_x: float = 0.0,
) -> None:
    """Rasterize a validated `ShapeFitResult` onto `canvas` shifted horizontally by `offset_x` (`px`)."""
    if not fit.is_valid:
        return

    if fit.shape_type == ShapeType.LINE and fit.vertices and len(fit.vertices) == 2:
        p0 = (int(round(fit.vertices[0][0] + offset_x)), int(round(fit.vertices[0][1])))
        p1 = (int(round(fit.vertices[1][0] + offset_x)), int(round(fit.vertices[1][1])))
        cv2.line(canvas, p0, p1, color_bgr, thickness, lineType=cv2.LINE_AA)
        cv2.circle(canvas, p0, max(3, thickness), (255, 255, 255), 1, lineType=cv2.LINE_AA)
        cv2.circle(canvas, p1, max(3, thickness), (255, 255, 255), 1, lineType=cv2.LINE_AA)
        return

    if fit.shape_type in (ShapeType.TRIANGLE, ShapeType.RECTANGLE) and fit.vertices:
        shifted = np.asarray(
            [[pt[0] + offset_x, pt[1]] for pt in fit.vertices],
            dtype=np.float64,
        )
        poly_i32 = np.rint(shifted).astype(np.int32).reshape((-1, 1, 2))
        cv2.polylines(
            canvas,
            [poly_i32],
            isClosed=True,
            color=color_bgr,
            thickness=thickness,
            lineType=cv2.LINE_AA,
        )
        for vx, vy in shifted:
            cv2.circle(
                canvas,
                (int(round(vx)), int(round(vy))),
                max(3, thickness),
                (255, 255, 255),
                1,
                lineType=cv2.LINE_AA,
            )
        return

    if fit.shape_type in (ShapeType.CIRCLE, ShapeType.ELLIPSE) and fit.center and fit.axes:
        cx = int(round(fit.center[0] + offset_x))
        cy = int(round(fit.center[1]))
        if fit.shape_type == ShapeType.CIRCLE:
            r = max(1, int(round(fit.axes[0])))
            cv2.circle(canvas, (cx, cy), r, color_bgr, thickness, lineType=cv2.LINE_AA)
        else:
            rx = max(1, int(round(fit.axes[0])))
            ry = max(1, int(round(fit.axes[1])))
            cv2.ellipse(
                canvas,
                (cx, cy),
                (rx, ry),
                float(fit.angle_deg),
                0.0,
                360.0,
                color_bgr,
                thickness,
                lineType=cv2.LINE_AA,
            )
        cv2.circle(canvas, (cx, cy), 3, (255, 255, 255), -1, lineType=cv2.LINE_AA)


class ShapesDemoApp:
    """Camera-free OpenCV mouse sandbox for GoodNotes Auto-Shape visual tuning (`[T14]`).

    Controls
    --------
    - Left-drag: Draw freehand stroke
    - Hold pointer stationary `>= hold_duration_sec` (`0.55 s`) while pressed: Live Hold-to-Snap
    - Release mouse button: Classify on release (toggleable with `H`)
    - `[` / `]`: Decrease / increase `min_confidence` (`0.50 .. 0.95`) and re-evaluate live
    - `-` / `+`: Decrease / increase `circle_aspect_threshold` (`0.70 .. 0.98`) and re-evaluate live
    - `1`–`7`: Select drawing color from `PALETTE`
    - `N`: Inject synthetic noisy shape / handwriting test sample
    - `D`: Toggle preprocessed 64-point & trimmed-tail debug overlay
    - `V`: Toggle `SIDE_BY_SIDE` (snapped beside raw) vs `OVERLAY` view
    - `H`: Toggle `HOLD + RELEASE` vs `STRICT 0.55s HOLD ONLY` trigger mode
    - `Z` / `C`: Undo last stroke / Clear all strokes
    - `Q` / `ESC`: Quit sandbox
    """

    def __init__(
        self,
        width: int = 1280,
        height: int = 720,
        hold_duration_sec: float = 0.55,
        min_confidence: float = 0.75,
        hold_radius_px: float = 7.0,
    ) -> None:
        if width < 320 or height < 240:
            raise ValueError(f"Window dimensions must be >= 320x240 px, got {width}x{height}.")
        if hold_duration_sec <= 0.0:
            raise ValueError(f"hold_duration_sec must be > 0, got {hold_duration_sec}.")
        if hold_radius_px <= 0.0:
            raise ValueError(f"hold_radius_px must be > 0, got {hold_radius_px}.")

        self.width: int = int(width)
        self.height: int = int(height)
        self.pane_width: int = self.width // 2
        self.hold_duration_sec: float = float(hold_duration_sec)
        self.hold_radius_px: float = float(hold_radius_px)

        self.preprocessor: StrokePreprocessor = StrokePreprocessor(num_points=64)
        self.recognizer: ShapeRecognizer = ShapeRecognizer(
            preprocessor=self.preprocessor,
            min_confidence=min_confidence,
        )

        self.color_name: str = "cyan"
        self.brush_size: int = 4
        self.side_by_side: bool = True
        self.classify_on_release: bool = True
        self.show_debug_points: bool = True

        self.records: List[SandboxStrokeRecord] = []
        self.active_points: List[Tuple[float, float]] = []
        self.cursor_xy: Optional[Tuple[float, float]] = None

        self._dragging: bool = False
        self._snapped_during_drag: bool = False
        self._active_in_right_pane: bool = False
        self._dwell_anchor: Optional[Tuple[float, float]] = None
        self._dwell_start_sec: Optional[float] = None
        self._dwell_elapsed_sec: float = 0.0
        self._stroke_travel_px: float = 0.0
        self._sample_idx: int = 0
        self._rng: np.random.Generator = np.random.default_rng(2026)
        self._bg_side_by_side: np.ndarray = self._build_static_backdrop(side_by_side=True)
        self._bg_overlay: np.ndarray = self._build_static_backdrop(side_by_side=False)

    def _build_static_backdrop(self, *, side_by_side: bool) -> np.ndarray:
        """Pre-render static grid, pane divider, titles, and header/footer bars once."""
        bg = np.full((self.height, self.width, 3), (26, 28, 34), dtype=np.uint8)
        for gx in range(0, self.width, 64):
            cv2.line(bg, (gx, 40), (gx, self.height - 38), (33, 36, 44), 1)
        for gy in range(40, self.height - 38, 64):
            cv2.line(bg, (0, gy), (self.width, gy), (33, 36, 44), 1)

        if side_by_side:
            cv2.line(
                bg,
                (self.pane_width, 40),
                (self.pane_width, self.height - 38),
                (90, 98, 115),
                2,
            )
            cv2.putText(
                bg,
                "RAW FREEHAND + 64-PT PREPROCESSOR",
                (16, 66),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (150, 165, 185),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                bg,
                "SNAPPED VECTOR OUTPUT (BESIDE RAW)",
                (self.pane_width + 16, 66),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (120, 235, 190),
                1,
                cv2.LINE_AA,
            )

        cv2.rectangle(bg, (0, 0), (self.width, 40), (16, 18, 23), -1)
        cv2.rectangle(bg, (0, self.height - 36), (self.width, self.height), (16, 18, 23), -1)
        footer = (
            "[Drag] Draw + Hold 0.55s | [N] Sample | [[/]] Conf | [-/+] Circle | "
            "[M] Hybrid/Geom | [,/.] ML Wt | [D] Debug Card | [V] View | [Z/C] Undo/Clr | [Q] Quit"
        )
        cv2.putText(
            bg,
            footer,
            (12, self.height - 13),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (195, 205, 220),
            1,
            cv2.LINE_AA,
        )
        return bg

    def _normalize_to_draw_pane(self, pt: Tuple[float, float]) -> Tuple[float, float]:
        """Map raw window coordinates `(x, y)` (`px`) into canonical drawing-pane space."""
        x, y = float(pt[0]), float(pt[1])
        if self.side_by_side and self._active_in_right_pane:
            x -= float(self.pane_width)
        max_x = float(self.pane_width - 4 if self.side_by_side else self.width - 4)
        x = max(4.0, min(max_x, x))
        y = max(44.0, min(float(self.height - 44), y))
        return (x, y)

    def handle_mouse(
        self,
        event: int,
        x: int,
        y: int,
        flags: int = 0,
        param: object = None,
        *,
        timestamp: Optional[float] = None,
    ) -> None:
        """Process OpenCV mouse events (`LBUTTONDOWN`, `MOUSEMOVE`, `LBUTTONUP`)."""
        now = time.perf_counter() if timestamp is None else float(timestamp)
        self.cursor_xy = (float(x), float(y))

        if event == cv2.EVENT_LBUTTONDOWN:
            self._dragging = True
            self._snapped_during_drag = False
            self._active_in_right_pane = bool(self.side_by_side and x >= self.pane_width)
            norm_pt = self._normalize_to_draw_pane((float(x), float(y)))
            self.active_points = [norm_pt]
            self._dwell_anchor = norm_pt
            self._dwell_start_sec = now
            self._dwell_elapsed_sec = 0.0
            self._stroke_travel_px = 0.0
            return

        if event == cv2.EVENT_MOUSEMOVE and self._dragging:
            if self._snapped_during_drag:
                return
            norm_pt = self._normalize_to_draw_pane((float(x), float(y)))
            if self.active_points:
                prev = self.active_points[-1]
                step = math.hypot(norm_pt[0] - prev[0], norm_pt[1] - prev[1])
                self._stroke_travel_px += step
            self.active_points.append(norm_pt)

            if self._dwell_anchor is None:
                self._dwell_anchor = norm_pt
                self._dwell_start_sec = now
                self._dwell_elapsed_sec = 0.0
            else:
                drift = math.hypot(
                    norm_pt[0] - self._dwell_anchor[0],
                    norm_pt[1] - self._dwell_anchor[1],
                )
                if drift > self.hold_radius_px:
                    self._dwell_anchor = norm_pt
                    self._dwell_start_sec = now
                    self._dwell_elapsed_sec = 0.0
            self.tick(now)
            return

        if event == cv2.EVENT_LBUTTONUP and self._dragging:
            self._dragging = False
            if not self._snapped_during_drag and len(self.active_points) >= 2:
                if self.classify_on_release:
                    self._commit_active_stroke(trigger_label="RELEASE")
                else:
                    self._commit_raw_unclassified()
            self.active_points = []
            self._dwell_anchor = None
            self._dwell_start_sec = None
            self._dwell_elapsed_sec = 0.0

    def tick(self, timestamp: Optional[float] = None) -> bool:
        """Advance stationary Hold-to-Snap timer (`s`); returns `True` if a snap just fired."""
        if not self._dragging or self._snapped_during_drag or len(self.active_points) < 5:
            return False
        if self._stroke_travel_px < self.preprocessor.min_arc_length_px:
            return False

        now = time.perf_counter() if timestamp is None else float(timestamp)
        if self._dwell_start_sec is None:
            self._dwell_start_sec = now
            self._dwell_elapsed_sec = 0.0
            return False

        self._dwell_elapsed_sec = max(0.0, now - self._dwell_start_sec)
        if self._dwell_elapsed_sec >= self.hold_duration_sec:
            # Append simulated stationary hold samples when mouse remained motionless
            # without emitting intermediate MOUSEMOVE events, exercising tail-trimming.
            if self.active_points:
                end_pt = self.active_points[-1]
                while len(self.active_points) < 20:
                    self.active_points.append(end_pt)
            self._commit_active_stroke(trigger_label=f"HOLD {self.hold_duration_sec:.2f}s")
            self._snapped_during_drag = True
            self.active_points = []
            self._dwell_elapsed_sec = 0.0
            return True
        return False

    def _evaluate_points(
        self,
        raw_pts: Sequence[Tuple[float, float]],
    ) -> Tuple[PreprocessedStroke, ShapeFitResult, float, ShapeDebugInfo]:
        """Run `StrokePreprocessor` + `ShapeRecognizer` with debug telemetry."""
        t0 = time.perf_counter_ns()
        pre = self.preprocessor.preprocess(raw_pts)
        fit, dbg = self.recognizer.recognize_preprocessed_with_debug(pre, _start_ns=t0)
        elapsed_ms = dbg.latency_ms
        return pre, fit, elapsed_ms, dbg

    def _commit_active_stroke(self, trigger_label: str) -> None:
        """Evaluate `self.active_points` and append a `SandboxStrokeRecord`."""
        pts_copy = list(self.active_points)
        pre, fit, elapsed_ms, dbg = self._evaluate_points(pts_copy)
        self.records.append(
            SandboxStrokeRecord(
                raw_points=pts_copy,
                color_bgr=PALETTE[self.color_name],
                thickness=self.brush_size,
                preprocessed=pre,
                fit=fit,
                trigger_label=trigger_label,
                latency_ms=elapsed_ms,
                debug_info=dbg,
            )
        )

    def _commit_raw_unclassified(self) -> None:
        """Store a released stroke without snapping when strict Hold-Only mode is enabled."""
        pts_copy = list(self.active_points)
        pre = self.preprocessor.preprocess(pts_copy)
        self.records.append(
            SandboxStrokeRecord(
                raw_points=pts_copy,
                color_bgr=PALETTE[self.color_name],
                thickness=self.brush_size,
                preprocessed=pre,
                fit=ShapeFitResult(shape_type=ShapeType.NONE, confidence=0.0),
                trigger_label="NO-HOLD (RAW)",
                latency_ms=0.0,
                debug_info=None,
            )
        )

    def reclassify_history(self) -> None:
        """Re-evaluate all recorded strokes after threshold or ML tuning."""
        for rec in self.records:
            if rec.trigger_label == "NO-HOLD (RAW)":
                continue
            pre, fit, elapsed_ms, dbg = self._evaluate_points(rec.raw_points)
            rec.preprocessed = pre
            rec.fit = fit
            rec.latency_ms = elapsed_ms
            rec.debug_info = dbg

    def inject_synthetic_sample(self) -> SandboxStrokeRecord:
        """Generate and classify a noisy synthetic shape or scribble for instant visual check."""
        cx = float(self.pane_width // 2 if self.side_by_side else self.width // 2)
        cy = float(self.height // 2 + 10)
        scale = min(cx * 0.58, float(self.height) * 0.28)
        kind = self._sample_idx % 7
        self._sample_idx += 1

        if kind == 0:  # Diagonal noisy Line
            t = np.linspace(0.0, 1.0, 55)
            pts = np.column_stack((cx - scale + 2.0 * scale * t, cy - 0.5 * scale + scale * t))
        elif kind == 1:  # Noisy Circle with gap
            th = np.deg2rad(np.linspace(0.0, 342.0, 85))
            pts = np.column_stack((cx + 0.85 * scale * np.cos(th), cy + 0.85 * scale * np.sin(th)))
        elif kind == 2:  # Tilted Ellipse
            th = np.deg2rad(np.linspace(0.0, 350.0, 90))
            rad = math.radians(32.0)
            c, s = math.cos(rad), math.sin(rad)
            ex, ey = 1.05 * scale * np.cos(th), 0.52 * scale * np.sin(th)
            pts = np.column_stack((cx + c * ex - s * ey, cy + s * ex + c * ey))
        elif kind == 3:  # Rotated Equilateral Triangle
            verts = [(cx - 0.85 * scale, cy + 0.65 * scale), (cx + 0.85 * scale, cy + 0.65 * scale), (cx, cy - 0.85 * scale)]
            pts = np.vstack([np.linspace(verts[i], verts[(i + 1) % 3], 25) for i in range(3)])
        elif kind == 4:  # Nearly Square tilted 6 deg (< 10 deg -> snaps Square!)
            w, h = 0.80 * scale, 0.75 * scale
            verts = [(cx - w, cy - h), (cx + w, cy - h), (cx + w, cy + h), (cx - w, cy + h)]
            raw_sq = np.vstack([np.linspace(verts[i], verts[(i + 1) % 4], 22) for i in range(4)])
            rad = math.radians(6.0)
            c, s = math.cos(rad), math.sin(rad)
            d = raw_sq - np.array([cx, cy])
            pts = np.array([cx, cy]) + np.column_stack((c * d[:, 0] - s * d[:, 1], s * d[:, 0] + c * d[:, 1]))
        elif kind == 5:  # Rotated 2:1 Rectangle (28 deg)
            w, h = 1.05 * scale, 0.52 * scale
            verts = [(cx - w, cy - h), (cx + w, cy - h), (cx + w, cy + h), (cx - w, cy + h)]
            raw_rc = np.vstack([np.linspace(verts[i], verts[(i + 1) % 4], 22) for i in range(4)])
            rad = math.radians(28.0)
            c, s = math.cos(rad), math.sin(rad)
            d = raw_rc - np.array([cx, cy])
            pts = np.array([cx, cy]) + np.column_stack((c * d[:, 0] - s * d[:, 1], s * d[:, 0] + c * d[:, 1]))
        else:  # Negative Figure-8 Scribble -> ShapeType.NONE
            th = np.linspace(0.0, 2.0 * math.pi, 100)
            pts = np.column_stack((cx + 0.65 * scale * np.sin(th), cy + 0.90 * scale * np.sin(th) * np.cos(th)))

        noisy = pts + self._rng.normal(0.0, 2.2, size=pts.shape)
        tail = noisy[-1] + self._rng.normal(0.0, 1.8, size=(30, 2))
        full = [(float(px), float(py)) for px, py in np.vstack((noisy, tail))]
        pre, fit, elapsed_ms, dbg = self._evaluate_points(full)
        record = SandboxStrokeRecord(
            raw_points=full,
            color_bgr=PALETTE[self.color_name],
            thickness=self.brush_size,
            preprocessed=pre,
            fit=fit,
            trigger_label="SYNTHETIC [N]",
            latency_ms=elapsed_ms,
            debug_info=dbg,
        )
        self.records.append(record)
        return record

    def handle_key(self, key: int) -> bool:
        """Handle keyboard shortcut (`cv2.waitKey(16) & 0xFF`); returns `False` to exit."""
        if key in (27, ord("q"), ord("Q")):
            return False
        if key == ord("["):
            new_c = max(0.50, round(self.recognizer.min_confidence - 0.02, 2))
            self.recognizer.min_confidence = new_c
            self.reclassify_history()
        elif key == ord("]"):
            new_c = min(0.95, round(self.recognizer.min_confidence + 0.02, 2))
            self.recognizer.min_confidence = new_c
            self.reclassify_history()
        elif key in (ord("-"), ord("_")):
            new_a = max(0.70, round(self.recognizer.circle_aspect_threshold - 0.02, 2))
            self.recognizer.circle_aspect_threshold = new_a
            self.reclassify_history()
        elif key in (ord("+"), ord("=")):
            new_a = min(0.98, round(self.recognizer.circle_aspect_threshold + 0.02, 2))
            self.recognizer.circle_aspect_threshold = new_a
            self.reclassify_history()
        elif key in (ord("v"), ord("V")):
            self.side_by_side = not self.side_by_side
        elif key in (ord("h"), ord("H")):
            self.classify_on_release = not self.classify_on_release
        elif key in (ord("d"), ord("D")):
            self.show_debug_points = not self.show_debug_points
        elif key in (ord("m"), ord("M")):
            if self.recognizer.ml_classifier is None:
                self.recognizer.ml_classifier = ShapeMLClassifier()
                self.recognizer.use_ml_classifier = True
            else:
                self.recognizer.ml_classifier = None
                self.recognizer.use_ml_classifier = False
            self.reclassify_history()
        elif key == ord(","):
            self.recognizer.ml_weight = max(0.0, round(self.recognizer.ml_weight - 0.05, 2))
            self.reclassify_history()
        elif key == ord("."):
            self.recognizer.ml_weight = min(0.60, round(self.recognizer.ml_weight + 0.05, 2))
            self.reclassify_history()
        elif key in (ord("n"), ord("N")):
            self.inject_synthetic_sample()
        elif key in (ord("z"), ord("Z")):
            if self.records:
                self.records.pop()
        elif key in (ord("c"), ord("C")):
            self.records.clear()
            self.active_points = []
        elif ord("1") <= key <= ord("7"):
            self.color_name = COLOR_ORDER[key - ord("1")]
        return True

    def render_frame(self) -> np.ndarray:
        """Render the full `(H, W, 3)` BGR uint8 sandbox view with HUD and dwell telemetry."""
        frame = (self._bg_side_by_side if self.side_by_side else self._bg_overlay).copy()
        right_offset = float(self.pane_width) if self.side_by_side else 0.0

        # Render committed stroke records
        for idx, rec in enumerate(self.records):
            is_latest = idx == len(self.records) - 1
            raw_arr = np.asarray(rec.raw_points, dtype=np.float64)
            if raw_arr.shape[0] >= 2:
                raw_color = (
                    rec.color_bgr
                    if self.side_by_side
                    else tuple(max(45, c // 2) for c in rec.color_bgr)
                )
                raw_poly = np.rint(raw_arr).astype(np.int32).reshape((-1, 1, 2))
                cv2.polylines(
                    frame,
                    [raw_poly],
                    isClosed=False,
                    color=raw_color,
                    thickness=max(2, rec.thickness - 1),
                    lineType=cv2.LINE_AA,
                )

                # Faint raw ghost on right pane for visual alignment inspection
                if self.side_by_side:
                    ghost = raw_arr.copy()
                    ghost[:, 0] += right_offset
                    ghost_poly = np.rint(ghost).astype(np.int32).reshape((-1, 1, 2))
                    cv2.polylines(
                        frame,
                        [ghost_poly],
                        isClosed=False,
                        color=(62, 68, 80),
                        thickness=1,
                        lineType=cv2.LINE_AA,
                    )

            if self.show_debug_points and is_latest and rec.preprocessed.is_valid:
                for px, py in rec.preprocessed.points:
                    cv2.circle(
                        frame,
                        (int(round(px)), int(round(py))),
                        2,
                        (255, 240, 120),
                        -1,
                        lineType=cv2.LINE_AA,
                    )
                if rec.preprocessed.trimmed_tail_count > 0:
                    n_trim = rec.preprocessed.trimmed_tail_count
                    for tx, ty in rec.raw_points[-n_trim:]:
                        cv2.circle(
                            frame,
                            (int(round(tx)), int(round(ty))),
                            2,
                            (0, 130, 255),
                            -1,
                            lineType=cv2.LINE_AA,
                        )

            if rec.fit.is_valid:
                _draw_snapped_shape(
                    frame,
                    rec.fit,
                    rec.color_bgr,
                    rec.thickness + 1,
                    offset_x=right_offset,
                )
            elif self.side_by_side and raw_arr.shape[0] >= 1:
                # Subtle X marker on right pane for rejected scribbles
                mx = int(round(float(raw_arr[:, 0].mean()) + right_offset))
                my = int(round(float(raw_arr[:, 1].mean())))
                cv2.putText(
                    frame,
                    "NONE (Scribble / Handwriting)",
                    (max(self.pane_width + 12, mx - 115), my),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.50,
                    (90, 100, 235),
                    1,
                    cv2.LINE_AA,
                )

        # Render in-progress active freehand stroke + live 0.55 s Hold-to-Snap dwell ring
        if len(self.active_points) >= 2:
            act_arr = np.asarray(self.active_points, dtype=np.float64)
            act_poly = np.rint(act_arr).astype(np.int32).reshape((-1, 1, 2))
            cv2.polylines(
                frame,
                [act_poly],
                isClosed=False,
                color=PALETTE[self.color_name],
                thickness=self.brush_size,
                lineType=cv2.LINE_AA,
            )

        if self._dragging and self.active_points and self._dwell_elapsed_sec >= 0.06:
            progress = min(1.0, self._dwell_elapsed_sec / self.hold_duration_sec)
            ax, ay = self.active_points[-1]
            center_i = (int(round(ax)), int(round(ay)))
            cv2.circle(frame, center_i, 20, (70, 80, 95), 2, lineType=cv2.LINE_AA)
            cv2.ellipse(
                frame,
                center_i,
                (20, 20),
                -90.0,
                0.0,
                360.0 * progress,
                (80, 245, 160),
                3,
                lineType=cv2.LINE_AA,
            )

        self._draw_hud(frame)
        return frame

    def _draw_hud(self, frame: np.ndarray) -> None:
        """Render dynamic telemetry header and confidence gauge onto pre-rendered backdrop."""
        trig_mode = "HOLD+REL" if self.classify_on_release else "HOLD-ONLY"
        view_mode = "SPLIT" if self.side_by_side else "OVERLAY"
        ml_mode = (
            f"HYBRID(w={self.recognizer.ml_weight:.2f})"
            if (self.recognizer.ml_classifier is not None and self.recognizer.ml_weight > 0.0)
            else "PURE-GEOM"
        )
        header = (
            f"Dev 3 Auto-Shape | {view_mode} | {trig_mode} | {ml_mode} [M ,/.] | "
            f"min_conf [/]: {self.recognizer.min_confidence:.2f} | "
            f"circle -/+: {self.recognizer.circle_aspect_threshold:.2f} | "
            f"Debug [D]: {'ON' if self.show_debug_points else 'OFF'}"
        )
        cv2.putText(
            frame,
            header,
            (12, 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (230, 235, 245),
            1,
            cv2.LINE_AA,
        )

        # Latest classification telemetry card
        if self.records:
            last = self.records[-1]
            shape_label = last.fit.shape_type.value
            if _is_equal_side_square(last.fit):
                shape_label = "RECTANGLE [SQUARE]"
            badge_color = (75, 230, 135) if last.fit.is_valid else (85, 95, 235)
            topo = last.preprocessed.topology.value if last.preprocessed.is_valid else "INVALID"
            info = (
                f"Last: {shape_label} | conf={last.fit.confidence:.3f} | "
                f"{last.latency_ms:.2f} ms | topo={topo} | "
                f"trimmed_tail={last.preprocessed.trimmed_tail_count} | via {last.trigger_label}"
            )
            card_x = self.pane_width + 14 if self.side_by_side else 14
            cv2.rectangle(frame, (card_x, 78), (min(self.width - 14, card_x + 600), 130), (20, 22, 28), -1)
            cv2.rectangle(frame, (card_x, 78), (min(self.width - 14, card_x + 600), 130), badge_color, 1)
            cv2.putText(
                frame,
                info,
                (card_x + 10, 99),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.44,
                badge_color,
                1,
                cv2.LINE_AA,
            )

            # Confidence bar with threshold tick
            bar_x, bar_y, bar_w, bar_h = card_x + 10, 110, 260, 10
            cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (48, 52, 64), -1)
            fill_w = int(round(bar_w * max(0.0, min(1.0, last.fit.confidence))))
            if fill_w > 0:
                cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), badge_color, -1)
            th_x = bar_x + int(round(bar_w * self.recognizer.min_confidence))
            cv2.line(frame, (th_x, bar_y - 3), (th_x, bar_y + bar_h + 3), (255, 255, 255), 2)

            if self.show_debug_points:
                draw_shape_debug_card(
                    frame,
                    last.debug_info,
                    anchor="bottom_right",
                    bottom_inset=42,
                    margin=14,
                )
        elif self.show_debug_points:
            draw_shape_debug_card(
                frame,
                None,
                anchor="bottom_right",
                bottom_inset=42,
                margin=14,
            )


def _run_headless_self_test(app: ShapesDemoApp) -> int:
    """Execute a deterministic camera- and display-free smoke verification of `ShapesDemoApp`."""
    # 1. Simulate freehand circle drag followed by a 0.60 s Hold-to-Snap stationary pause
    cx, cy, r = 300.0, 360.0, 95.0
    t_now = 10.0
    app.handle_mouse(cv2.EVENT_LBUTTONDOWN, int(cx + r), int(cy), timestamp=t_now)
    for step_i in range(1, 65):
        t_now += 0.012
        ang = 2.0 * math.pi * (step_i / 64.0)
        px = int(round(cx + r * math.cos(ang)))
        py = int(round(cy + r * math.sin(ang)))
        app.handle_mouse(cv2.EVENT_MOUSEMOVE, px, py, timestamp=t_now)

    # Hold stationary >= 0.55 s
    snapped = app.tick(t_now + app.hold_duration_sec + 0.05)
    app.handle_mouse(cv2.EVENT_LBUTTONUP, int(cx + r), int(cy), timestamp=t_now + 0.65)
    if not snapped or not app.records or app.records[-1].fit.shape_type != ShapeType.CIRCLE:
        return 1

    # 2. Exercise sample generator, threshold tuning, view toggle, and frame rendering
    app.handle_key(ord("n"))
    app.handle_key(ord("["))
    app.handle_key(ord("]"))
    frame_split = app.render_frame()
    app.handle_key(ord("v"))
    frame_overlay = app.render_frame()
    if frame_split.shape != (app.height, app.width, 3) or frame_overlay.shape != (app.height, app.width, 3):
        return 1
    print(
        f"[OK] ShapesDemoApp headless self-test passed "
        f"(records={len(app.records)}, last={app.records[-1].fit.shape_type.value}, "
        f"conf={app.records[-1].fit.confidence:.3f})."
    )
    return 0


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse CLI options for `python -m src.shapes.demo`."""
    parser = argparse.ArgumentParser(
        description="Interactive OpenCV Mouse Sandbox for Dev 3 Auto-Shape Recognition ([T14])."
    )
    parser.add_argument("--width", type=int, default=1280, help="Canvas width in pixels (default: 1280)")
    parser.add_argument("--height", type=int, default=720, help="Canvas height in pixels (default: 720)")
    parser.add_argument(
        "--hold-sec",
        type=float,
        default=0.55,
        help="Stationary Hold-to-Snap duration in seconds (default: 0.55)",
    )
    parser.add_argument(
        "--min-confidence",
        type=float,
        default=0.75,
        help="Initial recognition confidence threshold in (0, 1] (default: 0.75)",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run a headless non-interactive self-test and exit 0",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Entry point for `python -m src.shapes.demo`."""
    args = parse_args(argv)
    app = ShapesDemoApp(
        width=args.width,
        height=args.height,
        hold_duration_sec=args.hold_sec,
        min_confidence=args.min_confidence,
    )
    if args.self_test:
        return _run_headless_self_test(app)

    win_name = "AirBlackboard v2 - Dev 3 Auto-Shape Mouse Sandbox"
    cv2.namedWindow(win_name, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(win_name, app.handle_mouse)

    try:
        while True:
            app.tick()
            cv2.imshow(win_name, app.render_frame())
            if not app.handle_key(cv2.waitKey(16) & 0xFF):
                break
    finally:
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
