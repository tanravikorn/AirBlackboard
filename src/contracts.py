"""
contracts.py - Shared Data Contracts, Enums, and Module Protocols for AirBlackboard v2.

LOCKED DAY-1 FOUNDATION:
This file defines the strict cross-module boundary for the Contract-First Modular Monolith.
All 4 feature modules (tracking, scene, shapes, ui/capture/face) communicate exclusively
through these data types and protocols so developers and AI agents can work in parallel
with zero merge conflicts.

Rules:
- Keep ZERO business logic and ZERO heavy runtime imports (no MediaPipe, OpenCV, or Pillow).
- Any breaking modification here must be agreed upon by the team and merged to `main` first.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Any, Dict, List, Optional, Protocol, Tuple, runtime_checkable

import numpy as np


# ---------------------------------------------------------------------------
# Shared Constants (Hand Topology & Drawing Palette)
# ---------------------------------------------------------------------------

# MediaPipe 21 Hand Landmark Indices
WRIST: int = 0
THUMB_CMC: int = 1
THUMB_MCP: int = 2
THUMB_IP: int = 3
THUMB_TIP: int = 4
INDEX_MCP: int = 5
INDEX_PIP: int = 6
INDEX_DIP: int = 7
INDEX_TIP: int = 8
MIDDLE_MCP: int = 9
MIDDLE_PIP: int = 10
MIDDLE_DIP: int = 11
MIDDLE_TIP: int = 12
RING_MCP: int = 13
RING_PIP: int = 14
RING_DIP: int = 15
RING_TIP: int = 16
PINKY_MCP: int = 17
PINKY_PIP: int = 18
PINKY_DIP: int = 19
PINKY_TIP: int = 20

HAND_CONNECTIONS: Tuple[Tuple[int, int], ...] = (
    # Thumb
    (0, 1), (1, 2), (2, 3), (3, 4),
    # Index
    (0, 5), (5, 6), (6, 7), (7, 8),
    # Middle
    (5, 9), (9, 10), (10, 11), (11, 12),
    # Ring
    (9, 13), (13, 14), (14, 15), (15, 16),
    # Pinky
    (13, 17), (17, 18), (18, 19), (19, 20),
    # Palm base
    (0, 17),
)

# Color presets in OpenCV BGR format
PALETTE: Dict[str, Tuple[int, int, int]] = {
    "cyan": (255, 230, 0),
    "green": (50, 230, 80),
    "yellow": (0, 220, 255),
    "magenta": (220, 40, 255),
    "orange": (0, 140, 255),
    "red": (40, 40, 240),
    "blue": (240, 120, 30),
    "white": (255, 255, 255),
    "black": (0, 0, 0),
    "eraser": (0, 0, 0),
}

# Ordered 8 toolbar colors mapped to hotkeys 1-8
COLOR_ORDER: Tuple[str, ...] = (
    "cyan",
    "green",
    "yellow",
    "magenta",
    "red",
    "blue",
    "white",
    "black",
)


# ---------------------------------------------------------------------------
# Core Enums
# ---------------------------------------------------------------------------

class ToolType(Enum):
    """Active user interaction tool."""

    PEN = "PEN"
    ERASER = "ERASER"
    LASSO = "LASSO"


class CanvasMode(Enum):
    """Display composition mode."""

    OVERLAY = "OVERLAY"          # Vector drawings blended over mirrored camera feed
    SPLIT = "SPLIT"              # Side-by-side: camera left, clean canvas right
    FULL_CANVAS = "FULL_CANVAS"  # Pure digital blackboard surface


class PinchState(Enum):
    """Schmitt-trigger pinch state machine output."""

    HOVER = "HOVER"           # Fingers apart; cursor hovering
    PINCH_START = "START"     # Transitioned into pinch on this frame (pen down)
    PINCHING = "PINCHING"     # Sustained pinch (pen down)
    PINCH_STOP = "STOP"       # Transitioned out of pinch on this frame (pen up)


class TrackingStatus(Enum):
    """Predict-Correct estimator state for telemetry and HUD badges."""

    MEASURED = "MEASURED"   # Updated with a valid MediaPipe measurement
    COASTING = "COASTING"   # Predicted only (short-term occlusion, <= max_coast_frames)
    GATED = "GATED"         # Measurement rejected as outlier spike; using prediction
    LOST = "LOST"           # Hand lost beyond coasting budget


class TrackerMode(Enum):
    """Live-switchable landmark estimation backend."""

    KALMAN = "KALMAN"       # Vectorized 21-landmark Predict-Correct Kalman filter
    ONE_EURO = "ONE_EURO"   # Legacy adaptive 1-Euro filter (for A/B comparison)
    RAW = "RAW"             # Unfiltered raw MediaPipe detections


class ShapeType(Enum):
    """Geometric primitives supported by GoodNotes Hold-to-Snap."""

    NONE = "NONE"
    LINE = "LINE"
    TRIANGLE = "TRIANGLE"
    RECTANGLE = "RECTANGLE"
    CIRCLE = "CIRCLE"
    ELLIPSE = "ELLIPSE"


class ResizeHandle(Enum):
    """Hit-test targets on a Lasso SelectionBox."""

    NONE = "NONE"
    MOVE = "MOVE"       # Inside bounding box -> translate selected elements
    TL = "TL"           # Top-Left resize corner
    TR = "TR"           # Top-Right resize corner
    BL = "BL"           # Bottom-Left resize corner
    BR = "BR"           # Bottom-Right resize corner
    DELETE = "DELETE"   # Delete ('x') button attached to SelectionBox


class UIActionType(Enum):
    """Commands emitted by Air-Toolbar or keyboard bindings to run.py."""

    SET_COLOR = "SET_COLOR"
    SET_TOOL = "SET_TOOL"
    BRUSH_INC = "BRUSH_INC"
    BRUSH_DEC = "BRUSH_DEC"
    TOGGLE_AUTO_SHAPE = "TOGGLE_AUTO_SHAPE"
    TOGGLE_FACE_EMOJI = "TOGGLE_FACE_EMOJI"
    TOGGLE_CANVAS_MODE = "TOGGLE_CANVAS_MODE"
    CYCLE_TRACKER_MODE = "CYCLE_TRACKER_MODE"
    TOGGLE_DEBUG_OVERLAY = "TOGGLE_DEBUG_OVERLAY"
    UNDO = "UNDO"
    REDO = "REDO"
    CLEAR = "CLEAR"
    CAPTURE_SAVE = "CAPTURE_SAVE"


# ---------------------------------------------------------------------------
# Cross-Module Data Contracts (Dataclasses & Structural Protocols)
# ---------------------------------------------------------------------------

@runtime_checkable
class HandPoseProtocol(Protocol):
    """
    Structural contract satisfied by both legacy `src.hand_detector.Hand3DPose`
    and Dev 1's refactored `src.tracking.kinematics.Hand3DPose`.
    """

    handedness: str
    confidence: float
    landmarks_2d: np.ndarray        # (21, 3) normalized [x, y, z]
    landmarks_pixel: np.ndarray     # (21, 2) screen pixels [u, v]
    world_landmarks_3d: np.ndarray  # (21, 3) metric coordinates [X, Y, Z] in meters
    thumb_tip_3d: np.ndarray
    index_tip_3d: np.ndarray
    middle_tip_3d: np.ndarray
    thumb_tip_2d: np.ndarray
    index_tip_2d: np.ndarray
    middle_tip_2d: np.ndarray
    ref_scale: float
    basis_x: np.ndarray
    basis_y: np.ndarray
    basis_z: np.ndarray
    pitch_deg: float
    yaw_deg: float
    roll_deg: float


@dataclass
class HandTrackingFrame:
    """
    Unified per-frame output produced by Dev 1 (`TrackingPipeline`) and consumed
    by `run.py`, Dev 2 (`SceneManager`), Dev 3 (`SnapController`), and Dev 4 (`UI`).
    """

    timestamp: float
    pose: Optional[HandPoseProtocol]
    pinch_state: PinchState
    cursor_xy: Optional[Tuple[float, float]]           # Active cursor in pixels (x, y)
    pinch_progress: float                              # 0.0 (open) .. 1.0 (pinched)
    is_eraser_gesture: bool                            # Thumb + Middle instant eraser
    tracking_status: TrackingStatus
    tracker_mode: TrackerMode
    predicted_cursor_xy: Optional[Tuple[float, float]] = None  # Kalman prior (px) for Debug HUD
    measured_cursor_xy: Optional[Tuple[float, float]] = None   # Raw MediaPipe (px) for Debug HUD
    dwell_duration_sec: float = 0.0                    # Stationary pinch hold duration (s)
    pinch_dist_3d_m: float = 0.0                       # 3D Euclidean tip distance (meters)
    pinch_ratio: float = 0.0                           # Dimensionless dist_3d / palm_scale


@dataclass
class ShapeFitResult:
    """
    Geometric classification output produced by Dev 3 (`ShapeRecognizer`)
    and consumed by Dev 2 (`SceneManager`) to replace raw strokes with crisp vectors.
    """

    shape_type: ShapeType
    confidence: float                                  # 0.0 .. 1.0
    vertices: Optional[List[Tuple[float, float]]] = None  # LINE (2 pts), TRIANGLE (3), RECTANGLE (4)
    center: Optional[Tuple[float, float]] = None       # CIRCLE / ELLIPSE center (px)
    axes: Optional[Tuple[float, float]] = None         # (rx, ry) semi-axes in pixels
    angle_deg: float = 0.0                             # Orientation angle in degrees

    @property
    def is_valid(self) -> bool:
        """True when a recognizable geometric shape was confidently matched."""
        return self.shape_type != ShapeType.NONE and self.confidence > 0.0


@dataclass
class SelectionBox:
    """
    Bounding box and 1-hand manipulation handles for Lasso-selected elements.
    Coordinates are in pixel space with (x1, y1) top-left and (x2, y2) bottom-right.
    """

    element_ids: List[str]
    x1: float
    y1: float
    x2: float
    y2: float
    handle_radius: float = 16.0
    delete_btn_size: float = 28.0

    def __post_init__(self) -> None:
        if self.x1 > self.x2:
            self.x1, self.x2 = self.x2, self.x1
        if self.y1 > self.y2:
            self.y1, self.y2 = self.y2, self.y1

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    @property
    def center(self) -> Tuple[float, float]:
        return ((self.x1 + self.x2) * 0.5, (self.y1 + self.y2) * 0.5)

    def corner_handles(self) -> Dict[ResizeHandle, Tuple[float, float]]:
        """Return pixel coordinates of the 4 corner resize handles."""
        return {
            ResizeHandle.TL: (self.x1, self.y1),
            ResizeHandle.TR: (self.x2, self.y1),
            ResizeHandle.BL: (self.x1, self.y2),
            ResizeHandle.BR: (self.x2, self.y2),
        }

    def delete_button_rect(self) -> Tuple[float, float, float, float]:
        """Return (x1, y1, x2, y2) for the Delete ('x') button above top-right corner."""
        size = self.delete_btn_size
        offset = self.handle_radius + 8.0
        cx = self.x2 + offset
        cy = self.y1 - offset
        half = size * 0.5
        return (cx - half, cy - half, cx + half, cy + half)

    def hit_test(self, pt: Tuple[float, float]) -> ResizeHandle:
        """
        Determine which manipulation handle (if any) a cursor point hits.
        Priority: DELETE -> 4 Corner Resize Handles -> Interior MOVE -> NONE.
        """
        px, py = float(pt[0]), float(pt[1])

        # 1. Delete button has highest priority
        dx1, dy1, dx2, dy2 = self.delete_button_rect()
        if dx1 <= px <= dx2 and dy1 <= py <= dy2:
            return ResizeHandle.DELETE

        # 2. Corner resize handles (circular hit radius)
        r_sq = self.handle_radius * self.handle_radius
        for handle, (hx, hy) in self.corner_handles().items():
            if (px - hx) ** 2 + (py - hy) ** 2 <= r_sq:
                return handle

        # 3. Interior drag region -> Move
        if self.x1 <= px <= self.x2 and self.y1 <= py <= self.y2:
            return ResizeHandle.MOVE

        return ResizeHandle.NONE


@dataclass
class FaceEmojiState:
    """
    Output of Dev 4's optional MediaPipe FaceLandmarker Blendshapes plugin.
    """

    detected: bool
    bbox: Optional[Tuple[int, int, int, int]] = None   # (x1, y1, x2, y2) px
    center_xy: Optional[Tuple[float, float]] = None    # Face anchor center (px)
    face_size_px: float = 0.0                          # Characteristic face width/height (px)
    roll_deg: float = 0.0                              # Head tilt roll angle (degrees)
    expression: str = "neutral"                        # e.g., smile, surprise, wink, angry
    emoji_char: str = "🙂"                             # Unicode emoji character to render
    confidence: float = 0.0                            # Dominant expression score [0.0, 1.0]


@dataclass
class UIAction:
    """Single action emitted from the Air-Toolbar or keyboard shortcut layer."""

    action_type: UIActionType
    value: Optional[Any] = None


@dataclass
class AppStateSnapshot:
    """
    Read-only snapshot of current application state passed into Dev 4's Toolbar & HUD
    so rendering remains decoupled from SceneManager/TrackingPipeline internals.
    """

    active_tool: ToolType = ToolType.PEN
    active_color_name: str = "cyan"
    brush_size: int = 5
    eraser_size: int = 24
    canvas_mode: CanvasMode = CanvasMode.OVERLAY
    auto_shape_enabled: bool = True
    face_emoji_enabled: bool = False
    tracker_mode: TrackerMode = TrackerMode.KALMAN
    show_debug_overlay: bool = False
    can_undo: bool = False
    can_redo: bool = False
    selection_box: Optional[SelectionBox] = None
    lasso_points: List[Tuple[float, float]] = field(default_factory=list)
    countdown_remaining_sec: Optional[float] = None
    toast_message: Optional[str] = None


# ---------------------------------------------------------------------------
# Module Interface Protocols (Dependency Inversion for Parallel Work)
# ---------------------------------------------------------------------------

@runtime_checkable
class TrackingPipelineProtocol(Protocol):
    """Contract implemented by Dev 1 (`src/tracking/pipeline.py`)."""

    def process(self, frame_bgr: np.ndarray, timestamp: float) -> HandTrackingFrame:
        """Detect, estimate (Predict-Correct), and evaluate 3D pinch + dwell."""
        ...

    def set_mode(self, mode: TrackerMode) -> None:
        """Switch live between KALMAN, ONE_EURO, and RAW tracking modes."""
        ...

    def reset(self) -> None:
        """Clear filter states, coasting counters, and dwell timers."""
        ...

    def close(self) -> None:
        """Release underlying MediaPipe resources."""
        ...


@runtime_checkable
class ShapeRecognizerProtocol(Protocol):
    """Contract implemented by Dev 3 (`src/shapes/recognizer.py`)."""

    def recognize(self, points: List[Tuple[float, float]]) -> ShapeFitResult:
        """Classify a raw hand-drawn stroke into a geometric primitive or NONE."""
        ...


@runtime_checkable
class SceneManagerProtocol(Protocol):
    """Contract implemented by Dev 2 (`src/scene/scene_manager.py`)."""

    width: int
    height: int

    def start_stroke(
        self,
        pt: Tuple[float, float],
        color_bgr: Tuple[int, int, int],
        thickness: int,
    ) -> None:
        ...

    def continue_stroke(self, pt: Tuple[float, float]) -> None:
        ...

    def end_stroke(self) -> None:
        ...

    def erase_at(self, pt: Tuple[float, float], radius: float) -> bool:
        ...

    def replace_active_with_shape(self, fit: ShapeFitResult) -> bool:
        ...

    def undo(self) -> bool:
        ...

    def redo(self) -> bool:
        ...

    def clear(self) -> None:
        ...

    def render_drawing_layer(self) -> np.ndarray:
        """Return BGRA uint8 drawing layer (H, W, 4) containing only vector elements."""
        ...

    def compose(self, camera_bgr: np.ndarray, mode: CanvasMode) -> np.ndarray:
        """Composite drawing layer onto camera feed according to CanvasMode."""
        ...


@runtime_checkable
class CaptureExporterProtocol(Protocol):
    """Contract implemented by Dev 4 (`src/capture/exporter.py`)."""

    def compose_clean_frame(
        self,
        camera_bgr: np.ndarray,
        drawing_bgra: np.ndarray,
        emoji_layer_bgra: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Build clean composite BGR frame with ZERO toolbar, skeleton, or HUD."""
        ...

    def save_png(self, clean_bgr: np.ndarray, output_dir: str = "captures") -> str:
        """Write clean composite PNG to disk and return saved filepath."""
        ...


@runtime_checkable
class FaceEmojiProtocol(Protocol):
    """Contract implemented by Dev 4 (`src/face/face_emoji.py`)."""

    def process(self, frame_bgr: np.ndarray, timestamp: float) -> FaceEmojiState:
        """Analyze facial blendshapes and map to an emoji expression."""
        ...

    def render(self, frame_bgr: np.ndarray, state: FaceEmojiState) -> np.ndarray:
        """Render the emoji onto a copy or BGRA overlay layer."""
        ...

    def close(self) -> None:
        """Release MediaPipe FaceLandmarker resources."""
        ...


def clamp_unit(value: float) -> float:
    """Small pure helper to clamp normalized scalar metrics into [0.0, 1.0]."""
    if math.isnan(value):
        return 0.0
    return max(0.0, min(1.0, float(value)))
