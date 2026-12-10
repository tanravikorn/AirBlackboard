#!/usr/bin/env python3
"""
run.py - [T19] AirBlackboard v2 entry point (Dev 4 integration).

Wires the v2 modules together strictly through `src/contracts.py`:

    camera --> TrackingPipeline (Dev 1) --> HandTrackingFrame
           --> AirToolbar.update()  -> UIAction -> AirBlackboardApp.apply_action()
           --> PEN: SceneManager stroke + SnapController Hold-to-Snap (Dev 2 / Dev 3)
               ERASER: SceneManager.erase_at()   LASSO: SceneManager.handle_lasso()
           --> FaceEmojiEngine (optional, every 2nd frame)
           --> CleanCaptureExporter (camera + drawing + emoji, never HUD)
           --> SceneManager.compose() -> emoji -> AirToolbar.draw() -> HUDOverlay.draw()

Usage:
    python run.py                         # webcam
    python run.py --demo                  # animated simulated hand, no camera / model
    python run.py --synthetic             # blank frames, no hand, no camera / model
    python run.py --demo --save-frames 10 # headless: write test_frame_XX.png and exit

Keys: 1-8 colour (8 = black), P pen, E eraser, L lasso, A auto-shape, F face emoji,
M tracker mode, D debug overlay, S save PNG, Z/Y undo/redo, +/- size, C clear,
T canvas mode, K skeleton, H help, R reconnect camera, Q/Esc quit.

Hand gestures: open palm -> fist = photo (3 s timer); open hand (5 fingers)
swipe left / right = undo / redo. Mouse: click toolbar buttons.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import os
import sys
import threading
import time
from typing import Callable, Dict, Optional, Tuple

import cv2
import numpy as np

from src.capture import (
    CaptureController,
    HandShape,
    PalmFistTrigger,
    PalmSwipeDetector,
    SwipeDirection,
    TriggerState,
    alpha_over,
)
from src.contracts import (
    COLOR_ORDER,
    PALETTE,
    AppStateSnapshot,
    CanvasMode,
    FaceEmojiState,
    HandTrackingFrame,
    PinchState,
    ToolType,
    TrackerMode,
    TrackingStatus,
    UIAction,
    UIActionType,
)
from src.scene import SceneManager
from src.shapes import SnapController, draw_shape_debug_card, format_shape_debug_line
from src.tracking import TrackingPipeline, TrackingPipelineConfig, generate_simulated_hand_pose
from src.ui import AirToolbar, HUDOverlay

WINDOW_NAME = "AirBlackboard v2"
CANVAS_MODES = (CanvasMode.OVERLAY, CanvasMode.SPLIT, CanvasMode.FULL_CANVAS)
TRACKER_MODES = (TrackerMode.KALMAN, TrackerMode.ONE_EURO, TrackerMode.RAW)
FACE_BACKENDS = ("blendshapes", "hsemotion", "hybrid")
_FACE_BACKEND_LABELS = {
    "blendshapes": "MediaPipe Blendshapes",
    "hsemotion": "HSEmotion (ONNX)",
    "hybrid": "Hybrid (MediaPipe + HSEmotion)",
}
BRUSH_RANGE = (1, 40)
BRUSH_STEP = 2
ERASER_RANGE = (8, 120)
ERASER_STEP = 6
_PEN_DOWN = (PinchState.PINCH_START, PinchState.PINCHING)


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AirBlackboard v2 - touchless 3D hand air canvas")
    parser.add_argument("--camera", type=int, default=0, help="Webcam device index (default: 0)")
    parser.add_argument("--width", type=int, default=1280, help="Camera width (default: 1280)")
    parser.add_argument("--height", type=int, default=720, help="Camera height (default: 720)")
    parser.add_argument("--model", type=str, default="models/hand_landmarker.task",
                        help="Path to hand landmarker model")
    parser.add_argument("--face-model", type=str, default="models/face_landmarker.task",
                        help="Path to optional face landmarker model")
    parser.add_argument("--face-backend", choices=list(FACE_BACKENDS), default="hybrid",
                        help="Face emotion backend: hybrid (default), blendshapes, or hsemotion")
    parser.add_argument("--hsemotion-model", type=str, default="models/enet_b0_8_best_vgaf.onnx",
                        help="Path to optional HSEmotion ONNX model")
    parser.add_argument("--no-flip", action="store_true", help="Do not mirror the camera feed")
    parser.add_argument("--tracker", choices=[m.value.lower() for m in TRACKER_MODES], default="kalman",
                        help="Initial tracker mode (default: kalman)")
    parser.add_argument("--min-cutoff", type=float, default=1.0, help="1-Euro min cutoff Hz (ONE_EURO mode)")
    parser.add_argument("--beta", type=float, default=0.015, help="1-Euro beta (ONE_EURO mode)")
    parser.add_argument("--face", action="store_true", help="Start with Face Emoji enabled")
    parser.add_argument("--no-gesture-capture", action="store_true",
                        help="Disable the open-palm -> fist photo gesture")
    parser.add_argument("--no-swipe", action="store_true",
                        help="Disable the open-hand swipe left/right -> undo/redo gesture")
    parser.add_argument("--debug", action="store_true", help="Start with Debug Overlay + Shape Debug Card enabled")
    parser.add_argument("--output-dir", type=str, default="captures", help="Clean Capture PNG folder")
    parser.add_argument("--synthetic", action="store_true", help="Blank frames, no hand (headless tests)")
    parser.add_argument("--demo", action="store_true", help="Animated simulated hand, no camera/model")
    parser.add_argument("--fps", type=float, default=60.0, help="Target framerate (default: 60)")
    parser.add_argument("--save-frames", type=int, default=0,
                        help="Save N display frames as test_frame_XX.png and exit")
    return parser.parse_args(argv)


# ---------------------------------------------------------------------------
# Camera
# ---------------------------------------------------------------------------

class ThreadedCamera:
    """
    Background capture thread so sensor reads never cap the render loop
    (60+ FPS); the latest frame is shared under a `threading.Lock`.
    """

    def __init__(self, cap: cv2.VideoCapture):
        self.cap = cap
        self.ret, self.frame = cap.read()
        self.running = True
        self.lock = threading.Lock()
        self.thread = threading.Thread(target=self._capture_loop, daemon=True)
        self.thread.start()

    def _capture_loop(self):
        while self.running:
            ret, frame = self.cap.read()
            if ret and frame is not None and frame.size > 0:
                with self.lock:
                    self.ret = ret
                    self.frame = frame
            else:
                time.sleep(0.005)

    def read(self):
        with self.lock:
            if self.frame is not None:
                return self.ret, self.frame.copy()
            return False, None

    def release(self):
        self.running = False
        if self.thread.is_alive():
            self.thread.join(timeout=0.3)
        self.cap.release()


def init_camera(camera_idx: int = 0, width: int = 1280, height: int = 720, target_fps: float = 60.0):
    """Open a webcam (AVFoundation on macOS), request 60 FPS and wrap it in ThreadedCamera."""
    backend = cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_ANY
    candidate_indices = [camera_idx] + [i for i in range(4) if i != camera_idx]

    for idx in candidate_indices:
        try:
            raw_cap = cv2.VideoCapture(idx, backend)
            if not raw_cap.isOpened():
                continue
            raw_cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            raw_cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            raw_cap.set(cv2.CAP_PROP_FPS, target_fps)

            frame = None
            for _ in range(5):  # warm-up so exposure settles
                ret, test_frame = raw_cap.read()
                if ret and test_frame is not None and test_frame.size > 0:
                    frame = test_frame
                    break
                time.sleep(0.04)

            if frame is None:
                raw_cap.release()
                continue
            actual_h, actual_w = frame.shape[:2]
            print(f"Camera initialized on index {idx} ({actual_w}x{actual_h} @ requested {target_fps:.0f} FPS)")
            return ThreadedCamera(raw_cap), idx, actual_w, actual_h
        except Exception:
            pass

    return None, -1, 0, 0


# ---------------------------------------------------------------------------
# Camera-free detectors for --demo / --synthetic (inject into TrackingPipeline)
# ---------------------------------------------------------------------------

class SimulatedHandDetector:
    """Feeds Dev 1's animated `generate_simulated_hand_pose` through the real pipeline."""

    def detect_primary(self, frame_bgr: np.ndarray, timestamp: Optional[float] = None):
        h, w = frame_bgr.shape[:2]
        return generate_simulated_hand_pose(float(timestamp or 0.0), w, h)

    def close(self) -> None:
        pass


class NoHandDetector:
    """Never detects a hand (headless --synthetic smoke runs)."""

    def detect_primary(self, frame_bgr: np.ndarray, timestamp: Optional[float] = None):
        return None

    def close(self) -> None:
        pass


# ---------------------------------------------------------------------------
# Application
# ---------------------------------------------------------------------------

def _make_face_engine(
    model_path: str,
    backend: str = "hybrid",
    hsemotion_model_path: str = "models/enet_b0_8_best_vgaf.onnx",
):
    from src.face import FaceEmojiEngine

    return FaceEmojiEngine(
        model_path=model_path,
        backend=backend,
        hsemotion_model_path=hsemotion_model_path,
    )


class AirBlackboardApp:
    """
    One frame of AirBlackboard v2: tracking -> toolbar -> scene/snap/lasso ->
    face emoji -> clean capture -> display composition. I/O free (no camera,
    window or keyboard polling), so it runs headless in tests.
    """

    def __init__(
        self,
        width: int,
        height: int,
        pipeline,
        *,
        output_dir: str = "captures",
        face_engine_factory: Optional[Callable[[], object]] = None,
        face_enabled: bool = False,
        face_backend: str = "hybrid",
        show_debug: bool = False,
        gesture_capture: bool = True,
        swipe_undo: bool = True,
        capture: Optional[CaptureController] = None,
    ) -> None:
        self.pipeline = pipeline
        self.scene = SceneManager(width, height)
        self.snap = SnapController(debug_enabled=show_debug)
        self.toolbar = AirToolbar(width, height)
        self.hud = HUDOverlay()
        self.capture = capture or CaptureController(output_dir=output_dir)
        self._face_factory = face_engine_factory
        self._face_engine = None
        self.face_state: FaceEmojiState = FaceEmojiState(detected=False)
        # Open palm, then fist -> 3 s Clean Capture countdown (same as toolbar Save).
        self.gesture_capture = bool(gesture_capture)
        self.palm_fist = PalmFistTrigger()
        # Open hand (5 fingers) swiped left / right -> Undo / Redo.
        self.swipe_undo = bool(swipe_undo)
        self.palm_swipe = PalmSwipeDetector()

        self.active_tool = ToolType.PEN
        self.color_name = COLOR_ORDER[0]
        self.brush_size = 5
        self.eraser_size = 24
        self.canvas_mode = CanvasMode.OVERLAY
        self.auto_shape = True
        self.face_enabled = False
        self.face_backend = face_backend
        self.show_debug = bool(show_debug)
        self._last_printed_shape_debug_seq = 0
        self.tracker_mode = getattr(pipeline, "mode", TrackerMode.KALMAN)

        self._pen_down = False
        self._down_tool: Optional[ToolType] = None
        self._last_pt: Optional[Tuple[float, float]] = None
        self.last_tracking: Optional[HandTrackingFrame] = None
        self.last_capture_path: Optional[str] = None
        if face_enabled:
            self.set_face_enabled(True)

    # ------------------------------------------------------------- snapshot
    def snapshot(self, now: float) -> AppStateSnapshot:
        return AppStateSnapshot(
            active_tool=self.active_tool,
            active_color_name=self.color_name,
            brush_size=self.brush_size,
            eraser_size=self.eraser_size,
            canvas_mode=self.canvas_mode,
            auto_shape_enabled=self.auto_shape,
            face_emoji_enabled=self.face_enabled,
            tracker_mode=self.tracker_mode,
            show_debug_overlay=self.show_debug,
            can_undo=self.scene.can_undo,
            can_redo=self.scene.can_redo,
            selection_box=self.scene.selection_box,
            lasso_points=self.scene.lasso_points,
            countdown_remaining_sec=self.capture.countdown_remaining(now),
            toast_message=self.capture.toast_message(now),
        )

    # -------------------------------------------------------------- actions
    def apply_action(self, action: UIAction, now: float) -> None:
        """Single dispatcher for toolbar UIActions and keyboard shortcuts."""
        t, v = action.action_type, action.value
        if t is UIActionType.SET_COLOR and v in PALETTE:
            self.color_name = v
            if self.active_tool is not ToolType.PEN:  # picking a colour means drawing
                self._set_tool(ToolType.PEN)
        elif t is UIActionType.SET_TOOL and isinstance(v, ToolType):
            self._set_tool(v)
        elif t is UIActionType.BRUSH_INC:
            self._resize_tool(+1)
        elif t is UIActionType.BRUSH_DEC:
            self._resize_tool(-1)
        elif t is UIActionType.TOGGLE_AUTO_SHAPE:
            self.auto_shape = not self.auto_shape
            self.snap.set_enabled(self.auto_shape)
        elif t is UIActionType.TOGGLE_FACE_EMOJI:
            self.set_face_enabled(not self.face_enabled, now)
        elif t is UIActionType.TOGGLE_CANVAS_MODE:
            self.canvas_mode = CANVAS_MODES[(CANVAS_MODES.index(self.canvas_mode) + 1) % len(CANVAS_MODES)]
        elif t is UIActionType.CYCLE_TRACKER_MODE:
            self.set_tracker_mode(TRACKER_MODES[(TRACKER_MODES.index(self.tracker_mode) + 1) % len(TRACKER_MODES)])
        elif t is UIActionType.TOGGLE_DEBUG_OVERLAY:
            self.show_debug = not self.show_debug
            self.snap.set_debug_enabled(self.show_debug)
        elif t is UIActionType.UNDO:
            self._finish_gesture()
            self.scene.undo()
        elif t is UIActionType.REDO:
            self._finish_gesture()
            self.scene.redo()
        elif t is UIActionType.CLEAR:
            self._finish_gesture()
            self.scene.clear()
        elif t is UIActionType.CAPTURE_SAVE:
            # Touchless: the toolbar Save starts the 3 s countdown so the hand can leave the frame.
            if v == "instant":
                self.capture.request_instant()
            else:
                self.capture.request(now)

    def _set_tool(self, tool: ToolType) -> None:
        if tool is self.active_tool:
            return
        self._finish_gesture()
        if tool is not ToolType.LASSO:
            self.scene.clear_selection()
        self.active_tool = tool

    def _resize_tool(self, direction: int) -> None:
        if self.active_tool is ToolType.ERASER:
            lo, hi = ERASER_RANGE
            self.eraser_size = int(min(max(self.eraser_size + direction * ERASER_STEP, lo), hi))
        else:
            lo, hi = BRUSH_RANGE
            self.brush_size = int(min(max(self.brush_size + direction * BRUSH_STEP, lo), hi))

    def set_tracker_mode(self, mode: TrackerMode) -> None:
        self._finish_gesture()
        if hasattr(self.pipeline, "set_mode"):
            self.pipeline.set_mode(mode)
        self.tracker_mode = mode

    def set_face_enabled(self, enabled: bool, now: float = 0.0) -> None:
        if enabled and self._face_engine is None and self._face_factory is not None:
            self._face_engine = self._face_factory()  # lazy: model only loads when first used
        engine = self._face_engine
        self.face_enabled = bool(enabled) and engine is not None and bool(getattr(engine, "enabled", True))
        if enabled and not self.face_enabled:
            # Optional plugin: say why on screen, keep everything else running.
            self.capture.toast.show("Face emoji unavailable: run scripts/setup_models.py --with-face", now)
        elif self.face_enabled and hasattr(engine, "set_backend"):
            ok = engine.set_backend(self.face_backend)
            self.face_backend = getattr(engine, "backend", self.face_backend)
            if not ok:
                self.capture.toast.show(
                    "HSEmotion unavailable: run scripts/setup_models.py --with-hsemotion (using Blendshapes)",
                    now,
                )
        if not self.face_enabled:
            self.face_state = FaceEmojiState(detected=False)

    def cycle_face_backend(self, now: float = 0.0) -> str:
        """Cycle Face Emoji emotion backend (`blendshapes` -> `hsemotion` -> `hybrid`)."""
        if self.face_enabled and self._face_engine is None and self._face_factory is not None:
            self._face_engine = self._face_factory()
        engine = self._face_engine
        if engine is not None and hasattr(engine, "cycle_backend"):
            active, ok = engine.cycle_backend()
            self.face_backend = active
            if ok:
                label = _FACE_BACKEND_LABELS.get(active, active)
                self.capture.toast.show(f"Face backend: {label}", now)
            else:
                self.capture.toast.show(
                    "HSEmotion unavailable: run scripts/setup_models.py --with-hsemotion",
                    now,
                )
            return self.face_backend

        idx = FACE_BACKENDS.index(self.face_backend) if self.face_backend in FACE_BACKENDS else 0
        self.face_backend = FACE_BACKENDS[(idx + 1) % len(FACE_BACKENDS)]
        hint = "" if self.face_enabled else " (press F to enable Face Emoji)"
        self.capture.toast.show(f"Face backend set to {self.face_backend}{hint}", now)
        return self.face_backend

    @property
    def face_available(self) -> bool:
        return self._face_engine is not None and getattr(self._face_engine, "enabled", True)

    # ----------------------------------------------------------- keyboard
    KEY_ACTIONS: Dict[int, UIAction] = {
        **{ord(str(i + 1)): UIAction(UIActionType.SET_COLOR, name) for i, name in enumerate(COLOR_ORDER)},
        ord("p"): UIAction(UIActionType.SET_TOOL, ToolType.PEN),
        ord("l"): UIAction(UIActionType.SET_TOOL, ToolType.LASSO),
        ord("a"): UIAction(UIActionType.TOGGLE_AUTO_SHAPE),
        ord("f"): UIAction(UIActionType.TOGGLE_FACE_EMOJI),
        ord("m"): UIAction(UIActionType.CYCLE_TRACKER_MODE),
        ord("d"): UIAction(UIActionType.TOGGLE_DEBUG_OVERLAY),
        ord("s"): UIAction(UIActionType.CAPTURE_SAVE, "instant"),
        ord("z"): UIAction(UIActionType.UNDO),
        ord("y"): UIAction(UIActionType.REDO),
        ord("c"): UIAction(UIActionType.CLEAR),
        ord("t"): UIAction(UIActionType.TOGGLE_CANVAS_MODE),
        ord("+"): UIAction(UIActionType.BRUSH_INC),
        ord("="): UIAction(UIActionType.BRUSH_INC),
        ord("-"): UIAction(UIActionType.BRUSH_DEC),
        ord("_"): UIAction(UIActionType.BRUSH_DEC),
    }

    def handle_key(self, key: int, now: float) -> bool:
        """Apply an app hotkey. Returns True if the key was used (R / Q live in main())."""
        if key < 0 or key == 255:
            return False
        lower = ord(chr(key).lower()) if 0 <= key < 128 else key
        if lower == ord("e"):  # toggle eraser <-> pen
            tool = ToolType.PEN if self.active_tool is ToolType.ERASER else ToolType.ERASER
            self.apply_action(UIAction(UIActionType.SET_TOOL, tool), now)
            return True
        if lower == ord("l") and self.active_tool is ToolType.LASSO:  # L again -> back to pen
            self.apply_action(UIAction(UIActionType.SET_TOOL, ToolType.PEN), now)
            return True
        if lower == ord("k"):
            self.hud.toggle_skeleton()
            return True
        if lower == ord("h"):
            self.hud.toggle_help()
            return True
        if lower == ord("b"):
            self.cycle_face_backend(now)
            return True
        action = self.KEY_ACTIONS.get(lower)
        if action is None:
            return False
        self.apply_action(action, now)
        return True

    # -------------------------------------------------------------- mouse
    def handle_mouse(self, event: int, x: int, y: int, now: float) -> bool:
        """
        Desktop mouse input on the toolbar: hovering highlights a button and a left
        click fires it immediately. Returns True if a click hit a button. Save is
        instant on click (like the S key); the hand gesture keeps its 3 s countdown.
        """
        pt = (float(x), float(y))
        if event == cv2.EVENT_MOUSEMOVE:
            self.toolbar.mouse_move(pt)
            return False
        if event != cv2.EVENT_LBUTTONDOWN:
            return False
        action = self.toolbar.click(pt)
        if action is None:
            return False
        if action.action_type is UIActionType.CAPTURE_SAVE:
            action = UIAction(UIActionType.CAPTURE_SAVE, "instant")
        self.apply_action(action, now)
        return True

    # ------------------------------------------------------- tool dispatch
    def _finish_gesture(self, lasso_stop: bool = True) -> None:
        """End whatever the pen-down gesture was doing (stroke, erase drag, lasso loop)."""
        if not self._pen_down:
            return
        tool, self._pen_down, self._down_tool = self._down_tool, False, None
        if tool is ToolType.PEN:
            self.snap.reset()
            self.scene.end_stroke()
        elif tool is ToolType.ERASER:
            self.scene.end_erase_gesture()
        elif tool is ToolType.LASSO and lasso_stop and self._last_pt is not None:
            self.scene.handle_lasso(self._last_pt, PinchState.PINCH_STOP)

    def _dispatch_tools(self, tracking: HandTrackingFrame, over_toolbar: bool) -> None:
        pt = tracking.cursor_xy
        lost = pt is None or tracking.tracking_status is TrackingStatus.LOST
        pinch = tracking.pinch_state
        tool = ToolType.ERASER if tracking.is_eraser_gesture else self.active_tool

        # Pen-up, lost hand, toolbar, or a tool switch mid-gesture: close the gesture.
        if self._pen_down and (lost or over_toolbar or pinch not in _PEN_DOWN or tool is not self._down_tool):
            normal_release = not lost and not over_toolbar and tool is self._down_tool
            if normal_release and tool is ToolType.PEN:
                # Let SnapController finalise a snapped shape before the stroke is committed.
                self.snap.update(replace(tracking, pinch_state=PinchState.PINCH_STOP), ToolType.PEN,
                                 scene=self.scene)
            # A normal lasso release reaches the lasso below with this frame's own STOP.
            self._finish_gesture(lasso_stop=not (normal_release and tool is ToolType.LASSO))

        if lost or over_toolbar:
            return
        self._last_pt = pt

        if tool is ToolType.LASSO:
            # Lasso needs hover samples too (handles, MOVE, delete) - every frame.
            state = pinch if (self._pen_down or pinch is not PinchState.PINCHING) else PinchState.HOVER
            self.scene.handle_lasso(pt, state)
            if pinch is PinchState.PINCH_START:
                self._pen_down, self._down_tool = True, ToolType.LASSO
            return

        if pinch is PinchState.PINCH_START and not self._pen_down:
            self._pen_down, self._down_tool = True, tool
            if tool is ToolType.PEN:
                self.scene.start_stroke(pt, PALETTE[self.color_name], self.brush_size)
            else:
                self.scene.begin_erase_gesture()
        elif not self._pen_down:
            return  # hovering, or a pinch that began on the toolbar / before a tool switch

        if tool is ToolType.PEN:
            if not self.snap.is_snapped:  # after a snap the pinch drag-resizes the shape
                self.scene.continue_stroke(pt)
            self.snap.update(tracking, ToolType.PEN,
                             raw_points=self.scene.active_stroke_points, scene=self.scene)
            if (
                self.show_debug
                and self.snap.last_debug is not None
                and self.snap.debug_sequence != self._last_printed_shape_debug_seq
            ):
                self._last_printed_shape_debug_seq = self.snap.debug_sequence
                print(format_shape_debug_line(self.snap.last_debug))
        else:
            self.scene.erase_at(pt, self.eraser_size / 2.0)

    # ------------------------------------------------- palm -> fist capture
    def _update_capture_gesture(self, tracking: HandTrackingFrame, now: float) -> HandTrackingFrame:
        """
        Feed the palm -> fist trigger and start the capture countdown when it fires.

        Returns the frame the tools should see: while the fist of the gesture is
        held (after a palm, until the hand opens again) the pinch is neutralised to
        HOVER so the gesture can never leave ink behind. (In 1F/2F a fist is already
        HOVER; this is a safety net against tracking noise.)
        """
        if not self.gesture_capture:
            return tracking
        pose = tracking.pose
        visible = pose is not None and tracking.tracking_status is not TrackingStatus.LOST
        world = getattr(pose, "world_landmarks_3d", None) if visible else None
        if self.palm_fist.update(world, now):
            self._finish_gesture()
            if self.capture.request(now):
                self.capture.toast.show("Fist detected - photo in 3 s", now)
                print("[CAPTURE] Palm -> fist gesture: countdown started")

        trigger = self.palm_fist
        blocked = trigger.state is TriggerState.LATCHED or (
            trigger.armed and trigger.shape is HandShape.FIST
        )
        if not blocked:
            return tracking
        return replace(tracking, pinch_state=PinchState.HOVER, is_eraser_gesture=False)

    # ------------------------------------------------ open-hand swipe undo
    def _update_swipe(self, tracking: HandTrackingFrame, now: float) -> Optional[SwipeDirection]:
        """Open hand swiped left -> Undo, right -> Redo (screen directions, mirrored feed)."""
        if not self.swipe_undo:
            return None
        pose = tracking.pose
        visible = pose is not None and tracking.tracking_status is not TrackingStatus.LOST
        pixel = getattr(pose, "landmarks_pixel", None) if visible else None
        world = getattr(pose, "world_landmarks_3d", None) if visible else None
        direction = self.palm_swipe.update(pixel, world, now)
        if direction is None:
            return None
        if direction is SwipeDirection.LEFT:
            available, action, label, empty = self.scene.can_undo, UIActionType.UNDO, "<< Undo", "Nothing to undo"
        else:
            available, action, label, empty = self.scene.can_redo, UIActionType.REDO, "Redo >>", "Nothing to redo"
        if available:
            self.apply_action(UIAction(action), now)
        self.capture.toast.show(label if available else empty, now, 1.2)
        return direction

    # ------------------------------------------------------------- face
    def _update_face(self, frame_bgr: np.ndarray, now: float) -> None:
        if not self.face_enabled or self._face_engine is None:
            self.face_state = FaceEmojiState(detected=False)
            return
        self.face_state = self._face_engine.process(frame_bgr, now)

    def emoji_layer(self, height: int, width: int) -> Optional[np.ndarray]:
        """Transparent BGRA layer with the current emoji, for Clean Capture."""
        if not (self.face_enabled and self.face_state.detected and self._face_engine is not None):
            return None
        layer = np.zeros((height, width, 4), dtype=np.uint8)
        self._face_engine.render(layer, self.face_state)
        return layer

    # -------------------------------------------------------------- step
    def step(self, frame_bgr: np.ndarray, now: float, fps: float = 0.0) -> np.ndarray:
        """Process one mirrored camera frame and return the display frame."""
        tracking = self.pipeline.process(frame_bgr, now)
        self.last_tracking = tracking
        h, w = frame_bgr.shape[:2]
        if (self.toolbar.width, self.toolbar.height) != (w, h):
            self.toolbar.resize(w, h)

        # The HUD still shows the real tracking; tools may get a neutralised copy.
        tool_tracking = self._update_capture_gesture(tracking, now)
        self._update_swipe(tracking, now)
        action = self.toolbar.update(tool_tracking.cursor_xy, tool_tracking.pinch_state, now)
        if action is not None:
            self.apply_action(action, now)
        self._dispatch_tools(tool_tracking, self.toolbar.is_cursor_over_toolbar or action is not None)
        self._update_face(frame_bgr, now)

        # Clean Capture before any HUD exists: camera + drawing (+ emoji) only.
        if self.capture.poll(now):
            self.last_capture_path = self.capture.capture(
                frame_bgr, self.scene.render_drawing_layer(), self.emoji_layer(h, w), now
            )
            if self.last_capture_path:
                print(f"[CAPTURE] Saved {self.last_capture_path}")

        state = self.snapshot(now)
        display = self.scene.compose(frame_bgr, self.canvas_mode)
        if self.face_enabled and self.face_state.detected and self.canvas_mode is CanvasMode.OVERLAY:
            self._face_engine.render(display, self.face_state)
        self.toolbar.draw(display, state)
        self.hud.draw(display, tracking, state, fps=fps, flash_alpha=self.capture.flash_alpha(now),
                      top_inset=self.toolbar.toolbar_rect[3])
        if self.show_debug:
            draw_shape_debug_card(
                display,
                self.snap.last_debug,
                anchor="bottom_right",
                bottom_inset=self.hud.status_bar_height + 12,
                margin=12,
            )
        return display

    def close(self) -> None:
        self._finish_gesture()
        if self._face_engine is not None:
            self._face_engine.close()
        if hasattr(self.pipeline, "close"):
            self.pipeline.close()


# ---------------------------------------------------------------------------
# main loop (camera, window, keyboard)
# ---------------------------------------------------------------------------

def draw_camera_offline(frame: np.ndarray, message: str) -> None:
    h, w = frame.shape[:2]
    lines = [
        "WEBCAM NOT DETECTED / PERMISSION NEEDED",
        message,
        "macOS: System Settings > Privacy & Security > Camera",
        "Press R to reconnect, or run: python run.py --demo",
    ]
    box_w, box_h = min(620, w - 40), 22 * len(lines) + 30
    x1, y1 = (w - box_w) // 2, (h - box_h) // 2
    roi = frame[y1:y1 + box_h, x1:x1 + box_w]
    roi[:] = (roi.astype(np.uint16) * 3 // 10 + np.array((20, 20, 30), np.uint16) * 7 // 10).astype(np.uint8)
    cv2.rectangle(frame, (x1, y1), (x1 + box_w - 1, y1 + box_h - 1), (50, 120, 240), 2)
    for i, text in enumerate(lines):
        color = (0, 140, 255) if i == 0 else (225, 225, 225)
        cv2.putText(frame, text, (x1 + 20, y1 + 30 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)


def build_pipeline(args: argparse.Namespace):
    config = TrackingPipelineConfig(
        tracker_mode=TrackerMode(args.tracker.upper()),
        one_euro_2d_min_cutoff=args.min_cutoff,
        one_euro_2d_beta=args.beta,
        model_path=args.model,
    )
    if args.demo:
        return TrackingPipeline(config, detector=SimulatedHandDetector())
    if args.synthetic:
        return TrackingPipeline(config, detector=NoHandDetector())
    return TrackingPipeline(config)


def main(argv=None) -> int:
    args = parse_args(argv)
    headless = args.save_frames > 0 and (args.demo or args.synthetic)

    print("=" * 60)
    print(" AirBlackboard v2 - Touchless 3D Hand Air-Drawing Studio")
    print("=" * 60)
    try:
        pipeline = build_pipeline(args)
    except FileNotFoundError as exc:
        print(f"[ERROR] {exc}\nRun `python scripts/setup_models.py`, or try `python run.py --demo`.")
        return 1

    cap = None
    camera_online = False
    width, height = args.width, args.height
    if not (args.demo or args.synthetic):
        print(f"Searching for camera (index {args.camera}, target {args.fps:.0f} FPS)...")
        cap, _, cam_w, cam_h = init_camera(args.camera, args.width, args.height, args.fps)
        if cap is not None:
            camera_online, width, height = True, cam_w, cam_h
        else:
            print("WARNING: could not connect to a camera. Press R in the window to retry.")

    app = AirBlackboardApp(
        width, height, pipeline,
        output_dir=args.output_dir,
        face_engine_factory=lambda: _make_face_engine(
            args.face_model, args.face_backend, args.hsemotion_model
        ),
        face_enabled=args.face,
        face_backend=args.face_backend,
        show_debug=args.debug,
        gesture_capture=not args.no_gesture_capture,
        swipe_undo=not args.no_swipe,
    )
    if not headless:
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_AUTOSIZE)
        # Mouse clicks on the toolbar (callback runs inside cv2.waitKey, between frames).
        cv2.setMouseCallback(
            WINDOW_NAME, lambda event, x, y, flags, param: app.handle_mouse(event, x, y, time.monotonic())
        )
        print(__doc__.split("Keys:")[1].strip() if "Keys:" in __doc__ else "")

    fps, last = 0.0, time.perf_counter()
    sim_t0 = time.monotonic()
    saved = 0
    failures = 0
    background = np.full((height, width, 3), (30, 30, 35), dtype=np.uint8)
    exit_code = 0

    try:
        while True:
            tick = time.perf_counter()
            dt = tick - last
            last = tick
            if dt > 0:
                fps = 1.0 / dt if fps == 0.0 else 0.9 * fps + 0.1 / dt
            # Headless runs use a fixed virtual clock so saved frames are deterministic.
            now = sim_t0 + saved / max(args.fps, 1.0) if headless else time.monotonic()

            if camera_online and cap is not None:
                ok, frame = cap.read()
                if not ok or frame is None or frame.size == 0:
                    failures += 1
                    if failures > 20:
                        camera_online = False
                        print("Camera feed lost. Press R to reconnect.")
                    time.sleep(0.002)
                    continue
                failures = 0
                if not args.no_flip:
                    frame = cv2.flip(frame, 1)
            else:
                frame = background.copy()

            display = app.step(frame, now, fps=fps)
            if not (camera_online or args.demo or args.synthetic):
                draw_camera_offline(display, "Webcam device offline or permission required")

            if args.save_frames > 0:
                cv2.imwrite(f"test_frame_{saved:02d}.png", display)
                saved += 1
                if saved >= args.save_frames:
                    print(f"Saved {saved} test frames. Exiting headless run.")
                    break
                if headless:
                    continue

            cv2.imshow(WINDOW_NAME, display)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q"), ord("Q")):
                break
            if key in (ord("r"), ord("R")):
                print("Retrying camera connection...")
                if cap is not None:
                    cap.release()
                cap, idx, cam_w, cam_h = init_camera(args.camera, args.width, args.height, args.fps)
                camera_online = cap is not None
                failures = 0
                if camera_online:
                    print(f"Camera reconnected on index {idx} ({cam_w}x{cam_h})")
                else:
                    print("Camera connection retry failed. Check permissions.")
            elif key != 255:
                app.handle_key(key, now)
            if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                break
    except KeyboardInterrupt:
        print("\nInterrupted by user.")
    except Exception as exc:
        import traceback

        print(f"\n[ERROR] Unexpected error: {exc}")
        traceback.print_exc()
        exit_code = 1
    finally:
        if cap is not None:
            cap.release()
        app.close()
        if not headless:
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass
        print("Application finished cleanly.")
    return exit_code


if __name__ == "__main__":
    os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.path.expanduser("~"), ".cache", "mpl"))
    sys.exit(main())
