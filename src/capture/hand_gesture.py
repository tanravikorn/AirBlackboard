"""
hand_gesture.py - Touchless hand gestures (Dev 4):

* "Open palm -> fist" capture trigger (`PalmFistTrigger`).
* 5-finger open-palm horizontal swipe -> Undo / Redo (`PalmSwipeDetector`).

Show an open palm, then close it into a fist: the app starts the same 3 s
Clean Capture countdown as the toolbar Save button, so the hand can leave the
shot before the photo is taken.

Hand shape comes from the 3D world landmarks of `HandPoseProtocol` only
(`src.contracts`), using per-finger straightness

    straightness = ||TIP - MCP|| / (||PIP - MCP|| + ||DIP - PIP|| + ||TIP - DIP||)

which is invariant to hand size, distance and 3D rotation (~0.9-1.0 for a straight
finger, ~0.3-0.5 for a fully curled one). The thumb is ignored: its pose varies
too much between people and is not needed to tell a palm from a fist.

State machine (all times in seconds from the caller's clock):

    IDLE --palm held >= palm_hold_sec--> ARMED
    ARMED --fist held >= fist_hold_sec, within fist_window_sec of the last palm--> fire -> LATCHED
    ARMED --no palm for fist_window_sec, or hand lost--> IDLE
    LATCHED --hand no longer a fist (or lost)--> IDLE   (one photo per fist)

Palm swipe (`PalmSwipeDetector`): while all five fingers are spread, the palm
centre is tracked in screen pixels. A fast horizontal move of at least
`min_dist_palms` palm sizes within `window_sec` fires LEFT (Undo) or RIGHT
(Redo). Distances are measured in palm sizes, so the gesture works near or far
from the camera. After a swipe the opposite direction is blocked for
`reverse_cooldown_sec`, so bringing the hand back does not undo the undo.
"""

from __future__ import annotations

from enum import Enum
from typing import Optional, Sequence, Tuple

import numpy as np

from src.contracts import (
    THUMB_CMC,
    THUMB_IP,
    THUMB_MCP,
    THUMB_TIP,
    WRIST,
    INDEX_DIP,
    INDEX_MCP,
    INDEX_PIP,
    INDEX_TIP,
    MIDDLE_DIP,
    MIDDLE_MCP,
    MIDDLE_PIP,
    MIDDLE_TIP,
    PINKY_DIP,
    PINKY_MCP,
    PINKY_PIP,
    PINKY_TIP,
    RING_DIP,
    RING_MCP,
    RING_PIP,
    RING_TIP,
)

FINGER_CHAINS: Tuple[Tuple[int, int, int, int], ...] = (
    (INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP),
    (MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP),
    (RING_MCP, RING_PIP, RING_DIP, RING_TIP),
    (PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP),
)

DEFAULT_OPEN_MIN = 0.80        # every finger at least this straight -> open palm
DEFAULT_FIST_MAX = 0.65        # every finger at most this straight -> fist
DEFAULT_PALM_HOLD_SEC = 0.30   # palm must be held this long to arm
DEFAULT_FIST_HOLD_SEC = 0.12   # fist must be held this long to fire (rejects 1-frame noise)
DEFAULT_FIST_WINDOW_SEC = 1.5  # max time from the last palm frame to the fist
DEFAULT_THUMB_OPEN_MIN = 0.70  # thumb straightness for the 5-finger swipe palm

# Palm swipe (screen pixels, normalised by palm size = |WRIST - MIDDLE_MCP| in px)
DEFAULT_SWIPE_MIN_DIST_PALMS = 1.6     # horizontal travel needed, in palm sizes
DEFAULT_SWIPE_WINDOW_SEC = 0.5         # ... within this time (a swipe, not a slow drift)
DEFAULT_SWIPE_MAX_SLOPE = 0.6          # |dy| <= slope * |dx| (mostly horizontal)
DEFAULT_SWIPE_SAME_COOLDOWN_SEC = 0.4  # repeat swipes in the same direction
DEFAULT_SWIPE_REVERSE_COOLDOWN_SEC = 0.9  # block the return motion after a swipe
DEFAULT_SWIPE_MAX_MISSED = 3           # tolerate a few blurred / non-palm frames mid-swipe


class HandShape(Enum):
    OPEN_PALM = "OPEN_PALM"
    FIST = "FIST"
    OTHER = "OTHER"


class SwipeDirection(Enum):
    LEFT = "LEFT"    # Undo
    RIGHT = "RIGHT"  # Redo


class TriggerState(Enum):
    IDLE = "IDLE"
    ARMED = "ARMED"
    LATCHED = "LATCHED"


def finger_straightness(world_3d: np.ndarray) -> Optional[np.ndarray]:
    """Straightness in [0, 1] of index, middle, ring and pinky, or None for bad input."""
    pts = np.asarray(world_3d, dtype=np.float64)
    if pts.shape != (21, 3) or not np.isfinite(pts).all():
        return None
    out = np.empty(len(FINGER_CHAINS), dtype=np.float64)
    for k, (mcp, pip, dip, tip) in enumerate(FINGER_CHAINS):
        bones = (np.linalg.norm(pts[pip] - pts[mcp]) + np.linalg.norm(pts[dip] - pts[pip])
                 + np.linalg.norm(pts[tip] - pts[dip]))
        if bones <= 1e-9:
            return None
        out[k] = min(max(np.linalg.norm(pts[tip] - pts[mcp]) / bones, 0.0), 1.0)
    return out


def classify_hand_shape(
    world_3d: Optional[np.ndarray],
    open_min: float = DEFAULT_OPEN_MIN,
    fist_max: float = DEFAULT_FIST_MAX,
) -> HandShape:
    """OPEN_PALM if all four fingers are straight, FIST if all four are curled, else OTHER."""
    if world_3d is None:
        return HandShape.OTHER
    s = finger_straightness(world_3d)
    if s is None:
        return HandShape.OTHER
    if (s >= open_min).all():
        return HandShape.OPEN_PALM
    if (s <= fist_max).all():
        return HandShape.FIST
    return HandShape.OTHER


def thumb_straightness(world_3d: np.ndarray) -> Optional[float]:
    """Straightness in [0, 1] of the thumb chain CMC-MCP-IP-TIP, or None for bad input."""
    pts = np.asarray(world_3d, dtype=np.float64)
    if pts.shape != (21, 3) or not np.isfinite(pts).all():
        return None
    bones = (np.linalg.norm(pts[THUMB_MCP] - pts[THUMB_CMC]) + np.linalg.norm(pts[THUMB_IP] - pts[THUMB_MCP])
             + np.linalg.norm(pts[THUMB_TIP] - pts[THUMB_IP]))
    if bones <= 1e-9:
        return None
    return float(min(max(np.linalg.norm(pts[THUMB_TIP] - pts[THUMB_CMC]) / bones, 0.0), 1.0))


def is_five_finger_palm(
    world_3d: Optional[np.ndarray],
    open_min: float = DEFAULT_OPEN_MIN,
    thumb_min: float = DEFAULT_THUMB_OPEN_MIN,
) -> bool:
    """True if all four fingers and the thumb are extended (open hand, 5 fingers)."""
    if world_3d is None or classify_hand_shape(world_3d, open_min=open_min) is not HandShape.OPEN_PALM:
        return False
    thumb = thumb_straightness(world_3d)
    return thumb is not None and thumb >= thumb_min


class PalmSwipeDetector:
    """
    5-finger open-palm horizontal swipe. Call `update()` once per frame with the
    hand's screen landmarks `(21, 2)` px and 3D world landmarks `(21, 3)` m (None
    when no hand). Returns the `SwipeDirection` on the frame a swipe fires.
    """

    def __init__(
        self,
        min_dist_palms: float = DEFAULT_SWIPE_MIN_DIST_PALMS,
        window_sec: float = DEFAULT_SWIPE_WINDOW_SEC,
        max_slope: float = DEFAULT_SWIPE_MAX_SLOPE,
        same_cooldown_sec: float = DEFAULT_SWIPE_SAME_COOLDOWN_SEC,
        reverse_cooldown_sec: float = DEFAULT_SWIPE_REVERSE_COOLDOWN_SEC,
        max_missed: int = DEFAULT_SWIPE_MAX_MISSED,
    ) -> None:
        if min_dist_palms <= 0 or window_sec <= 0:
            raise ValueError("min_dist_palms and window_sec must be > 0")
        self.min_dist_palms = float(min_dist_palms)
        self.window_sec = float(window_sec)
        self.max_slope = float(max_slope)
        self.same_cooldown_sec = float(same_cooldown_sec)
        self.reverse_cooldown_sec = float(reverse_cooldown_sec)
        self.max_missed = int(max_missed)
        self._samples: list = []  # (t, x, y, palm_px)
        self._missed = 0
        self._last_fire: Optional[Tuple[float, SwipeDirection]] = None

    def reset(self) -> None:
        self._samples.clear()
        self._missed = 0

    @staticmethod
    def palm_center_and_size(pixel_2d: np.ndarray) -> Optional[Tuple[float, float, float]]:
        """Palm centre (mean of wrist + 4 finger MCPs) and palm size |WRIST - MIDDLE_MCP| in px."""
        pts = np.asarray(pixel_2d, dtype=np.float64)
        if pts.shape != (21, 2) or not np.isfinite(pts).all():
            return None
        palm = pts[[WRIST] + [chain[0] for chain in FINGER_CHAINS]]
        size = float(np.linalg.norm(pts[FINGER_CHAINS[1][0]] - pts[WRIST]))
        if size < 1.0:
            return None
        cx, cy = palm.mean(axis=0)
        return float(cx), float(cy), size

    def update(
        self,
        pixel_2d: Optional[np.ndarray],
        world_3d: Optional[np.ndarray],
        now: float,
    ) -> Optional[SwipeDirection]:
        now = float(now)
        geom = self.palm_center_and_size(pixel_2d) if pixel_2d is not None else None
        if geom is None or not is_five_finger_palm(world_3d):
            self._missed += 1
            if self._missed > self.max_missed:
                self.reset()
            return None
        self._missed = 0
        cx, cy, size = geom
        self._samples.append((now, cx, cy, size))
        while self._samples and now - self._samples[0][0] > self.window_sec:
            self._samples.pop(0)
        if len(self._samples) < 2:
            return None

        t0, x0, y0, _ = self._samples[0]
        dx, dy = cx - x0, cy - y0
        palm = float(np.median([s[3] for s in self._samples]))
        if abs(dx) < self.min_dist_palms * palm or abs(dy) > self.max_slope * abs(dx):
            return None
        direction = SwipeDirection.LEFT if dx < 0 else SwipeDirection.RIGHT
        if self._last_fire is not None:
            last_t, last_dir = self._last_fire
            cooldown = self.same_cooldown_sec if last_dir is direction else self.reverse_cooldown_sec
            if now - last_t < cooldown:
                self._samples = [self._samples[-1]]  # swallow this motion entirely
                return None
        self._last_fire = (now, direction)
        self._samples = [self._samples[-1]]
        return direction


class PalmFistTrigger:
    """
    Detects "open palm, then fist". Call `update()` once per frame with the hand's
    3D world landmarks (None when no hand); it returns True on the frame the
    capture should fire.
    """

    def __init__(
        self,
        palm_hold_sec: float = DEFAULT_PALM_HOLD_SEC,
        fist_hold_sec: float = DEFAULT_FIST_HOLD_SEC,
        fist_window_sec: float = DEFAULT_FIST_WINDOW_SEC,
        open_min: float = DEFAULT_OPEN_MIN,
        fist_max: float = DEFAULT_FIST_MAX,
    ) -> None:
        if not 0.0 < fist_max < open_min <= 1.0:
            raise ValueError(f"need 0 < fist_max < open_min <= 1, got {fist_max}, {open_min}")
        self.palm_hold_sec = float(palm_hold_sec)
        self.fist_hold_sec = float(fist_hold_sec)
        self.fist_window_sec = float(fist_window_sec)
        self.open_min = float(open_min)
        self.fist_max = float(fist_max)
        self.reset()

    def reset(self) -> None:
        self.state = TriggerState.IDLE
        self.shape = HandShape.OTHER
        self._palm_since: Optional[float] = None
        self._last_palm: Optional[float] = None
        self._fist_since: Optional[float] = None

    @property
    def armed(self) -> bool:
        return self.state is TriggerState.ARMED

    def update(self, world_3d: Optional[Sequence], now: float) -> bool:
        """Advance with this frame's landmarks (or None). Returns True when the capture fires."""
        now = float(now)
        if world_3d is None:
            self.reset()
            return False
        shape = classify_hand_shape(np.asarray(world_3d), self.open_min, self.fist_max)
        self.shape = shape

        if shape is HandShape.OPEN_PALM:
            self._palm_since = now if self._palm_since is None else self._palm_since
            self._last_palm = now
        else:
            self._palm_since = None
        if shape is HandShape.FIST:
            self._fist_since = now if self._fist_since is None else self._fist_since
        else:
            self._fist_since = None

        if self.state is TriggerState.LATCHED:
            if shape is not HandShape.FIST:
                self.state = TriggerState.IDLE
            return False

        if self.state is TriggerState.IDLE:
            if self._palm_since is not None and now - self._palm_since >= self.palm_hold_sec - 1e-9:
                self.state = TriggerState.ARMED
            return False

        # ARMED
        if shape is HandShape.FIST and self._fist_since is not None:
            if now - self._fist_since >= self.fist_hold_sec - 1e-9:
                self.state = TriggerState.LATCHED
                return True
            return False
        if self._last_palm is not None and now - self._last_palm > self.fist_window_sec:
            self.state = TriggerState.IDLE
        return False
