"""
emoji_renderer.py - [T20] Cross-platform Pillow colour emoji renderer (Dev 4, optional plugin).

* Finds the OS colour emoji font automatically:
  Windows `seguiemj.ttf` (scalable COLR), macOS `Apple Color Emoji.ttc` and Linux
  `NotoColorEmoji.ttf` (fixed bitmap strikes, e.g. 160 / 109 px).  Fixed-strike
  fonts are rendered at a valid strike and resized with OpenCV.
* Caches finished OpenCV BGRA sprites in a per-instance `functools.lru_cache`
  keyed by `(emoji_char, size_bucket)`; sizes are quantised to `size_step` px so
  a face that jitters by a few pixels keeps hitting the cache.
* Rotates by the head roll and alpha-composites onto BGR frames or BGRA layers
  with the overlay clipped to the destination, so a face at the border can't
  raise an IndexError.
* Falls back to an OpenCV vector face (smile / surprise / wink / angry / kiss /
  neutral) when no emoji font is available, the font fails to load, or a glyph
  renders empty. Nothing in this module raises on bad fonts or odd placements.

Roll convention: `roll_deg` is measured in image coordinates (y down), e.g.
`degrees(atan2(dy, dx))` of the eye line, so a positive roll turns the emoji
clockwise on screen, matching a head tilted towards the right shoulder.
"""

from __future__ import annotations

import functools
import math
import os
import sys
from typing import Dict, Iterable, List, NamedTuple, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

EMOJI_FONT_CANDIDATES: Dict[str, Tuple[str, ...]] = {
    "win32": ("C:/Windows/Fonts/seguiemj.ttf",),
    "darwin": ("/System/Library/Fonts/Apple Color Emoji.ttc",),
    "linux": (
        "/usr/share/fonts/truetype/noto/NotoColorEmoji.ttf",
        "/usr/share/fonts/noto/NotoColorEmoji.ttf",
        "/usr/share/fonts/google-noto-emoji/NotoColorEmoji.ttf",
        "/usr/share/fonts/noto-emoji/NotoColorEmoji.ttf",
        "/usr/share/fonts/TTF/NotoColorEmoji.ttf",
    ),
}

# Strike sizes tried (largest first) when a bitmap font refuses arbitrary sizes:
# Apple Color Emoji ships 20..160 px strikes, NotoColorEmoji only 109 px.
BITMAP_STRIKE_SIZES: Tuple[int, ...] = (160, 137, 136, 128, 109, 96, 64, 48, 40, 32, 20)
SCALABLE_PROBE_PX = 128
DEFAULT_SIZE_STEP = 8
DEFAULT_CACHE_SIZE = 256
MAX_EMOJI_PX = 512
ROLL_STEP_DEG = 1.0          # rotated sprites are cached per 1 degree of roll
_GLYPH_OVERSAMPLE = 1.25     # scalable fonts: render a bit larger, then downsample
_FALLBACK_SUPERSAMPLE = 4    # vector fallback: draw 4x, then INTER_AREA

FALLBACK_EXPRESSIONS: Dict[str, str] = {
    "\U0001F604": "smile",     # grinning face with smiling eyes
    "\U0001F62E": "surprise",  # face with open mouth
    "\U0001F609": "wink",
    "\U0001F620": "angry",
    "\U0001F622": "sad",       # crying face
    "\U0001F617": "kiss",
    "\U0001F642": "neutral",   # slightly smiling face
}

_PROBE_CHAR = "\U0001F642"


def _platform_key() -> str:
    if sys.platform.startswith("win"):
        return "win32"
    if sys.platform == "darwin":
        return "darwin"
    return "linux"


def find_emoji_font(candidates: Optional[Iterable[str]] = None) -> Optional[str]:
    """Return the first existing emoji font path (current OS first), or None."""
    if candidates is None:
        own = _platform_key()
        ordered: List[str] = list(EMOJI_FONT_CANDIDATES[own])
        for key, paths in EMOJI_FONT_CANDIDATES.items():
            if key != own:
                ordered.extend(paths)
        candidates = ordered
    for path in candidates:
        if path and os.path.isfile(path):
            return path
    return None


# ---------------------------------------------------------------------------
# Bitmap helpers
# ---------------------------------------------------------------------------

def _crop_to_alpha(bgra: np.ndarray) -> Optional[np.ndarray]:
    alpha = bgra[..., 3]
    rows = np.flatnonzero(alpha.any(axis=1))
    if rows.size == 0:
        return None
    cols = np.flatnonzero(alpha.any(axis=0))
    return bgra[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]


def _resize_bgra(bgra: np.ndarray, width: int, height: int) -> np.ndarray:
    """Resize with premultiplied alpha so edges don't pick up dark fringes."""
    if bgra.shape[1] == width and bgra.shape[0] == height:
        return bgra.copy()
    shrinking = width < bgra.shape[1] or height < bgra.shape[0]
    interp = cv2.INTER_AREA if shrinking else cv2.INTER_CUBIC
    a = bgra[..., 3:].astype(np.float32) / 255.0
    pm = np.concatenate([bgra[..., :3].astype(np.float32) * a, a * 255.0], axis=2)
    out = cv2.resize(pm, (width, height), interpolation=interp)
    out = np.clip(out, 0.0, 255.0)
    alpha = out[..., 3:] / 255.0
    rgb = np.where(alpha > 1e-4, out[..., :3] / np.maximum(alpha, 1e-4), 0.0)
    return np.dstack([np.clip(rgb + 0.5, 0, 255), out[..., 3:] + 0.5]).astype(np.uint8)


def _fit_square(bgra: np.ndarray, side: int) -> np.ndarray:
    """Scale the content to fit a side x side square (aspect kept) and center it."""
    h, w = bgra.shape[:2]
    scale = side / max(h, w)
    nw, nh = max(int(round(w * scale)), 1), max(int(round(h * scale)), 1)
    scaled = _resize_bgra(bgra, nw, nh)
    out = np.zeros((side, side, 4), dtype=np.uint8)
    x0, y0 = (side - nw) // 2, (side - nh) // 2
    out[y0:y0 + nh, x0:x0 + nw] = scaled
    return out


def _bleed_edges(bgra: np.ndarray) -> np.ndarray:
    """
    Copy nearby colour into fully transparent pixels (alpha stays 0) so bilinear
    rotation blends edges toward the emoji colour instead of black.
    """
    a = bgra[..., 3].astype(np.float32) / 255.0
    rgb = bgra[..., :3].astype(np.float32)
    num = cv2.blur(rgb * a[..., None], (5, 5))
    den = cv2.blur(a, (5, 5))[..., None]
    fill = np.clip(num / np.maximum(den, 1e-6) + 0.5, 0, 255).astype(np.uint8)
    out = bgra.copy()
    empty = bgra[..., 3] == 0
    out[..., :3][empty] = fill[empty]
    return out


# ---------------------------------------------------------------------------
# Vector fallback
# ---------------------------------------------------------------------------

_FACE = (0, 215, 255)
_FACE_ANGRY = (40, 110, 245)
_EDGE = (0, 140, 210)
_FEATURE = (35, 35, 45)
_MOUTH = (40, 40, 150)
_TEAR = (235, 170, 60)


def draw_fallback_face(expression: str, side: int) -> np.ndarray:
    """Anti-aliased OpenCV vector smiley (BGRA, side x side) for `expression`."""
    ss = _FALLBACK_SUPERSAMPLE
    n = side * ss
    img = np.zeros((n, n, 4), dtype=np.uint8)

    def P(x: float, y: float) -> Tuple[int, int]:
        return int(round(x * n)), int(round(y * n))

    def L(v: float) -> int:
        return max(int(round(v * n)), 1)

    def col(bgr: Tuple[int, int, int]) -> Tuple[int, int, int, int]:
        return (*bgr, 255)

    face = _FACE_ANGRY if expression == "angry" else _FACE
    cv2.circle(img, P(0.5, 0.5), L(0.47), col(face), -1, cv2.LINE_AA)
    cv2.circle(img, P(0.5, 0.5), L(0.47), col(_EDGE), L(0.025), cv2.LINE_AA)

    eye_y, eye_dx = 0.40, 0.16
    if expression == "smile":  # happy closed eyes: upward arcs
        for ex in (0.5 - eye_dx, 0.5 + eye_dx):
            cv2.ellipse(img, P(ex, eye_y + 0.02), (L(0.065), L(0.05)), 0, 180, 360, col(_FEATURE), L(0.03), cv2.LINE_AA)
    elif expression == "wink":
        cv2.ellipse(img, P(0.5 - eye_dx, eye_y), (L(0.045), L(0.065)), 0, 0, 360, col(_FEATURE), -1, cv2.LINE_AA)
        cv2.ellipse(img, P(0.5 + eye_dx, eye_y + 0.01), (L(0.065), L(0.035)), 0, 180, 360, col(_FEATURE), L(0.03), cv2.LINE_AA)
    else:
        r_eye = (L(0.05), L(0.075)) if expression == "surprise" else (L(0.045), L(0.065))
        for ex in (0.5 - eye_dx, 0.5 + eye_dx):
            cv2.ellipse(img, P(ex, eye_y), r_eye, 0, 0, 360, col(_FEATURE), -1, cv2.LINE_AA)

    if expression == "angry":  # brows slanting down towards the nose
        cv2.line(img, P(0.24, 0.25), P(0.42, 0.32), col(_FEATURE), L(0.035), cv2.LINE_AA)
        cv2.line(img, P(0.76, 0.25), P(0.58, 0.32), col(_FEATURE), L(0.035), cv2.LINE_AA)
        cv2.ellipse(img, P(0.5, 0.78), (L(0.17), L(0.09)), 0, 200, 340, col(_FEATURE), L(0.035), cv2.LINE_AA)
    elif expression == "sad":  # inner brows raised, frown, one tear
        cv2.line(img, P(0.25, 0.30), P(0.42, 0.24), col(_FEATURE), L(0.03), cv2.LINE_AA)
        cv2.line(img, P(0.75, 0.30), P(0.58, 0.24), col(_FEATURE), L(0.03), cv2.LINE_AA)
        cv2.ellipse(img, P(0.5, 0.80), (L(0.16), L(0.09)), 0, 200, 340, col(_FEATURE), L(0.035), cv2.LINE_AA)
        tx = 0.5 + eye_dx
        cv2.ellipse(img, P(tx, 0.56), (L(0.04), L(0.06)), 0, 0, 360, col(_TEAR), -1, cv2.LINE_AA)
        tip = np.array([P(tx - 0.038, 0.55), P(tx + 0.038, 0.55), P(tx, 0.46)], np.int32)
        cv2.fillConvexPoly(img, tip, col(_TEAR), cv2.LINE_AA)
    elif expression == "smile":  # open grin
        cv2.ellipse(img, P(0.5, 0.58), (L(0.22), L(0.18)), 0, 0, 180, col(_MOUTH), -1, cv2.LINE_AA)
        cv2.line(img, P(0.28, 0.58), P(0.72, 0.58), col(_FEATURE), L(0.02), cv2.LINE_AA)
    elif expression == "surprise":
        cv2.ellipse(img, P(0.5, 0.70), (L(0.08), L(0.11)), 0, 0, 360, col(_MOUTH), -1, cv2.LINE_AA)
    elif expression == "kiss":
        cv2.ellipse(img, P(0.53, 0.70), (L(0.05), L(0.045)), 0, 0, 360, col(_FEATURE), L(0.025), cv2.LINE_AA)
        cv2.ellipse(img, P(0.53, 0.70), (L(0.04), L(0.03)), 0, 0, 360, col(_MOUTH), -1, cv2.LINE_AA)
    elif expression == "wink":
        cv2.ellipse(img, P(0.5, 0.60), (L(0.2), L(0.13)), 0, 15, 165, col(_FEATURE), L(0.035), cv2.LINE_AA)
    else:  # neutral: slight smile
        cv2.ellipse(img, P(0.5, 0.60), (L(0.16), L(0.08)), 0, 20, 160, col(_FEATURE), L(0.03), cv2.LINE_AA)

    return cv2.resize(img, (side, side), interpolation=cv2.INTER_AREA)


# ---------------------------------------------------------------------------
# Renderer
# ---------------------------------------------------------------------------

class PillowEmojiRenderer:
    """
    Colour emoji sprite renderer + border-safe compositor.

    `font_path=None` auto-detects the OS emoji font. A path that is missing,
    unreadable or not a usable colour font switches to the vector fallback.
    """

    def __init__(
        self,
        font_path: Optional[str] = None,
        size_step: int = DEFAULT_SIZE_STEP,
        cache_size: int = DEFAULT_CACHE_SIZE,
    ) -> None:
        self.size_step = max(int(size_step), 1)
        self._fonts: Dict[int, ImageFont.FreeTypeFont] = {}
        self._strike_px: Optional[int] = None
        self._font_path: Optional[str] = None

        path = find_emoji_font() if font_path is None else font_path
        if path and os.path.isfile(path):
            self._font_path = path
            if not self._init_font():
                self._font_path, self._fonts = None, {}

        self._glyph = functools.lru_cache(maxsize=64)(self._render_glyph)
        self._sprite = functools.lru_cache(maxsize=max(int(cache_size), 1))(self._build_sprite)
        self._placed = functools.lru_cache(maxsize=max(int(cache_size), 1))(self._build_placed)

    # ----------------------------------------------------------------- fonts
    @property
    def font_path(self) -> Optional[str]:
        return self._font_path

    @property
    def uses_font(self) -> bool:
        return self._font_path is not None

    @property
    def is_fixed_strike(self) -> bool:
        return self._strike_px is not None

    def _load(self, px: int) -> ImageFont.FreeTypeFont:
        font = self._fonts.get(px)
        if font is None:
            font = ImageFont.truetype(self._font_path, px)
            self._fonts[px] = font
        return font

    def _init_font(self) -> bool:
        """Probe scalable first, then fixed strikes; verify a glyph really renders."""
        try:
            self._load(SCALABLE_PROBE_PX)
        except Exception:
            for strike in BITMAP_STRIKE_SIZES:
                try:
                    self._load(strike)
                except Exception:
                    continue
                self._strike_px = strike
                break
            else:
                return False
        try:
            return self._render_glyph(_PROBE_CHAR, SCALABLE_PROBE_PX) is not None
        except Exception:
            return False

    def _render_glyph(self, char: str, font_px: int) -> Optional[np.ndarray]:
        """Draw one glyph with Pillow and return the alpha-cropped BGRA, or None."""
        px = self._strike_px or font_px
        font = self._load(px)
        canvas = int(px * 2)
        img = Image.new("RGBA", (canvas, canvas), (0, 0, 0, 0))
        ImageDraw.Draw(img).text(
            (canvas / 2, canvas / 2), char, font=font, embedded_color=True, anchor="mm"
        )
        rgba = np.asarray(img)
        bgra = np.ascontiguousarray(rgba[..., [2, 1, 0, 3]])
        cropped = _crop_to_alpha(bgra)
        if cropped is None or cropped.shape[0] < 2 or cropped.shape[1] < 2:
            return None
        return cropped

    # ----------------------------------------------------------------- cache
    def size_bucket(self, size_px: float) -> int:
        step = self.size_step
        bucket = int(round(float(size_px) / step)) * step
        return int(min(max(bucket, step), MAX_EMOJI_PX))

    def cache_info(self):
        return self._sprite.cache_info()

    def cache_clear(self) -> None:
        self._placed.cache_clear()
        self._sprite.cache_clear()
        self._glyph.cache_clear()

    def get_bitmap(self, emoji_char: str, size_px: float) -> np.ndarray:
        """Read-only BGRA sprite (bucket x bucket) for `emoji_char`, LRU cached."""
        return self._sprite(emoji_char, self.size_bucket(size_px))

    def _build_sprite(self, emoji_char: str, side: int) -> np.ndarray:
        glyph = None
        if self.uses_font and emoji_char:
            try:
                font_px = max(int(math.ceil(side * _GLYPH_OVERSAMPLE)), 8)
                glyph = self._glyph(emoji_char, None if self._strike_px else font_px)
            except Exception:
                glyph = None
        if glyph is not None:
            sprite = _fit_square(glyph, side)
        else:
            sprite = draw_fallback_face(FALLBACK_EXPRESSIONS.get(emoji_char, "neutral"), side)
        sprite = _bleed_edges(sprite)
        sprite.flags.writeable = False
        return sprite

    # ------------------------------------------------------------- composite
    def _build_placed(self, emoji_char: str, side: int, roll_q: float) -> "_Placed":
        return _prepare(self._sprite(emoji_char, side), roll_q)

    def render(
        self,
        frame: np.ndarray,
        emoji_char: str,
        center_xy: Sequence[float],
        size_px: float,
        roll_deg: float = 0.0,
    ) -> np.ndarray:
        """Draw `emoji_char` centred at `center_xy` onto a BGR frame or BGRA layer, in place."""
        try:
            size = float(size_px)
            cx, cy = float(center_xy[0]), float(center_xy[1])
            roll = float(roll_deg)
        except (TypeError, ValueError, IndexError):
            return frame
        if not (math.isfinite(size) and math.isfinite(cx) and math.isfinite(cy)) or size < 1.0:
            return frame
        roll_q = _quantise_roll(roll)
        placed = self._placed(emoji_char, self.size_bucket(size), roll_q)
        return _blend(frame, placed, (cx, cy))

    def composite(
        self,
        dst: np.ndarray,
        sprite_bgra: np.ndarray,
        center_xy: Sequence[float],
        roll_deg: float = 0.0,
    ) -> np.ndarray:
        """Rotate and alpha-blend any BGRA sprite onto `dst` (BGR or BGRA), clipped to its bounds."""
        roll = float(roll_deg)
        return _blend(dst, _prepare(sprite_bgra, roll if math.isfinite(roll) else 0.0), center_xy)


def _quantise_roll(roll_deg: float) -> float:
    if not math.isfinite(roll_deg):
        return 0.0
    q = round(roll_deg / ROLL_STEP_DEG) * ROLL_STEP_DEG
    q = math.fmod(q, 360.0)
    return 0.0 if abs(q) < 1e-9 else q


class _Placed(NamedTuple):
    """A rotated sprite cropped to its visible pixels, with precomputed blend planes."""

    bgra: np.ndarray       # (h, w, 4) cropped
    fg_pm: np.ndarray      # (h, w, 3) uint16 = fg * a
    inv_a3: np.ndarray     # (h, w, 3) uint8  = 255 - a
    full_w: int            # uncropped (rotated) size, for centring
    full_h: int
    off_x: int             # crop offset inside the uncropped sprite
    off_y: int


def _prepare(sprite: np.ndarray, roll_deg: float) -> Optional[_Placed]:
    roll = math.fmod(float(roll_deg), 360.0)
    if abs(roll) > 1e-3 and abs(abs(roll) - 360.0) > 1e-3:
        sprite = _rotate(sprite, roll)
    full_h, full_w = sprite.shape[:2]
    alpha = sprite[..., 3]
    rows = np.flatnonzero(alpha.any(axis=1))
    if rows.size == 0:
        return None
    cols = np.flatnonzero(alpha.any(axis=0))
    y0, y1, x0, x1 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
    crop = np.ascontiguousarray(sprite[y0:y1, x0:x1])
    a = crop[..., 3:4].astype(np.uint16)
    fg_pm = crop[..., :3].astype(np.uint16) * a
    inv_a3 = np.ascontiguousarray(np.repeat(255 - crop[..., 3:4], 3, axis=2))
    for arr in (crop, fg_pm, inv_a3):
        arr.flags.writeable = False
    return _Placed(crop, fg_pm, inv_a3, full_w, full_h, int(x0), int(y0))


def _blend(dst: np.ndarray, placed: Optional[_Placed], center_xy: Sequence[float]) -> np.ndarray:
    """Alpha-blend a prepared sprite centred at `center_xy`, clipped to `dst`."""
    if placed is None:
        return dst
    dh, dw = dst.shape[:2]
    sh, sw = placed.bgra.shape[:2]
    x0 = int(math.floor(center_xy[0] - placed.full_w / 2.0 + 0.5)) + placed.off_x
    y0 = int(math.floor(center_xy[1] - placed.full_h / 2.0 + 0.5)) + placed.off_y
    x1, y1 = max(x0, 0), max(y0, 0)
    x2, y2 = min(x0 + sw, dw), min(y0 + sh, dh)
    if x2 <= x1 or y2 <= y1:
        return dst
    sy, sx = slice(y1 - y0, y2 - y0), slice(x1 - x0, x2 - x0)
    roi = dst[y1:y2, x1:x2]

    if dst.shape[2] == 3:
        # Exactly (fg*a + bg*(255-a) + 127) // 255, the rounding alpha_over in
        # src/capture uses: 255 is odd, so t/255 is never a .5 tie and OpenCV's
        # round-to-nearest gives the same integer for every t in 0..65025.
        t = cv2.multiply(roi, placed.inv_a3[sy, sx], dtype=cv2.CV_16U)
        t = cv2.add(t, placed.fg_pm[sy, sx], dtype=cv2.CV_16U)
        roi[:] = cv2.convertScaleAbs(t, alpha=1.0 / 255.0)
        return dst

    # Porter-Duff "over" onto a straight-alpha BGRA layer (capture emoji layer).
    src = placed.bgra[sy, sx]
    fa = src[..., 3:4].astype(np.float32) / 255.0
    ba = roi[..., 3:4].astype(np.float32) / 255.0
    out_a = fa + ba * (1.0 - fa)
    rgb = (src[..., :3].astype(np.float32) * fa
           + roi[..., :3].astype(np.float32) * ba * (1.0 - fa)) / np.maximum(out_a, 1e-6)
    roi[..., :3] = np.clip(rgb + 0.5, 0, 255).astype(np.uint8)
    roi[..., 3:4] = np.clip(out_a * 255.0 + 0.5, 0, 255).astype(np.uint8)
    return dst


def _rotate(sprite: np.ndarray, roll_deg: float) -> np.ndarray:
    """Rotate clockwise-on-screen by `roll_deg` into a canvas big enough for any angle."""
    h, w = sprite.shape[:2]
    side = int(math.ceil(math.hypot(h, w))) + 2
    side += (side - max(h, w)) % 2  # keep the padding symmetric
    canvas = np.zeros((side, side, 4), dtype=np.uint8)
    oy, ox = (side - h) // 2, (side - w) // 2
    canvas[oy:oy + h, ox:ox + w] = sprite
    c = (side - 1) / 2.0
    m = cv2.getRotationMatrix2D((c, c), -roll_deg, 1.0)  # OpenCV: +angle = counter-clockwise
    return cv2.warpAffine(canvas, m, (side, side), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
