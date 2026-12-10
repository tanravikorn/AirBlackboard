"""
demo.py - [T21] Webcam sandbox for the Expression Face Emoji plugin (Dev 4).

Run:  python -m src.face.demo [--camera 0] [--every 2] [--backend blendshapes|hsemotion|hybrid] [--no-font]

Needs `models/face_landmarker.task` (python scripts/setup_models.py --with-face);
for HSEmotion/Hybrid also run `python scripts/setup_models.py --with-hsemotion`.
Without the models the window still opens and shows why the plugin is disabled.

Keys: E toggle emoji overlay, B toggle info readout, M toggle backend, Q / Esc quit.
"""

from __future__ import annotations

import argparse
import time

import cv2

from src.face.emoji_renderer import PillowEmojiRenderer
from src.face.face_emoji import (
    BACKEND_BLENDSHAPES,
    BACKEND_HYBRID,
    FACE_BACKENDS,
    FaceEmojiEngine,
)
from src.face.hsemotion import DEFAULT_HSEMOTION_MODEL_PATH

WINDOW = "Face Emoji sandbox"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--every", type=int, default=2, help="run inference every N frames")
    parser.add_argument("--backend", choices=list(FACE_BACKENDS), default=BACKEND_HYBRID,
                        help="emotion backend: hybrid (default), blendshapes, or hsemotion")
    parser.add_argument("--hsemotion-model", type=str, default=DEFAULT_HSEMOTION_MODEL_PATH,
                        help="path to HSEmotion ONNX model")
    parser.add_argument("--no-font", action="store_true", help="force the OpenCV vector fallback")
    args = parser.parse_args()

    renderer = PillowEmojiRenderer(font_path="" if args.no_font else None)
    engine = FaceEmojiEngine(
        infer_every=args.every,
        renderer=renderer,
        backend=args.backend,
        hsemotion_model_path=args.hsemotion_model,
    )
    cap = cv2.VideoCapture(args.camera)
    show_emoji, show_info = True, True
    fps, last = 0.0, time.monotonic()
    print(__doc__)
    if not engine.enabled:
        print(engine.disabled_reason)
    if args.backend != BACKEND_BLENDSHAPES and engine.backend != args.backend:
        print(engine.hsemotion_disabled_reason or "HSEmotion unavailable; using blendshapes.")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Camera frame not available.")
                break
            frame = cv2.flip(frame, 1)  # mirror like run.py
            now = time.monotonic()
            fps = 0.9 * fps + 0.1 / max(now - last, 1e-3) if fps else 0.0
            last = now

            t0 = time.perf_counter()
            state = engine.process(frame, now)
            infer_ms = (time.perf_counter() - t0) * 1000.0
            if show_emoji:
                engine.render(frame, state)

            if show_info:
                lines = [
                    f"FPS {fps:4.0f}   process {infer_ms:5.1f} ms   every {engine.infer_every} frames   backend: {engine.backend}",
                    (f"{state.expression}  conf {state.confidence:.2f}  roll {state.roll_deg:+.0f}"
                     f"  size {state.face_size_px:.0f}px") if state.detected else "no face",
                    "renderer: " + (renderer.font_path or "OpenCV fallback") + "   [M] switch backend",
                ]
                if not engine.enabled:
                    lines = [engine.disabled_reason or "disabled"] + lines
                elif engine.hsemotion_disabled_reason and args.backend != BACKEND_BLENDSHAPES:
                    lines = [engine.hsemotion_disabled_reason] + lines
                for i, text in enumerate(lines):
                    cv2.putText(frame, text, (12, 26 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                                (0, 0, 0), 3, cv2.LINE_AA)
                    cv2.putText(frame, text, (12, 26 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                                (255, 255, 255), 1, cv2.LINE_AA)
                if state.detected and state.bbox is not None:
                    x1, y1, x2, y2 = state.bbox
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 200, 0), 1)

            cv2.imshow(WINDOW, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q"), ord("Q")):
                break
            if key in (ord("e"), ord("E")):
                show_emoji = not show_emoji
            if key in (ord("b"), ord("B")):
                show_info = not show_info
            if key in (ord("m"), ord("M")):
                active, ok = engine.cycle_backend()
                print(f"Face backend: {active}" + ("" if ok else f" ({engine.hsemotion_disabled_reason})"))
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        cap.release()
        engine.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
