#!/usr/bin/env python3
"""
setup_models.py - Cross-platform MediaPipe model downloader and verifier for AirBlackboard.

Usage:
    python scripts/setup_models.py                   # Ensure required hand_landmarker.task exists
    python scripts/setup_models.py --with-face       # Also download optional face_landmarker.task
    python scripts/setup_models.py --with-hsemotion  # Also download optional HSEmotion ONNX + face model
    python scripts/setup_models.py --check           # Verify local models without downloading
    python scripts/setup_models.py --force           # Re-download requested models cleanly
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import sys
import urllib.error
import urllib.request
from typing import Dict, List


@dataclass(frozen=True)
class ModelSpec:
    """Metadata for a downloadable MediaPipe Tasks model bundle."""

    name: str
    filename: str
    url: str
    required: bool
    min_bytes: int


MODEL_SPECS: Dict[str, ModelSpec] = {
    "hand": ModelSpec(
        name="MediaPipe Hand Landmarker (float16)",
        filename="hand_landmarker.task",
        url=(
            "https://storage.googleapis.com/mediapipe-models/"
            "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
        ),
        required=True,
        min_bytes=1_000_000,
    ),
    "face": ModelSpec(
        name="MediaPipe Face Landmarker with Blendshapes (float16)",
        filename="face_landmarker.task",
        url=(
            "https://storage.googleapis.com/mediapipe-models/"
            "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
        ),
        required=False,
        min_bytes=1_000_000,
    ),
    "hsemotion": ModelSpec(
        name="HSEmotion EfficientNet-B0 8-Class AffectNet (ONNX)",
        filename="enet_b0_8_best_vgaf.onnx",
        url=(
            "https://github.com/sb-ai-lab/EmotiEffLib/raw/main/"
            "models/affectnet_emotions/onnx/enet_b0_8_best_vgaf.onnx"
        ),
        required=False,
        min_bytes=5_000_000,
    ),
}


def format_mb(num_bytes: int) -> str:
    return f"{num_bytes / (1024 * 1024):.2f} MB"


def is_valid_model(path: Path, min_bytes: int) -> bool:
    return path.is_file() and path.stat().st_size >= min_bytes


def download_model(spec: ModelSpec, dest_dir: Path, force: bool = False) -> bool:
    """Download a model atomically to dest_dir/filename. Returns True on success."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    target = dest_dir / spec.filename

    if not force and is_valid_model(target, spec.min_bytes):
        print(f"[OK] {spec.filename} already present ({format_mb(target.stat().st_size)}): {target}")
        return True

    tmp_path = target.with_suffix(target.suffix + ".tmp")
    print(f"[DOWNLOAD] {spec.name}")
    print(f"           From: {spec.url}")
    print(f"           To:   {target}")

    try:
        req = urllib.request.Request(
            spec.url,
            headers={"User-Agent": "AirBlackboard-ModelSetup/0.2"},
        )
        with urllib.request.urlopen(req, timeout=60) as resp, open(tmp_path, "wb") as out_f:
            total = int(resp.headers.get("Content-Length", "0") or 0)
            downloaded = 0
            chunk_size = 256 * 1024
            while True:
                chunk = resp.read(chunk_size)
                if not chunk:
                    break
                out_f.write(chunk)
                downloaded += len(chunk)
                if total > 0:
                    pct = (downloaded / total) * 100.0
                    print(
                        f"\r           Progress: {pct:5.1f}% ({format_mb(downloaded)} / {format_mb(total)})",
                        end="",
                        flush=True,
                    )
            if total > 0:
                print()

        if not is_valid_model(tmp_path, spec.min_bytes):
            size = tmp_path.stat().st_size if tmp_path.exists() else 0
            raise RuntimeError(
                f"Downloaded file too small ({size} bytes < {spec.min_bytes} bytes)."
            )

        tmp_path.replace(target)
        print(f"[DONE] Saved {spec.filename} ({format_mb(target.stat().st_size)})")
        return True

    except (urllib.error.URLError, OSError, RuntimeError) as exc:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        print(f"[ERROR] Failed to download {spec.filename}: {exc}", file=sys.stderr)
        return False


def parse_args(argv: List[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download or verify MediaPipe model weights for AirBlackboard."
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "models",
        help="Destination directory for .task model files (default: <repo>/models)",
    )
    parser.add_argument(
        "--with-face",
        action="store_true",
        help="Also download/verify optional face_landmarker.task for Expression Face Emoji",
    )
    parser.add_argument(
        "--with-hsemotion",
        action="store_true",
        help="Also download/verify optional enet_b0_8_best_vgaf.onnx (and face_landmarker.task)",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify local models without downloading anything",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-download even if model files already exist",
    )
    return parser.parse_args(argv)


def main(argv: List[str] | None = None) -> int:
    args = parse_args(argv)
    keys = ["hand"]
    if args.with_face or args.with_hsemotion:
        keys.append("face")
    if args.with_hsemotion:
        keys.append("hsemotion")

    if args.check:
        all_ok = True
        for key in keys:
            spec = MODEL_SPECS[key]
            path = args.models_dir / spec.filename
            if is_valid_model(path, spec.min_bytes):
                print(f"[OK] {spec.filename} ({format_mb(path.stat().st_size)}) -> {path}")
            else:
                tag = "MISSING (REQUIRED)" if spec.required else "MISSING (OPTIONAL)"
                print(f"[{tag}] {spec.filename} -> expected at {path}")
                all_ok = False
        return 0 if all_ok else 1

    success = True
    for key in keys:
        if not download_model(MODEL_SPECS[key], args.models_dir, force=args.force):
            success = False

    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
