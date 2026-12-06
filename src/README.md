# Internal Developer & AI-Agent Handbook (`src/`)

> **Audience:** Core team (4 Developers) & AI Coding Agents working on **AirBlackboard v2**.  
> For project overview and end-user / local / production installation, see the root [`README.md`](../README.md).

---

## 1. Architecture: Contract-First Modular Monolith

AirBlackboard v2 is structured as **4 isolated feature modules** communicating exclusively through [`src/contracts.py`](./contracts.py). No module should reach into another module's private internals or import `src.legacy_*` modules.

```text
ThreadedCamera (60 FPS)
       │
       ▼
  run.py (Thin App Controller)
       ├──► Dev 1: src/tracking/  ──(HandTrackingFrame)──► run.py
       ├──► Dev 4: src/ui/        ──(UIAction)───────────► run.py
       ├──► Dev 2: src/scene/     ──(Raw Stroke Points)──► Dev 3: src/shapes/
       │                          ◄──(ShapeFitResult)────┘
       ├──► Dev 4: src/face/      ──(FaceEmojiState)─────► Dev 4: src/capture/
       └──► Dev 4: src/capture/   ──(Clean Composite PNG — ZERO HUD/Skeleton)
```

---

## 2. Source Tree & Legacy v1 Policy

```text
src/
├── README.md                 # This internal developer & AI-agent guide
├── __init__.py               # Package metadata (0.2.0-dev)
├── contracts.py              # Locked Day 1 Enums, Dataclasses, Constants & Protocols
├── filters.py                # Shared OneEuroFilter & LowPassFilter (reused by Dev 1 ONE_EURO mode)
│
├── tracking/                 # [Dev 1] Predict-Correct Kalman, 3D kinematics, pinch & dwell
├── scene/                    # [Dev 2] Vector elements, SceneManager, partial eraser, lasso
├── shapes/                   # [Dev 3] Preprocessor, geometry recognizer, hold-to-snap controller
├── ui/                       # [Dev 4] Air-Toolbar, HUD, SelectionBox & debug overlay
├── capture/                  # [Dev 4] Clean Composite PNG exporter (zero HUD/skeleton)
├── face/                     # [Dev 4] Optional FaceLandmarker Blendshapes + Pillow emoji cache
│
├── legacy_hand_detector.py   # [LEGACY v1] Reference only — do NOT import in v2 modules
├── legacy_pinch_tracker.py   # [LEGACY v1] Reference only — do NOT import in v2 modules
├── legacy_canvas.py          # [LEGACY v1] Reference only — do NOT import in v2 modules
└── legacy_ui.py              # [LEGACY v1] Reference only — do NOT import in v2 modules
```

### Legacy v1 Rules
- **`src/filters.py`** is **active shared code** (NOT legacy) — Dev 1 reuses `OneEuroFilter` for `TrackerMode.ONE_EURO`.
- **`src/legacy_*.py`** and **`tests/test_legacy_core.py`** are prefixed with `legacy_` so v1 `run.py` stays runnable until Integration Gate #2 (`[T19]`).
  - **DO NOT** import `src.legacy_*` from any new v2 package (`tracking/`, `scene/`, `shapes/`, `ui/`, `capture/`, `face/`).
  - **DO** consult `legacy_hand_detector.py` / `legacy_pinch_tracker.py` when porting verified 3D orthonormal frame math, Euler extraction, and Schmitt hysteresis thresholds.
  - All `legacy_*.py` files will be removed in `[T19]` once `run.py` is wired completely to v2 modules.

---

## 3. Strict File Ownership Matrix (Zero Merge Conflicts)

Each developer (and their AI agent) must edit **only** files inside their owned directories. Changes to `src/contracts.py` or `run.py` require team alignment and must be merged to `main` first.

| Role | Git Branch | Owned Directories & Tests | Tickets |
| :--- | :--- | :--- | :--- |
| **Shared (Day 1 / Tooling)** | `chore/setup-v0.2`, `chore/setup-uv` → `main` | `pyproject.toml`, `.python-version`, `uv.lock`, `requirements.txt`, `src/contracts.py`, `src/README.md`, `scripts/setup_models.py`, `tests/test_contracts.py` | `[T01]`–`[T02]` |
| **Dev 1 — Tracking** | `feat/tracking` | `src/tracking/`, `tests/test_tracking.py` | `[T03]`–`[T06]` |
| **Dev 2 — Scene & Lasso** | `feat/scene` | `src/scene/`, `tests/test_scene.py` | `[T07]`–`[T11]` |
| **Dev 3 — Auto-Shape** | `feat/shapes` | `src/shapes/`, `tests/test_shapes.py` | `[T12]`–`[T15]` |
| **Dev 4 — UI, Capture, Face** | `feat/ui-face-capture` | `src/ui/`, `src/capture/`, `src/face/`, `tests/test_ui_capture_face.py`, `run.py` | `[T16]`–`[T21]` |
| **QA & Demo** | All | Cross-platform testing, FPS profiling, final docs & demo | `[T22]`–`[T23]` |

---

## 4. Ticket Quick Index (`[T01]`–`[T23]`)

| Ticket | Owner | Target Files | Core Deliverable |
| :--- | :--- | :--- | :--- |
| `[T01]` | Shared | `src/contracts.py`, `tests/test_contracts.py` | Shared Enums, Dataclasses, `SelectionBox.hit_test`, Protocols |
| `[T02]` | Shared | `requirements.txt`, `scripts/setup_models.py`, `src/README.md` | Dependencies (`pillow`), model downloader, package scaffolds |
| `[T03]` | Dev 1 | `src/tracking/kinematics.py`, `detector.py` | 3D `Hand3DPose` + raw unfiltered MediaPipe detector |
| `[T04]` | Dev 1 | `src/tracking/kalman_estimator.py` | Vectorized 21-LM Kalman (`predict`/`correct`/`GATED`/`COASTING`) |
| `[T05]` | Dev 1 | `src/tracking/pipeline.py` | `TrackingPipeline` (`KALMAN`/`ONE_EURO`/`RAW`) + 3D Pinch + Dwell |
| `[T06]` | Dev 1 | `tests/test_tracking.py` | Tracking unit tests + real-webcam `Q`/`R` & gating tuning |
| `[T07]` | Dev 2 | `src/scene/elements.py` | `StrokeElement`, `ShapeElement` + lossless `translate`/`scale`/`bbox` |
| `[T08]` | Dev 2 | `src/scene/scene_manager.py` | `SceneManager`, Undo/Redo stack, fast uint8 compositing, modes |
| `[T09]` | Dev 2 | `src/scene/eraser.py`, `src/scene/demo.py` | Partial segment stroke-splitting eraser + mouse sandbox |
| `[T10]` | Dev 2 | `src/scene/lasso.py` | Lasso polygon selection, `SelectionBox`, 1-hand interior Move |
| `[T11]` | Dev 2 | `src/scene/lasso.py`, `tests/test_scene.py` | 4-corner Resize handles, Delete (`×`) handle + scene unit tests |
| `[T12]` | Dev 3 | `src/shapes/preprocessor.py` | Arc-length resampling, smoothing, closure check |
| `[T13]` | Dev 3 | `src/shapes/recognizer.py` | Geometry classifier (Line, Triangle, Rect/Square, Circle/Ellipse) |
| `[T14]` | Dev 3 | `tests/test_shapes.py`, `src/shapes/demo.py` | ≥95% noisy shape test suite + negative scribbles + mouse sandbox |
| `[T15]` | Dev 3 | `src/shapes/snap_controller.py` | GoodNotes Hold-to-Snap (~0.55s dwell) + live drag-resize |
| `[T16]` | Dev 4 | `src/capture/exporter.py` | Clean Composite PNG exporter (zero HUD) + 3s countdown + toast |
| `[T17]` | Dev 4 | `src/ui/toolbar.py` | Refactored Air-Toolbar (Lasso, Auto-Shape, Face Emoji, Save) |
| `[T18]` | Dev 4 | `src/ui/hud.py` | HUD, SelectionBox/handles renderer, Predict-vs-Measured debug overlay |
| `[T19]` | Dev 4 | `run.py` | Full v2 integration + hotkeys (`L`/`A`/`F`/`M`/`D`/`S`/`Y`) + remove legacy |
| `[T20]` | Dev 4 | `src/face/emoji_renderer.py` | Optional Pillow OS-font emoji renderer + LRU cache + OpenCV fallback |
| `[T21]` | Dev 4 | `src/face/face_emoji.py`, `tests/test_ui_capture_face.py` | Optional MediaPipe `FaceLandmarker` blendshapes + Dev 4 unit tests |
| `[T22]` | QA/All | End-to-end | Windows/macOS bug bash, ≥45 FPS profiling, 5-feature checklist |
| `[T23]` | Docs/All | Docs & demo | Final documentation sync & demo clips |

---

## 5. Working With `src/contracts.py`

Always import shared enums, palette colors, landmarks, dataclasses, and `Protocol` types from `src.contracts`:

```python
from src.contracts import (
    AppStateSnapshot,
    CanvasMode,
    FaceEmojiState,
    HandTrackingFrame,
    PALETTE,
    PinchState,
    ResizeHandle,
    SelectionBox,
    ShapeFitResult,
    ShapeType,
    ToolType,
    TrackerMode,
    TrackingStatus,
    UIAction,
    UIActionType,
)
```

### Example: Mocking Dev 1's Output in Dev 2 / Dev 4 Unit Tests
```python
mock_frame = HandTrackingFrame(
    timestamp=1.0,
    pose=None,
    pinch_state=PinchState.PINCHING,
    cursor_xy=(640.0, 360.0),
    pinch_progress=0.92,
    is_eraser_gesture=False,
    tracking_status=TrackingStatus.MEASURED,
    tracker_mode=TrackerMode.KALMAN,
    dwell_duration_sec=0.60,
)
```

---

## 6. Coding & Engineering Standards

1. **Strict PEP 8 + Type Annotations:** Every public function, method, and dataclass field must carry full `typing` annotations and docstrings stating physical units (`px`, `meters`, `degrees`, `seconds`).
2. **3D Mathematical Integrity (Dev 1):** All pinch metrics must use real-world meters (`world_landmarks`) normalized by anatomical palm length (`ref_scale`), preserving 100% Pitch/Yaw/Roll rotation invariance.
3. **Zero Double-Filtering (Dev 1):** Raw MediaPipe detection (`src/tracking/detector.py`) must return unfiltered landmarks; smoothing happens in exactly one estimator (`KALMAN`, `ONE_EURO`, or `RAW`).
4. **60 FPS Performance Discipline (Dev 2 & Dev 4):**
   - Use uint8 mask compositing instead of per-frame float64 full-frame alpha math.
   - Cache rendered Pillow emoji bitmaps in an LRU cache keyed by `(emoji_char, size_bucket)`.
   - Never block the main render loop on webcam I/O (`ThreadedCamera` uses `threading.Lock`).
5. **Clean Capture Invariant (Dev 4):** `CleanCaptureExporter` composites **only** `[camera_bgr, drawing_bgra, optional emoji_layer_bgra]` — never the toolbar, hand skeleton, selection handles, or debug HUD.

---

## 7. AI-Agent Prompting Template (For Team Members)

When starting an AI coding session for your ticket, give the agent this exact starting context:

> "Read `src/README.md` and `src/contracts.py` first. I am **Dev X** working on branch `feat/<branch>` for ticket **`[TXX]`**. Only edit files inside `src/<your_module>/` and `tests/test_<your_module>.py`. Do not modify `src/contracts.py`, `src/legacy_*.py`, or other developers' modules. Never import `src.legacy_*` in new v2 code. Write unit tests first and run `uv run pytest tests/ -v` to verify."

---

## 8. Verification & Standalone Sandboxes

Run `uv sync` once, then run tests before opening any Pull Request to `main` *(if using `venv`/`conda` instead of `uv`, omit `uv run` after activating your environment)*:

```bash
# Full test suite (must be 100% green before merge)
uv run pytest tests/ -v

# Module-specific tests
uv run pytest tests/test_contracts.py -v
uv run pytest tests/test_legacy_core.py -v       # v1 baseline (kept until [T19])
uv run pytest tests/test_tracking.py -v          # Dev 1
uv run pytest tests/test_scene.py -v             # Dev 2
uv run pytest tests/test_shapes.py -v            # Dev 3
uv run pytest tests/test_ui_capture_face.py -v   # Dev 4

# Standalone no-webcam mouse sandboxes (fast iteration)
uv run python -m src.scene.demo                  # Dev 2 (once [T09] is built)
uv run python -m src.shapes.demo                 # Dev 3 (once [T14] is built)

# End-to-end headless smoke test
uv run python run.py --demo --save-frames 5
```

---

## 9. Git Branching & PR Checklist

1. Branch off latest `main` and sync your environment:
   ```bash
   git checkout main && git pull origin main
   uv sync
   git checkout -b feat/<your-module>
   ```
2. Reference your ticket ID in commits and PR titles, e.g. `feat(shapes): [T13] implement line/triangle/rect/circle recognizer`.
3. Never commit temporary `.png` captures, `.env` files, or local agent `.md` notes (protected by `.gitignore`).
4. Verify `uv run pytest tests/ -v` passes before requesting PR review.
