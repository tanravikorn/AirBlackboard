# AirBlackboard 🎨

> **Computer Vision Project (2110433) — Chulalongkorn University**  
> Touchless 3D Hand-Tracking & Air-Drawing Studio powered by MediaPipe & OpenCV.

**AirBlackboard** turns a standard webcam into a low-latency, touchless digital blackboard. By tracking hands in 3D space, it lets you draw in mid-air regardless of hand angle or distance from the camera—complete with vector editing, auto-shape snapping, clean photo capture, and optional face emoji overlays.

---

## ✨ Key Features

- **3D Hand Tracking & Air Drawing:** Rotation- and distance-invariant pinch drawing with real-time motion smoothing (`Kalman` / `1€ Filter`), 7 colors, adjustable brush size, and multi-mode display (`OVERLAY`, `SPLIT`, `FULL_CANVAS`).
- **Vector Canvas & Partial Eraser:** Draw, erase specific stroke segments, and Undo/Redo cleanly.
- **Lasso Selection:** Circle drawn strokes or shapes to move, resize, or delete them with one hand.
- **Auto-Shape Snapping:** Hold still briefly after drawing to snap rough sketches into clean Lines, Triangles, Rectangles/Squares, or Circles/Ellipses.
- **Clean Composite Capture:** Save PNG snapshots combining the webcam feed and your drawings without HUD or toolbar clutter — hands-free too: show an open palm, then make a fist to start a 3 s photo timer.
- **Expression Face Emoji (Optional):** Overlay real-time color emojis matched to facial expressions.

---

## 💻 Local Setup

### Prerequisites
- [`uv`](https://docs.astral.sh/uv/) *(recommended — automatically provisions Python **3.11** and manages `.venv/` from `uv.lock`)*
- Or Python **3.10–3.12** if using `venv` + `pip` / `conda` via `requirements.txt`
- A webcam *(optional: `--demo` runs without a camera)*

### 1. Install `uv` & Sync Environment (Recommended)

**Install `uv` (one-time per machine):**

```powershell
# Windows (PowerShell)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

```bash
# macOS / Linux
curl -LsSf https://astral.sh/uv/install.sh | sh
```

**Clone & sync dependencies (auto-downloads Python 3.11 and creates `.venv/`):**

```bash
git clone https://github.com/tanravikorn/AirBlackboard.git
cd AirBlackboard
uv sync
```

<details>
<summary>Alternative: Manual venv + pip or Conda (using <code>requirements.txt</code>)</summary>

**Windows (PowerShell):**
```powershell
git clone https://github.com/tanravikorn/AirBlackboard.git
cd AirBlackboard
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**macOS / Linux:**
```bash
git clone https://github.com/tanravikorn/AirBlackboard.git
cd AirBlackboard
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

*(Conda users can create an environment with `conda create -n airblackboard python=3.11 -y && conda activate airblackboard && pip install -r requirements.txt`.)*

</details>

### 2. Verify / Download Model Weights
```bash
# Verify required hand model
uv run python scripts/setup_models.py --check

# Optional: also download face model for Expression Face Emoji
uv run python scripts/setup_models.py --with-face
```

### 3. Run Locally
```bash
# Live webcam mode
uv run python run.py

# Simulated 3D demo (no webcam required)
uv run python run.py --demo

# Run automated tests
uv run pytest tests/ -v
```

*(If you installed via `venv` or `conda` instead of `uv`, omit `uv run` after activating your environment.)*

> Contributors working on the codebase can see [`src/README.md`](src/README.md) for development guidelines.

---

## 🚀 Production Setup

AirBlackboard runs as a **native Python desktop app** (rather than Docker) to preserve direct USB webcam access and 60 FPS display performance.

### 1. Provision a Locked Runtime
```bash
# Deterministic install from uv.lock without dev-only dependencies
uv sync --locked --no-dev
```

*(Fallback without `uv`: `python -m venv .venv`, activate it, and run `pip install --no-cache-dir -r requirements.txt`.)*

### 2. Pre-Provision Models (Offline-Ready)
Download and verify all required model files ahead of deployment:
```bash
uv run --no-dev python scripts/setup_models.py --with-face
uv run --no-dev python scripts/setup_models.py --check --with-face
```

### 3. Platform Requirements
- **Windows:** Enable camera permission in *Settings → Privacy & Security → Camera*.
- **macOS:** Grant Camera access to your Terminal / launcher in *System Settings → Privacy & Security → Camera*.
- **Linux:** Ensure the user is in the `video` group (`sudo usermod -aG video $USER`) with an active display (`DISPLAY`), and optionally install `fonts-noto-color-emoji`.

### 4. Launch & Pre-Flight Check
```bash
# Pre-flight verification
uv run --no-dev python scripts/setup_models.py --check
uv run pytest tests/ -v
uv run --no-dev python run.py --demo --save-frames 5

# Production launch (locked resolution & camera index)
uv run --no-dev python run.py --camera 0 --width 1280 --height 720 --fps 60
```

---

## 🎮 Quick Controls

- **Thumb + Index Pinch:** Draw / interact
- **Thumb + Middle Pinch:** Instant Eraser
- **Keys:** `1`–`7` Colors · `E` Eraser · `+`/`-` Size · `Z`/`Y` Undo/Redo · `C` Clear · `T` View Mode · `S` Save PNG · `Q`/`ESC` Quit
