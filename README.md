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
- **Clean Composite Capture:** Save PNG snapshots combining the webcam feed and your drawings without HUD or toolbar clutter.
- **Expression Face Emoji (Optional):** Overlay real-time color emojis matched to facial expressions.

---

## 💻 Local Setup

### Prerequisites
- Python **3.10+** (tested on Python 3.11 for Windows & macOS)
- A webcam *(optional: `--demo` runs without a camera)*

### 1. Clone & Create Virtual Environment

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

### 2. Verify / Download Model Weights
```bash
# Verify required hand model
python scripts/setup_models.py --check

# Optional: also download face model for Expression Face Emoji
python scripts/setup_models.py --with-face
```

### 3. Run Locally
```bash
# Live webcam mode
python run.py

# Simulated 3D demo (no webcam required)
python run.py --demo

# Run automated tests
pytest tests/ -v
```

> Contributors working on the codebase can see [`src/README.md`](src/README.md) for development guidelines.

---

## 🚀 Production Setup

AirBlackboard runs as a **native Python desktop app** (rather than Docker) to preserve direct USB webcam access and 60 FPS display performance.

### 1. Provision an Isolated Runtime
```bash
python -m venv .venv
# Activate the venv for your OS, then install without cache:
pip install --no-cache-dir -r requirements.txt
pip freeze > requirements.lock.txt
```

### 2. Pre-Provision Models (Offline-Ready)
Download and verify all required model files ahead of deployment:
```bash
python scripts/setup_models.py --with-face
python scripts/setup_models.py --check --with-face
```

### 3. Platform Requirements
- **Windows:** Enable camera permission in *Settings → Privacy & Security → Camera*.
- **macOS:** Grant Camera access to your Terminal / launcher in *System Settings → Privacy & Security → Camera*.
- **Linux:** Ensure the user is in the `video` group (`sudo usermod -aG video $USER`) with an active display (`DISPLAY`), and optionally install `fonts-noto-color-emoji`.

### 4. Launch & Pre-Flight Check
```bash
# Pre-flight verification
python scripts/setup_models.py --check
pytest tests/ -v
python run.py --demo --save-frames 5

# Production launch (locked resolution & camera index)
python run.py --camera 0 --width 1280 --height 720 --fps 60
```

---

## 🎮 Quick Controls

- **Thumb + Index Pinch:** Draw / interact
- **Thumb + Middle Pinch:** Instant Eraser
- **Keys:** `1`–`7` Colors · `E` Eraser · `+`/`-` Size · `Z`/`Y` Undo/Redo · `C` Clear · `T` View Mode · `S` Save PNG · `Q`/`ESC` Quit
