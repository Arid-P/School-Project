# School Project — Vision & HCI Suite (`facial-projrect`)

A real-time **Computer Vision, Human-Computer Interaction (HCI), and AI** suite powered by OpenCV, MediaPipe, and Deep Learning models.

This project provides four applications under the `facial_projrect` package:
1. **Smart Study Monitor** — Attentiveness, drowsiness, and focus tracking with 3D head pose estimation, Pomodoro scheduling, and optional ONNX YOLO phone-distraction alerts.
2. **Hand Mouse** — Air-mouse cursor and gesture controller with adaptive One-Euro jitter filtering and multi-gesture support.
3. **Age Determiner** — Real-time face detection and age-bracket estimation using OpenCV Deep Neural Networks (Caffe SSD & CNN).
4. **Interactive Chemistry Studio** — Four-tab chemistry workbench with an interactive periodic table, property trend graphs, functional-group reaction explorer, and a 2D molecular structure drawer controllable via hand gestures or mouse.

---

## Applications Overview

### 1. Smart Study Monitor (`study_monitor.py`)
A productivity and physiological engagement monitor designed for desk work and study sessions.

* **Facial Biometrics & Drowsiness Tracking:**
  * **EAR (Eye Aspect Ratio):** Real-time blink rate and prolonged eye-closure tracking.
  * **MAR (Mouth Aspect Ratio):** Yawn detection and frequency monitoring.
  * **PERCLOS:** Time-weighted percentage of eye closure across sliding windows to detect microsleeps and drowsiness.
* **3D Head Pose & Gaze Estimation:**
  * Computes 3D head orientation (Yaw, Pitch, Roll) using a 10-point 3D facial model via OpenCV's `solvePnP`.
  * Estimates 2D gaze direction using iris and eyelid landmark positions.
* **Phone Distraction Detection (Optional):**
  * Integrates an ONNX-based YOLO object detector (`onnxruntime`) to spot mobile phone usage in real time.
  * Triggers configurable visual/audio notifications and video reminders (e.g., `pr.mp4`, archived in `src/facial_projrect/pr.zip`) via background subprocesses.
* **Pomodoro Engine:**
  * Supports strict (focus-gated) and wall-clock Pomodoro timers (`classic`: 25/5 min, `deep`: 50/10 min, `short`: 15/3 min).
  * In strict mode, the work timer pauses whenever the user is distracted or away from the desk.
* **Calibration & Analytics:**
  * Automated baseline calibration using robust median and Interquartile Range (IQR) statistics to filter out outliers.
  * Session logging and automated report generation in **CSV**, **JSON**, and **HTML** formats.

#### Controls & Shortcuts
| Key | Action |
|---|---|
| `q` / `Esc` | Quit session and print summary |
| `c` | Recalibrate baseline face pose and eye metrics |
| `p` | Pause / Resume session tracking |
| `m` | Cycle study mode (`screen` / `book` / `custom`) |
| `l` | Toggle facial landmarks overlay |
| `s` | Toggle in-window settings panel |
| `h` | Toggle historical session progress and stats view |
| `t` | Toggle strict (focus-gated) vs. wall-clock Pomodoro timer |
| `n` | Skip current break |
| `b` | Extend break (+2 minutes) |
| `[` / `]` | Decrease / Increase distraction score threshold |
| `f` | Toggle fake phone detection test |

---

### 2. Hand Mouse (`hand_mouse.py`)
Control your desktop mouse cursor using hand gestures through a standard webcam.

* **Landmark Tracking:** Tracks 21 hand joints using MediaPipe Hands.
* **One-Euro (1€) Adaptive Filter:** Reduces landmark jitter when holding still while preserving low-latency responsiveness during fast movement.
* **Gesture Mapping:**
  * **Move Cursor:** Point with your index finger extended.
  * **Left Click & Drag:** Pinch thumb and index finger together (uses hysteresis thresholds `PINCH_ON` / `PINCH_OFF` to prevent chatter).
  * **Right Click:** Pinch thumb and middle finger together.
  * **Scroll:** Extend index and middle fingers together (with ring and pinky curled) and move vertically.
  * **Toggle Pause/Enable:** Hold an open palm steadily for 1.2 seconds, or press `e`.
* **Shortcuts:** `q` / `Esc` to quit, `e` to enable/pause, `l` to toggle landmarks.
* **Cross-Platform Input Backends:** Uses `pynput` by default, falling back to `pyautogui`, or `DryRunMouse` with `--dry-run`.

---

### 3. Age Determiner (`age_determiner.py`)
Estimates approximate age brackets from a live webcam feed or a static image.

* **Deep Learning Models (OpenCV DNN / Caffe):**
  * **Face Detection:** ResNet-10 Single Shot Detector (SSD) Caffe model.
  * **Age Classification:** Levi & Hassner CNN classifying faces into 8 age buckets: `0-2`, `4-6`, `8-12`, `15-20`, `25-32`, `38-43`, `48-53`, `60+`.
* **Temporal Smoothing:** Tracks faces across frames and averages probability vectors over a 25-frame sliding window for stable predictions.
* **Self-Bootstrapping Assets:** Automatically downloads required model weights (`~56 MB`) to `~/.cache/age_determiner/` on first launch.
* **Controls:** Press `b` to toggle live probability distribution bars; `q` / `Esc` to quit.

---

### 4. Interactive Chemistry Studio (`chem.py`)
A four-tab virtual chemistry workbench combining MediaPipe hand tracking and mouse interaction.

* **Tab 1 — Periodic Table & Combiner:** Browse elements, inspect atomic/periodic properties, and test combinations loaded from [`chemistry_data.txt`](src/facial_projrect/chemistry_data.txt).
* **Tab 2 — Property Trend Graphs:** Visualize periodic trends (e.g., ionization energy, electronegativity, atomic radius).
* **Tab 3 — Functional Groups & Reactions:** Searchable functional-group reference and reagent-reaction explorer.
* **Tab 4 — Hand & Mouse Structure Drawer:** Graph-based molecular canvas (`AtomNode` and `BondEdge`) supporting both mouse and webcam hand gestures:
  * **1-Hand Pinch & Drag:** Draw snapped 30°/60°/120° bonds.
  * **1-Hand Tap Bond Midpoint:** Cycle single / double / triple bonds.
  * **1-Hand Tap Atom Vertex:** Stamp selected atom or group.
  * **2-Hand Pinch & Stretch:** Spawn ring presets between hands.
  * **Peace Sign (Index + Middle):** Erase atom or bond.
* **Shortcuts:** `1`–`4` switch tabs, `r` reloads `chemistry_data.txt`, `u` undoes and `c` clears on Tab 4, `Esc` quits.

---

## Installation & Setup

### Requirements
* **Python:** `>= 3.15` (as declared in [`pyproject.toml`](pyproject.toml))
* **Package Manager:** [`uv`](https://github.com/astral-sh/uv) (recommended) or `pip`
* **Hardware:** Standard USB or built-in webcam
* **Optional Dependencies:**
  * `onnxruntime` for YOLO phone detection in `study_monitor.py` (otherwise run with `--no-phone`).
  * OpenCV 4 with Caffe DNN support (`cv2.dnn.readNetFromCaffe`) if running `age_determiner.py`.

### 1. Clone the Repository
```bash
git clone https://github.com/Arid-P/School-Project.git
cd School-Project
```

### 2. Set Up Environment with `uv` (Recommended)
```bash
# Install dependencies from uv.lock
uv sync

# Run any application directly
uv run study-monitor
```

### 3. Alternative Setup with `pip`
```bash
python3 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -e .
```

---

## Usage

Each application can be launched via its registered console script (`uv run <script>`) or as a Python module (`python -m ...`):

### Smart Study Monitor
```bash
uv run study-monitor
# Or:
python -m facial_projrect.study_monitor --schedule classic --camera 0

# Common flags:
#   --profile NAME             Profile name (default: default)
#   --mode screen|book|custom  Posture/pitch tolerance mode
#   --schedule classic|deep|short
#   --work 25.0 --break 5.0
#   --no-phone                 Disable ONNX YOLO phone detection
#   --phone-model nano|tiny|s  YOLO model size (default: tiny)
#   --export-json summary.json
#   --export-html report.html
#   --self-test                Run built-in unit tests and exit
```

### Hand Mouse
```bash
uv run hand-mouse
# Or:
python -m facial_projrect.hand_mouse --camera 0

# Common flags:
#   --smooth 1.2 --beta 10.0   One-Euro filter tuning
#   --scroll-speed 30.0
#   --start-paused
#   --dry-run                  Visualize tracking without moving the OS cursor
```

### Age Determiner
```bash
uv run age-determiner
# Or single image mode:
python -m facial_projrect.age_determiner --image /path/to/portrait.jpg
# Raise --every N on slower CPUs (default: 2)
```

### Interactive Chemistry Studio
```bash
uv run chem-studio
# Or:
python -m facial_projrect.chem --camera 0
```

---

## Testing

`study_monitor.py` includes built-in `unittest` checks for EAR/MAR calculations, time-weighted PERCLOS, and Pomodoro state transitions:

```bash
uv run study-monitor --self-test
# Or:
python -m facial_projrect.study_monitor --self-test
```

---

## Project Structure

```text
School-Project/
├── pyproject.toml                  # Project metadata, dependencies & CLI scripts
├── uv.lock                         # Reproducible dependency lockfile
├── README.md                       # Project documentation
├── .gitignore                      # Ignore rules for caches, models, media, logs
└── src/
    └── facial_projrect/
        ├── __init__.py             # Package entrypoint
        ├── study_monitor.py        # Focus, drowsiness, head-pose & Pomodoro monitor
        ├── hand_mouse.py           # Hand gesture mouse controller
        ├── age_determiner.py       # Caffe DNN face & age estimation
        ├── chem.py                 # 4-tab chemistry lab & molecular drawer
        └── chemistry_data.txt      # Pipe-delimited elemental & reaction database
```

---

## License
School project for Computer Vision & HCI exploration.
