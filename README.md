# Facial Project (Vision & HCI Suite)

An advanced real-time **Computer Vision, Human-Computer Interaction (HCI), and AI** suite powered by OpenCV, MediaPipe, and Deep Learning models. 

This project provides four integrated applications:
1. **Smart Study Monitor** — Attentiveness, drowsiness, and focus tracking with 3D head pose estimation, Pomodoro scheduling, and YOLO phone distraction alerts.
2. **Hand Mouse** — Air-mouse cursor and gesture controller with adaptive One-Euro jitter filtering and multi-gesture support.
3. **Age Determiner** — Real-time face detection and age bracket estimation using OpenCV Deep Neural Networks (Caffe SSD & CNN).
4. **Interactive Chemistry Lab** — Interactive periodic table and 2D molecular graph builder controllable via hand gestures or mouse.

---

## 📸 Applications Overview

### 1. Smart Study Monitor (`study_monitor.py`)
A comprehensive productivity and physiological engagement monitor designed for desk work and study sessions.

* **Facial Biometrics & Drowsiness Tracking:**
  * **EAR (Eye Aspect Ratio):** Real-time blink rate and prolonged eye-closure tracking.
  * **MAR (Mouth Aspect Ratio):** Yawn detection and frequency monitoring.
  * **PERCLOS:** Time-weighted percentage of eye closure across sliding windows to identify microsleeps and drowsiness.
* **3D Head Pose & Gaze Estimation:**
  * Computes 3D head orientation (Yaw, Pitch, Roll) using a 10-point 3D facial model via OpenCV's `solvePnP`.
  * Estimates 2D gaze direction using iris and eyelid landmark positions.
* **Phone Distraction Detection:**
  * Integrates an ONNX-based YOLO object detector to spot mobile phone usage in real time.
  * Triggers configurable visual alerts and audio/video reminders (using `pr.mp4` via background subprocesses).
* **Pomodoro Engine:**
  * Supports strict (focus-gated) and wall-clock Pomodoro timers (`classic`: 25/5 min, `deep`: 50/10 min, `short`: 15/3 min).
  * In strict mode, the timer pauses whenever the user is distracted or away from the desk.
* **Calibration & Analytics:**
  * Automated baseline calibration using robust median and Interquartile Range (IQR) statistics to filter out outliers.
  * Session logging and automated report generation in **CSV**, **JSON**, and **HTML** formats.

#### Controls & Shortcuts:
| Key | Action |
|---|---|
| `q` / `Esc` | Quit session and output summary |
| `c` | Recalibrate baseline face pose and eye metrics |
| `p` | Pause / Resume session tracking |
| `m` | Cycle study mode (`screen` / `book` / `custom`) |
| `l` | Toggle facial landmarks overlay |
| `s` | Toggle in-window settings panel |
| `h` | Toggle historical session progress and stats chart |
| `t` | Toggle strict (focus-gated) vs. wall-clock Pomodoro timer |
| `n` | Skip current break |
| `b` | Extend break (+2 minutes) |
| `[` / `]` | Decrease / Increase distraction sensitivity score |
| `f` | Toggle fake phone detection test |

---

### 2. Hand Mouse (`hand_mouse.py`)
Control your desktop mouse cursor seamlessly using your hand and a standard webcam.

* **Landmark Tracking:** Tracks 21 hand joints using MediaPipe Hands.
* **One-Euro (1€) Adaptive Filter:** Eliminates webcam landmark jitter when holding still while maintaining zero latency during rapid movements.
* **Gesture Mapping:**
  * **Move Cursor:** Point with your index finger extended.
  * **Left Click & Drag:** Pinch thumb and index finger together (uses hysteresis thresholds to prevent rapid clicking).
  * **Right Click:** Pinch thumb and middle finger together.
  * **Scroll:** Extend index and middle fingers together (curling ring and pinky); move vertically.
  * **Toggle Pause/Enable:** Hold an open palm steadily for 1.2 seconds, or press `e`.
* **Cross-Platform Input Backends:** Automatically selects `pynput`, `pyautogui`, or headless `DryRunMouse`.

---

### 3. Age Determiner (`age_determiner.py`)
Estimates demographic age ranges from a live webcam feed or static images.

* **Deep Learning Models:**
  * **Face Detection:** ResNet-10 Single Shot Detector (SSD) Caffe model.
  * **Age Classification:** Levi & Hassner Convolutional Neural Network (CNN) classifying faces into 8 age brackets: `(0-2, 4-6, 8-12, 15-20, 25-32, 38-43, 48-53, 60+)`.
* **Temporal Smoothing:** Averages probability vectors across a 25-frame sliding window to deliver a stable, jitter-free age estimate.
* **Self-Bootstrapping Assets:** Automatically downloads required model weights (`~56 MB`) to `~/.cache/age_determiner/` on first launch.
* **Interactive UI:** Press `b` to toggle live probability distribution bar charts on-screen.

---

### 4. Interactive Chemistry Studio (`chem.py`)
A virtual chemistry workbench combining computer vision and interactive molecular modeling.

* **Periodic Table & Element Database:**
  * Loads comprehensive chemical element data (atomic mass, electronegativity, ionization energy, electron configurations) from [chemistry_data.txt](src/facial_projrect/chemistry_data.txt).
* **Molecular Canvas:**
  * Graph-based representation of molecules (`AtomNode` and `BondEdge`).
  * Add atoms, manipulate bonds (single, double, triple), and validate chemical valency rules in real time.
* **Input Modes:**
  * Supports dual interaction: directly click with a mouse or use webcam hand gestures with pinch-to-grab mechanics.

---

## 🛠️ Installation & Setup

### Requirements
* Python `>= 3.10` (configured with `uv` for modern dependency management)
* Webcam (standard USB or built-in camera)
* OS: Linux (tested), macOS, or Windows

### 1. Clone the Repository
```bash
git clone <repo-url>
cd facial_projrect
```

### 2. Set Up Environment with `uv` (Recommended)
This repository is managed with [`uv`](https://github.com/astral-sh/uv):

```bash
# Install dependencies
uv sync

# Run scripts directly in the virtual environment
uv run study-monitor
```

### 3. Alternative Setup with Standard `pip`
```bash
python3 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -e .
```

---

## 🚀 Usage

You can launch each module using the installed console scripts or directly as Python modules:

### Launch Smart Study Monitor
```bash
# Direct CLI execution
uv run study-monitor

# Or via python module
python3 -m facial_projrect.study_monitor --schedule classic --camera 0

# Useful flags:
#   --mode screen|book|custom
#   --schedule classic|deep|short
#   --work 25.0 --break 5.0
#   --no-phone (disables YOLO phone detection)
#   --export-html session_report.html
#   --self-test (runs built-in unit tests)
```

### Launch Hand Mouse
```bash
# Direct CLI execution
uv run hand-mouse

# Or via python module
python3 -m facial_projrect.hand_mouse --camera 0

# Useful flags:
#   --smooth 1.2 --beta 10.0 (adjust 1-Euro filter sensitivity)
#   --scroll-speed 30.0
#   --dry-run (test tracking without moving the actual OS mouse)
```

### Launch Age Determiner
```bash
# Webcam mode
uv run age-determiner

# Single image mode
python3 -m facial_projrect.age_determiner --image /path/to/portrait.jpg
```

### Launch Chemistry Studio
```bash
uv run chem-studio
# Or:
python3 -m facial_projrect.chem
```

---

## 🧪 Testing

The repository includes built-in unit tests for geometric calculation, PERCLOS time-weighting, and state machine transitions:

```bash
python3 -m facial_projrect.study_monitor --self-test
```

---

## 📂 Project Structure

```text
facial_projrect/
├── pyproject.toml              # Project metadata, dependencies & CLI entrypoints
├── uv.lock                     # Reproducible lockfile
├── README.md                   # Project documentation
├── .gitignore                  # Git ignore rules for caches, models, and artifacts
└── src/
    └── facial_projrect/
        ├── __init__.py         # Package entrypoint
        ├── study_monitor.py    # Focus, drowsiness, head-pose & Pomodoro monitor
        ├── hand_mouse.py       # Hand gesture mouse controller
        ├── age_determiner.py   # Caffe DNN face & age estimation
        ├── chem.py             # Chemistry lab & molecular structure editor
        └── chemistry_data.txt  # Plain-text elemental and reaction database
```

---

## 📄 License
Internal project developed for Computer Vision & HCI research.
