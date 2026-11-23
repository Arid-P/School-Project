# 00 — Computer Vision & Real-Time AI: Master Learning Roadmap

**Document Version:** 2.1 · **Date:** 2026-11-23  
*Changelog v2.1:* Switched Phase 1 test requirement from `unittest` to `pytest` per learner preference for modern, boilerplate-free test suites; updated project path references to `school_project`.  
**Target:** Master the prerequisites to understand, debug, maintain, and extend the senior's `facial-projrect` repository ([`study_monitor.py`](file:///home/hp/facial_projrect/src/facial_projrect/study_monitor.py), [`hand_mouse.py`](file:///home/hp/facial_projrect/src/facial_projrect/hand_mouse.py), [`age_determiner.py`](file:///home/hp/facial_projrect/src/facial_projrect/age_determiner.py), [`chem.py`](file:///home/hp/facial_projrect/src/facial_projrect/chem.py)).  
**Learner Reference:** Calibrated against canonical profile `~/Programing-Workspace/Journey_Docs/01_LEARNER_PROFILE.md`.  
**Status:** Master plan for self-study and peer onboarding.

---

## 📜 The Three Mandatory Invariant Rules

> ### 1. This is a floor, not a ceiling — scope stays open.
> This document defines a baseline path, not an exhaustive boundary. Any AI teaching from this roadmap should still teach any other topic the learner genuinely needs, even if it isn't listed here. Never refuse or deflect a legitimate question just because it falls outside this document's explicit scope.

> ### 2. On completion, open the door further — don't just stop.
> Once every phase here is complete, don't treat the journey as finished. Propose concrete next directions — deeper specializations, adjacent fields, real-world applications (such as embedded edge AI on microcontrollers or ROS for robotics) — based on what the learner actually learned and their original goal. The map is a beginning, not a final destination.

> ### 3. Contained scope only grows or is corrected — never quietly cut.
> Once a topic or atom is included here, don't remove or shrink it later. Expand it with more detail, or — only when genuinely necessary (a factual error, an obsolete tool, a changed requirement) — correct it, recording openly what changed and why, rather than silently deleting the old version.

---

## 🧭 Executive Overview & Learner Baseline

### 1. Goal and End-State
By the end of this roadmap, the learner and their peer will:
1. **Understand every line** across the 4 core sub-systems in `facial-projrect` without relying on black-box explanations.
2. **Independently debug, tune, and modify** real-time computer vision pipelines, mathematical filters, landmark geometry, and deep learning inference sessions.
3. **Extend the senior's codebase** by implementing at least one new production-grade feature (e.g., multi-face focus routing, custom hand gesture recognition, or edge-case alert handling) backed by unit tests and an honest README.

### 2. Verified Baseline vs. Knowledge Gaps (from `01_LEARNER_PROFILE.md`)

| Area | Status in Profile | Translation to this Project |
|---|---|---|
| **Python Core & Loops** | **SOLID** (loops, comprehensions, try/except, default args) | Ready for frame-processing loops and exception handling. |
| **Object-Oriented Programming** | **SOLID** (standard classes, `__init__`, `self`, methods) | Ready for basic classes, but **GAP** in `@dataclass` and state-machine architecture. |
| **Tooling & Environments** | **SOLID** (`uv`, `pyproject.toml`, `uv.lock`, Ubuntu CLI) | Ready to manage project dependencies via `uv run`. |
| **Collections & Data Structures**| **SOLID** (`collections.deque`, lists, dicts, arrays) | Ready for sliding temporal windows and historical metrics buffers. |
| **Git & Version Control** | **SOLID** (branches, merges, resets, conventional commits) | Ready for feature branching and clean commit histories. |
| **Real-Time Mechanics** | **GAP** (`time.monotonic()`, delta-time $dt$, FPS pacing) | **Must Learn:** Real-time event loop timing without clock drift. |
| **Computer Vision (OpenCV)** | **GAP** (NumPy image coordinates, BGR, `VideoCapture`, HUD) | **Must Learn:** Image arrays, video capture, drawing, and UI event loops. |
| **Landmark Tracking (MediaPipe)**| **GAP** (21-point hand skeleton, 468/478 face mesh points) | **Must Learn:** Normalized vs. pixel coordinate conversions and joint topologies. |
| **Applied Vision Geometry** | **GAP** (Vector angles, EAR, MAR, PERCLOS, `solvePnP` 3D pose) | **Must Learn:** Dot products for finger extension, aspect ratios for drowsiness, Perspective-n-Point. |
| **Signal Processing** | **GAP** (Sensor jitter, EMA, One-Euro adaptive filter, hysteresis) | **Must Learn:** Noise filtering to eliminate cursor shake without lag. |
| **Hardware & OS Automation** | **GAP** (`pynput`, `pyautogui`, `subprocess.Popen` audio) | **Must Learn:** OS cursor injection and non-blocking background alerts. |
| **Deep Learning Inference** | **GAP** (OpenCV DNN Caffe models, ONNX Runtime YOLO, NMS) | **Must Learn:** Preprocessing blobs, running forward passes, post-processing anchors. |

### 3. Constraints
* **Platform:** Ubuntu Linux on x86_64, VS Code, Python `>= 3.10` managed by `uv`.
* **Hardware:** Standard built-in/USB webcam. Zero extra budget for hardware sensors.
* **Pacing & Learning Quirks:**
  * Learner retains knowledge **only by building real things** (no toy calculators).
  * Needs explicit, numbered, testable **atoms** with can-do verification criteria.
  * Strong algorithmic comprehension; boilerplate and config setup must be made explicit.

---

## 🧱 The 6-Phase Atom Curriculum

```
Phase 1: Real-Time Python Mechanics (Dataclasses, Monotonic Loop, FSM)
   │
Phase 2: OpenCV (`cv2`) Core & Interactive HUD Rendering
   │
Phase 3: MediaPipe Landmarks & Vector Biometrics (EAR, MAR, Pose)
   │
Phase 4: Signal Filtering, Hysteresis & OS Automation (1€ Filter, pynput)
   │
Phase 5: Deep Learning Inference (OpenCV DNN & ONNX YOLO Detection)
   │
Phase 6: Codebase Integration & Feature Extension
```

---

### Phase 1: Real-Time Python Mechanics & State Design

**Goal:** Master the timing patterns, state machines, and data containers required for game loops and continuous vision streams before touching camera hardware.

#### Atoms
- [ ] **RTM-01.01 (`@dataclass`):** Can explain why `@dataclass` replaces repetitive `__init__`, `__repr__`, and `__eq__` boilerplate, and can write a class using default values and `field(default_factory=list)`.
  * *Codebase anchor:* [`src/facial_projrect/chem.py#L74-L99`](file:///home/hp/facial_projrect/src/facial_projrect/chem.py#L74-L99) (`Element`), [`src/facial_projrect/study_monitor.py#L110`](file:///home/hp/facial_projrect/src/facial_projrect/study_monitor.py#L110) (`MonitorConfig`).
- [ ] **RTM-01.02 (`time.monotonic` vs `time.time`):** Can explain why wall-clock time is dangerous for real-time systems (NTP syncs, clock shifts) and how `time.monotonic()` guarantees non-decreasing timestamps for $\Delta t$ ($dt$) calculations.
  * *Codebase anchor:* [`src/facial_projrect/study_monitor.py#L1705-L1708`](file:///home/hp/facial_projrect/src/facial_projrect/study_monitor.py#L1705-L1708).
- [ ] **RTM-01.03 (Frame Delta & FPS Calculation):** Can calculate running frame rate using instantaneous $dt = t_{\text{now}} - t_{\text{last}}$ and exponential smoothing: $\text{fps} = \text{fps} + (1.0 / dt - \text{fps}) \times 0.1$.
  * *Codebase anchor:* [`src/facial_projrect/hand_mouse.py#L371-L374`](file:///home/hp/facial_projrect/src/facial_projrect/hand_mouse.py#L371-L374).
- [ ] **RTM-01.04 (Finite State Machine in OOP):** Can implement a state machine class with explicit valid states, entry/exit actions, and timer-based transitions (e.g. `WORK` $\rightarrow$ `BREAK`).
  * *Codebase anchor:* [`src/facial_projrect/study_monitor.py#L447-L490`](file:///home/hp/facial_projrect/src/facial_projrect/study_monitor.py#L447-L490) (`Pomodoro`).
- [ ] **RTM-01.05 (Sliding Windows via `deque`):** Can use `collections.deque(maxlen=N)` or manual timestamp eviction (`while q and now - q[0] > window_s: q.popleft()`) to track moving metrics.
  * *Codebase anchor:* [`src/facial_projrect/study_monitor.py#L781-L797`](file:///home/hp/facial_projrect/src/facial_projrect/study_monitor.py#L781-L797) (`blink_rate` & `perclos`).

#### Phase 1 Build: Real-Time Event & Pomodoro Engine CLI
* **Deliverable:** `practice/phase1_pomo_fsm.py`
* **Acceptance Criteria:**
  1. Uses `@dataclass` for session configuration.
  2. Runs a continuous terminal loop paced by `time.monotonic()`.
  3. Transitions between `WORK`, `SHORT_BREAK`, and `PAUSED` states based on elapsed time.
  4. Records rolling average loop tick frequency ($dt$) over the last 100 ticks using a `deque`.
  5. Includes a `--self-test` mode or `pytest` test suite with 3 test cases proving state transitions trigger at exact thresholds.

---

### Phase 2: OpenCV (`cv2`) Core & Interactive HUD

**Goal:** Understand how images are represented in memory, how the webcam event loop operates, and how to build interactive user interfaces directly on raw pixel matrices.

#### Atoms
- [ ] **CV-02.01 (Image Array Anatomy):** Can explain NumPy array shape `(Height, Width, Channels)` in `uint8`, coordinate indexing `frame[y, x]`, and BGR vs RGB color ordering.
- [ ] **CV-02.02 (The VideoCapture Loop):** Can initialize `cv2.VideoCapture(0)`, handle frame drop failures (`if not ok: break`), mirror frames horizontally with `cv2.flip(frame, 1)`, and gracefully close resources with `try...finally`.
  * *Codebase anchor:* [`src/facial_projrect/hand_mouse.py#L346-L370`](file:///home/hp/facial_projrect/src/facial_projrect/hand_mouse.py#L346-L370).
- [ ] **CV-02.03 (Event Polling & Frame Pacing):** Can explain what `cv2.waitKey(wait_ms) & 0xFF` does, why bitwise masking is required, and how to compute dynamic sleep intervals to cap rendering at 30 or 60 FPS.
  * *Codebase anchor:* [`src/facial_projrect/study_monitor.py#L1769-L1772`](file:///home/hp/facial_projrect/study_monitor.py#L1769-L1772).
- [ ] **CV-02.04 (HUD Drawing Primitives):** Can draw rectangles, circles, anti-aliased text (`cv2.LINE_AA`), and colored status tags over webcam frames.
  * *Codebase anchor:* [`src/facial_projrect/hand_mouse.py#L284-L306`](file:///home/hp/facial_projrect/src/facial_projrect/hand_mouse.py#L284-L306).
- [ ] **CV-02.05 (Custom GUI Hit-Testing):** Can implement interactive button bounds `(x0, y0, x1, y1)` and write hit-testing logic that triggers actions when coordinates fall inside the box.
  * *Codebase anchor:* [`src/facial_projrect/chem.py#L514-L527`](file:///home/hp/facial_projrect/src/facial_projrect/chem.py#L514-L527) (`Button`).

#### Phase 2 Build: Interactive Camera Dashboard & Color Tracker
* **Deliverable:** `practice/phase2_camera_hud.py`
* **Acceptance Criteria:**
  1. Opens webcam feed at $640 \times 480$, flips it for natural mirroring.
  2. Renders an upper HUD bar showing real-time FPS, total session time, and active mode.
  3. Displays 3 clickable on-screen buttons (`PAUSE`, `RESET`, `COLOR`).
  4. Supports mouse clicking via `cv2.setMouseCallback` to toggle button states.
  5. Cleanly shuts down on pressing `q` or `ESC`, or closing the window cross.

---

### Phase 3: MediaPipe Tracking & Vector Biometrics

**Goal:** Master landmark extraction, coordinate transformations, vector angle math, and biometric ratio calculations without relying on third-party gesture libraries.

#### Atoms
- [ ] **MP-03.01 (MediaPipe Solution Lifecycle):** Can instantiate `mp.solutions.hands.Hands` and `mp.solutions.face_mesh.FaceMesh` using context managers (`with ... as tracker:`) and configure detection/tracking confidence.
- [ ] **MP-03.02 (Coordinate Normalization):** Can convert normalized floating-point landmarks $(x_n, y_n \in [0.0, 1.0])$ to integer pixel coordinates $(x_p = x_n \cdot W, y_p = y_n \cdot H)$ and understand depth coordinate $z$.
  * *Codebase anchor:* [`src/facial_projrect/hand_mouse.py#L380-L384`](file:///home/hp/facial_projrect/src/facial_projrect/hand_mouse.py#L380-L384).
- [ ] **MP-03.03 (Hand Landmark Topology):** Knows the 21 key landmarks of the human hand: Wrist (0), Thumb (1–4), Index (5–8), Middle (9–12), Ring (13–16), Pinky (17–20).
- [ ] **MP-03.04 (Vector Geometry & Finger Extension):** Can compute the cosine angle between two 2D vectors $\mathbf{v}_1 = \mathbf{p}_{\text{tip}} - \mathbf{p}_{\text{pip}}$ and $\mathbf{v}_2 = \mathbf{p}_{\text{pip}} - \mathbf{p}_{\text{mcp}}$ using dot product and norms to determine if a finger is extended:
  $$\cos\theta = \frac{\mathbf{v}_1 \cdot \mathbf{v}_2}{\|\mathbf{v}_1\| \|\mathbf{v}_2\| + \epsilon}$$
  * *Codebase anchor:* [`src/facial_projrect/hand_mouse.py#L42-L50`](file:///home/hp/facial_projrect/src/facial_projrect/hand_mouse.py#L42-L50).
- [ ] **MP-03.05 (Eye Aspect Ratio - EAR):** Can calculate EAR from eye landmarks to detect blinks and eye closures:
  $$\text{EAR} = \frac{\|p_2 - p_6\| + \|p_3 - p_5\|}{2 \cdot \|p_1 - p_4\|}$$
  * *Codebase anchor:* [`src/facial_projrect/study_monitor.py#L235-L238`](file:///home/hp/facial_projrect/study_monitor.py#L235-L238).
- [ ] **MP-03.06 (Mouth Aspect Ratio - MAR):** Can calculate MAR using vertical mouth opening over horizontal mouth width to detect yawning.
  * *Codebase anchor:* [`src/facial_projrect/study_monitor.py#L240-L243`](file:///home/hp/facial_projrect/study_monitor.py#L240-L243).
- [ ] **MP-03.07 (Head Pose Estimation Intuition):** Can explain conceptually how `cv2.solvePnP` uses a generic 3D face model and 2D landmark projections to solve for rotation vectors and extract Yaw, Pitch, and Roll angles.
  * *Codebase anchor:* [`src/facial_projrect/study_monitor.py#L245-L285`](file:///home/hp/facial_projrect/study_monitor.py#L245-L285).

#### Phase 3 Build: Standalone Blink, Yawn & Gesture Analyzer
* **Deliverable:** `practice/phase3_biometric_monitor.py`
* **Acceptance Criteria:**
  1. Tracks facial landmarks using MediaPipe Face Mesh.
  2. Computes and plots live EAR and MAR curves in a sliding graph overlay.
  3. Detects blinks (EAR $< 0.18$) and tallies total blinks + blink rate per minute.
  4. Flags prolonged eye closure ($> 1.5$ seconds) with a `"MICRO-SLEEP"` visual alert.
  5. Detects yawning when MAR exceeds dynamic threshold for $> 1.0$ second.

---

### Phase 4: Signal Filtering, Hysteresis & OS Automation

**Goal:** Eliminate sensor jitter, prevent state flickering, map camera bounding boxes to desktop resolutions, and automate mouse control safely.

#### Atoms
- [ ] **SIG-04.01 (Sensor Jitter vs. Lag Tradeoff):** Can explain why fixed low-pass averaging causes noticeable lag during fast hand movements and fails to eliminate high-frequency micro-jitter when holding still.
- [ ] **SIG-04.02 (The One-Euro Filter Implementation):** Can trace the mathematical formulation of the $1€$ filter (adaptive cutoff frequency based on rate of change $dx/dt$) and explain parameters `min_cutoff` and `beta`.
  * *Codebase anchor:* [`src/facial_projrect/hand_mouse.py#L53-L79`](file:///home/hp/facial_projrect/src/facial_projrect/hand_mouse.py#L53-L79).
- [ ] **SIG-04.03 (Hysteresis Thresholding):** Can explain why pinch detection requires two thresholds (`PINCH_ON = 0.28`, `PINCH_OFF = 0.38`) to prevent rapid chatter along the boundary.
  * *Codebase anchor:* [`src/facial_projrect/hand_mouse.py#L31`](file:///home/hp/facial_projrect/src/facial_projrect/hand_mouse.py#L31).
- [ ] **SIG-04.04 (Coordinate Mapping & Margins):** Can map a normalized sub-rectangle of the camera frame (e.g. $[0.15, 0.10] \rightarrow [0.85, 0.70]$) to full screen coordinates $[0, 0] \rightarrow [W_{\text{screen}}, H_{\text{screen}}]$ with clamping.
  * *Codebase anchor:* [`src/facial_projrect/hand_mouse.py#L244-L250`](file:///home/hp/facial_projrect/src/facial_projrect/hand_mouse.py#L244-L250).
- [ ] **SIG-04.05 (OS Mouse Injection):** Can control mouse movements, clicks, and scrolling using `pynput.mouse.Controller` and `pyautogui`, and understands why Tkinter is used to fetch screen resolution cross-platform.
  * *Codebase anchor:* [`src/facial_projrect/hand_mouse.py#L82-L134`](file:///home/hp/facial_projrect/src/facial_projrect/hand_mouse.py#L82-L134).
- [ ] **SIG-04.06 (Non-blocking Subprocesses):** Can explain why `os.system` freezes a 30 FPS video loop and can launch external sound/video alerts safely using `subprocess.Popen` with process reaping (`poll()`).
  * *Codebase anchor:* [`src/facial_projrect/study_monitor.py#L400-L440`](file:///home/hp/facial_projrect/study_monitor.py#L400-L440) (`Alerts`), [`src/facial_projrect/study_monitor.py#L606-L658`](file:///home/hp/facial_projrect/study_monitor.py#L606-L658) (`Player`).

#### Phase 4 Build: Standalone Air-Mouse Prototype
* **Deliverable:** `practice/phase4_air_mouse.py`
* **Acceptance Criteria:**
  1. Detects hand position and moves desktop cursor using index finger tip.
  2. Applies `OneEuro` filter: cursor must be rock-steady when hand is held stationary.
  3. Implements hysteresis pinch left-click (thumb + index) and right-click (thumb + middle).
  4. Implements scroll mode when index and middle fingers are extended together.
  5. Includes `--dry-run` flag to visualize virtual cursor and clicks in OpenCV without injecting OS events.

---

### Phase 5: Deep Learning Inference (Caffe & ONNX)

**Goal:** Understand how pre-trained deep neural networks are loaded and executed locally without needing cloud APIs or model training.

#### Atoms
- [ ] **INF-05.01 (Model Weights & Blobs):** Understands the difference between network architecture (`.prototxt`) and pre-trained weights (`.caffemodel`, `.onnx`), and how `cv2.dnn.blobFromImage` prepares input tensors (resizing, scaling, mean subtraction).
  * *Codebase anchor:* [`src/facial_projrect/age_determiner.py#L85-L90`](file:///home/hp/facial_projrect/src/facial_projrect/age_determiner.py#L85-L90).
- [ ] **INF-05.02 (Caffe DNN Forward Pass):** Can load a network via `cv2.dnn.readNetFromCaffe`, feed a blob, run `.forward()`, and unpack confidence scores and bounding boxes.
  * *Codebase anchor:* [`src/facial_projrect/age_determiner.py#L90-L99`](file:///home/hp/facial_projrect/src/facial_projrect/age_determiner.py#L90-L99).
- [ ] **INF-05.03 (Temporal Probability Smoothing):** Can explain why single-frame neural network predictions flicker and how averaging probability vectors over a sliding window (`deque`) stabilizes age classification.
  * *Codebase anchor:* [`src/facial_projrect/age_determiner.py#L102-L130`](file:///home/hp/facial_projrect/src/facial_projrect/age_determiner.py#L102-L130).
- [ ] **INF-05.04 (ONNX Runtime Session):** Can initialize `onnxruntime.InferenceSession` with hardware provider fallbacks (`CUDAExecutionProvider`, `CPUExecutionProvider`).
  * *Codebase anchor:* [`src/facial_projrect/study_monitor.py#L506-L512`](file:///home/hp/facial_projrect/study_monitor.py#L506-L512).
- [ ] **INF-05.05 (YOLO Grid & Stride Decoding):** Understands how YOLO decodes multi-scale feature maps using grid offsets, strides $(8, 16, 32)$, and exponential box dimensions.
  * *Codebase anchor:* [`src/facial_projrect/study_monitor.py#L514-L532`](file:///home/hp/facial_projrect/study_monitor.py#L514-L532).
- [ ] **INF-05.06 (Non-Maximum Suppression - NMS & IoU):** Can compute Intersection-over-Union (IoU) between bounding boxes and explain how `cv2.dnn.NMSBoxes` eliminates redundant duplicate detections.
  * *Codebase anchor:* [`src/facial_projrect/study_monitor.py#L496-L500`](file:///home/hp/facial_projrect/study_monitor.py#L496-L500), [`L549-L555`](file:///home/hp/facial_projrect/study_monitor.py#L549-L555).

#### Phase 5 Build: Self-Downloading Multi-Model Face & Object Scanner
* **Deliverable:** `practice/phase5_model_scanner.py`
* **Acceptance Criteria:**
  1. Checks for local model files in `~/.cache/` and auto-downloads missing weights with size checks.
  2. Runs ResNet-10 Caffe SSD face detector and draws labeled boxes with confidence scores.
  3. Feeds detected face chips to the Levi & Hassner CNN to predict age bracket.
  4. Renders live horizontal probability distribution bars on-screen (toggleable with `b`).
  5. Caps processing FPS and logs average inference latency in milliseconds.

---

### Phase 6: Codebase Integration & Production Extension

**Goal:** Connect all learned atoms directly into your senior's codebase by auditing the code, running self-tests, and shipping a real, verified enhancement.

#### Atoms
- [ ] **INT-06.01 (Architectural Trace):** Can explain the exact responsibilities of all 4 modules:
  * [`src/facial_projrect/study_monitor.py`](file:///home/hp/facial_projrect/src/facial_projrect/study_monitor.py)
  * [`src/facial_projrect/hand_mouse.py`](file:///home/hp/facial_projrect/src/facial_projrect/hand_mouse.py)
  * [`src/facial_projrect/age_determiner.py`](file:///home/hp/facial_projrect/src/facial_projrect/age_determiner.py)
  * [`src/facial_projrect/chem.py`](file:///home/hp/facial_projrect/src/facial_projrect/chem.py)
- [ ] **INT-06.02 (Test Suite Execution):** Can run the built-in test suite (`python3 -m facial_projrect.study_monitor --self-test`) and write new `unittest.TestCase` assertions for biometric calculations.
- [ ] **INT-06.03 (Performance Budgeting):** Can identify performance bottlenecks in the main loop and implement frame throttling (e.g. running object detection only every $N$ frames via modulo `frame_count % N == 0`).
  * *Codebase anchor:* [`src/facial_projrect/study_monitor.py#L1719`](file:///home/hp/facial_projrect/study_monitor.py#L1719).
- [ ] **INT-06.04 (Feature Extension & Conventional Commit):** Can implement a meaningful enhancement, verify it with live terminal runs, document it in `README.md`, and record clean Conventional Commits.

#### Phase 6 Capstone Build: Senior Codebase Feature Enhancement
* **Choose One Real Production Enhancement to Build and Commit:**
  * **Option A (Study Monitor):** Implement a `"Postural Slouch Alert"` using nose-to-shoulder vertical displacement ratio in `study_monitor.py` that triggers an alert when the user slouches for $> 5$ seconds.
  * **Option B (Hand Mouse):** Add a `"Two-Hand Virtual Keyboard"` or `"Air Pinch Double-Click"` gesture with hysteresis verification in `hand_mouse.py`.
  * **Option C (Chemistry Studio):** Add a live 3D molecule rotater or reaction balancer validator in `chem.py` backed by [`chemistry_data.txt`](file:///home/hp/facial_projrect/src/facial_projrect/chemistry_data.txt).
* **Acceptance Criteria:**
  1. Code runs cleanly without dropping baseline frame rate below 25 FPS.
  2. All existing tests in `--self-test` pass with 0 regressions.
  3. Includes new unit tests covering the newly added logic.
  4. Documented in [README.md](file:///home/hp/facial_projrect/README.md) with updated usage flags and controls.

---

## 🧪 Verification Bank: Atomic True/False Checkpoints

Use these 20 atomic statements to audit understanding after completing the phases. Every answer must be justified cold (no notes, no AI help).

### Phase 1 & 2: Real-Time Mechanics & OpenCV
1. `time.time()` is preferred over `time.monotonic()` for video game and camera loops because it reflects UTC timezone accurately. **[True / False]**
2. In OpenCV, an image of size $1280 \times 720$ has a NumPy `.shape` of `(1280, 720, 3)`. **[True / False]**
3. The color tuple `(255, 0, 0)` in OpenCV represents pure Red. **[True / False]**
4. If `cv2.waitKey(1)` is omitted from a `cv2.imshow()` loop, the window will freeze and fail to render frames. **[True / False]**
5. A `@dataclass` without default values can have fields declared after fields that have default values. **[True / False]**

### Phase 3 & 4: MediaPipe, Vector Math & Signal Processing
6. MediaPipe Hand landmarks return coordinates in integer pixels ranging from $0$ to the camera width/height. **[True / False]**
7. Landmark `#8` in MediaPipe Hands corresponds to the tip of the thumb. **[True / False]**
8. If the dot product of two normalized finger segment vectors is close to $1.0$, the finger is straight. **[True / False]**
9. When a person closes their eyes, their Eye Aspect Ratio (EAR) increases. **[True / False]**
10. The One-Euro filter applies stronger smoothing when hand velocity is low, and weaker smoothing when hand velocity is high. **[True / False]**
11. Hysteresis thresholding uses a single fixed threshold to ensure instant state toggling. **[True / False]**
12. Calling `os.system("paplay sound.wav")` inside a frame loop will cause the video stream to drop frames while the sound plays. **[True / False]**

### Phase 5 & 6: Deep Learning Inference & Architecture
13. `cv2.dnn.blobFromImage` performs channel swapping, mean subtraction, and resizing before image tensors enter a neural network. **[True / False]**
14. Non-Maximum Suppression (NMS) increases the number of bounding boxes around a detected object. **[True / False]**
15. In ONNX Runtime, `InferenceSession` requires the model to be retrained on every session start. **[True / False]**
16. Throttling YOLO detection to run every 3rd frame reduces CPU/GPU load while maintaining responsive tracking. **[True / False]**
17. In `study_monitor.py`, strict Pomodoro mode counts study time even when the user is looking away or on their phone. **[True / False]**
18. `pynput.mouse.Controller` requires coordinates scaled between $0.0$ and $1.0$, not screen pixel integers. **[True / False]**
19. `cv2.solvePnP` estimates 3D object rotation and translation from known 3D model points and corresponding 2D image points. **[True / False]**
20. In `chem.py`, atoms are represented as nodes and chemical bonds as edges in an interactive graph data structure. **[True / False]**

*(Answers are audited against terminal evidence and code behavior).*

---

## 📋 Session Log Template

Whenever you complete an atom or build, record it in your notes following the established standard from `~/Programing-Workspace/Journey_Docs/06_CROSS_CUTTING_AND_TEMPLATES.md`:

```markdown
### YYYY-MM-DD — <Phase Name> — <Milestone/Atom Name>
- **Atoms Achieved:** CV-XX.XX, CV-XX.XX
- **Built:** <script path and what it does>
- **Evidence Provided:** <terminal run output, test suite output, commit hash>
- **What Clicked:** <concept in your own words>
- **Struggled With / Pitfalls:** <exact error message or bug encountered>
- **Hours:** <time spent>
- **Next Action:** <next atom/checkpoint>
```

---

## 🚀 Recommended Weekly Schedule (4.5 Hours/Week)

| Session | Duration | Focus Area | Deliverable |
|---|---|---|---|
| **Week 1** | 4.5 h | Phase 1 (Dataclasses, Timing, FSM) + Phase 2 (OpenCV Camera Loop & HUD) | `phase1_pomo_fsm.py` & `phase2_camera_hud.py` |
| **Week 2** | 4.5 h | Phase 3 (MediaPipe Hands/Face + Vector Biometrics EAR/MAR) | `phase3_biometric_monitor.py` |
| **Week 3** | 4.5 h | Phase 4 (1€ Filter, Hysteresis & `pynput` Air Mouse) | `phase4_air_mouse.py` |
| **Week 4** | 4.5 h | Phase 5 (Caffe Age CNN & ONNX YOLO Phone Detection) | `phase5_model_scanner.py` |
| **Week 5** | 4.5 h | Phase 6 (Senior Codebase Deep Dive & Self-Test Suite) | Full trace of `study_monitor.py` & `hand_mouse.py` |
| **Week 6** | 4.5 h | Capstone Feature Build, Documentation & Git Commit | PR/Commit with verified new feature + unit tests |
