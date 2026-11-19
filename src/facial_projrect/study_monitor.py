#Keys:
#  q / Esc : Quit                   c : Recalibrate
#  m       : Cycle study mode       p : Pause / Resume
#  l       : Toggle landmarks       f : Fake phone test
#  n       : Skip current break     b : Extend break (+2m)
#  t       : Toggle strict/wall Pomodoro timer
#  s       : Toggle settings panel  h : Toggle history & stats view
# [ / ]   : Adjust score sensitivity
from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import os
import platform
import shutil
import subprocess
import sys
import time
import unittest
import urllib.request
import uuid
from collections import deque
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np

#Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("StudyMonitor")

#Landmarks
R_EYE = [33, 160, 158, 133, 153, 144]
L_EYE = [362, 385, 387, 263, 373, 380]
MOUTH_V = [(13, 14), (82, 87), (312, 317)]
MOUTH_H = (78, 308)
R_IRIS, L_IRIS = 468, 473
R_CORNERS, L_CORNERS = (33, 133), (362, 263)
R_LIDS, L_LIDS = (159, 145), (386, 374)

REQUIRED_LANDMARKS = sorted(
    set(
        R_EYE
        + L_EYE
        + [a for pair in MOUTH_V for a in pair]
        + list(MOUTH_H)
        + [R_IRIS, L_IRIS]
        + [1, 152, 33, 263, 61, 291, 10, 234, 454, 168, 159, 145, 386, 374]
    )
)

# 10-point 3D generic face model (#24)
POSE_IDX = [1, 152, 33, 263, 61, 291, 10, 234, 454, 168]
MODEL_3D = np.array(
    [
        (0.0, 0.0, 0.0),          # 1: Nose tip
        (0.0, 330.0, 65.0),       # 152: Chin
        (-225.0, -170.0, 135.0),  # 33: Right eye outer corner
        (225.0, -170.0, 135.0),   # 263: Left eye outer corner
        (-150.0, 150.0, 125.0),   # 61: Right mouth corner
        (150.0, 150.0, 125.0),    # 291: Left mouth corner
        (0.0, -330.0, 110.0),     # 10: Forehead top
        (-300.0, -30.0, 240.0),   # 234: Right cheek/tragion
        (300.0, -30.0, 240.0),    # 454: Left cheek/tragion
        (0.0, -190.0, 50.0),      # 168: Nasion (bridge of nose)
    ],
    dtype=np.float64,
)

PHONE_MIN_BYTES = {"nano": 3_000_000, "tiny": 19_000_000, "s": 35_000_000}
APP_DIR = Path.home() / ".config" / "study_monitor"
PHONE_CACHE = Path.home() / ".cache" / "study_monitor"
COCO_CELL_PHONE = 67

POMODORO_SCHEDULES = {
    "classic": (25.0, 5.0),
    "deep": (50.0, 10.0),
    "short": (15.0, 3.0),
}

COLORS = {
    "FOCUSED": (80, 200, 80),
    "THINKING": (200, 200, 60),
    "DISTRACTED": (0, 165, 255),
    "DROWSY": (60, 60, 255),
    "AWAY": (160, 160, 160),
    "FACE_NOT_DETECTED": (140, 140, 180),
    "UNKNOWN": (120, 120, 180),
    "BREAK": (255, 180, 60),
    "CALIBRATING": (0, 220, 255),
    "PAUSED": (160, 160, 160),
    "PHONE": (200, 0, 255),
}
FONT = cv2.FONT_HERSHEY_SIMPLEX
WINDOW = "Smart Study Monitor"


# Configuration
@dataclass
class MonitorConfig:
    """Centralized configuration supporting user profiles & JSON persistence (#66, #79, #80)."""

    profile: str = "default"
    mode: str = "screen"  # screen, book, custom
    cal_duration_s: float = 3.0
    cal_min_samples: int = 30
    ear_closed_ratio: float = 0.72
    blink_min_s: float = 0.04
    blink_max_s: float = 0.45
    prolonged_blink_s: float = 0.85
    microsleep_s: float = 1.5
    mar_yawn_delta: float = 0.38
    mar_yawn_min: float = 0.55
    yawn_min_s: float = 1.0
    perclos_window_s: float = 60.0
    perclos_drowsy: float = 0.20
    away_grace_s: float = 2.5
    recal_prompt_s: float = 20.0
    thinking_grace_s: float = 2.5
    yaw_ok: float = 14.0
    pitch_up_ok: float = 15.0
    pitch_down_screen: float = 14.0
    pitch_down_book: float = 42.0
    pitch_down_custom: float = 28.0
    roll_ok: float = 18.0
    gaze_x_ok: float = 0.16
    gaze_y_ok: float = 0.22
    weight_yaw: float = 2.2
    weight_pitch: float = 2.2
    weight_roll: float = 1.2
    weight_gaze: float = 85.0
    weight_eye_close: float = 25.0
    distract_on: float = 60.0
    distract_off: float = 70.0
    distract_alert_s: float = 10.0
    low_blink_rate: float = 6.0
    min_brightness: float = 35.0
    max_reproj_err: float = 12.0
    max_landmark_jump_ratio: float = 0.35
    pose_every_n: int = 2
    camera_fov_deg: float = 60.0
    daily_goal_min: float = 120.0
    weekly_goal_min: float = 600.0
    strict_pomodoro: bool = True
    retention_days: int = 90
    alert_distract: bool = True
    alert_drowsy: bool = True
    alert_yawn: bool = True
    alert_blink: bool = True
    alert_pomo: bool = True
    custom_sound: str = ""
    # Saved calibration baselines (#79)
    ear_l0: float = 0.28
    ear_r0: float = 0.28
    ear_std: float = 0.02
    mar0: float = 0.15
    yaw0: float = 0.0
    pitch0: float = 0.0
    roll0: float = 0.0
    gaze_x0: float = 0.5
    gaze_y0: float = 0.5
    model_scale_x: float = 1.0
    model_scale_y: float = 1.0

    @classmethod
    def load(cls, profile: str) -> "MonitorConfig":
        APP_DIR.mkdir(parents=True, exist_ok=True)
        path = APP_DIR / f"profile_{profile}.json"
        cfg = cls(profile=profile)
        if path.exists():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                for k, v in data.items():
                    if hasattr(cfg, k):
                        setattr(cfg, k, v)
                logger.info("Loaded profile '%s' from %s", profile, path)
            except Exception as e:
                logger.warning("Could not load profile %s: %s", path, e)
        return cfg

    def save(self) -> None:
        APP_DIR.mkdir(parents=True, exist_ok=True)
        path = APP_DIR / f"profile_{self.profile}.json"
        try:
            path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
        except OSError as e:
            logger.warning("Could not save profile %s: %s", path, e)


# -------------------------------------------------------- Geometry & Detection
def dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


def validate_landmarks(lm, w: int, h: int) -> Optional[np.ndarray]:
    """Check required landmark indices individually rather than hard-failing on <478 (#2)."""
    max_idx = max(REQUIRED_LANDMARKS)
    if len(lm) <= max_idx:
        return None
    pts = np.zeros((len(lm), 2), dtype=np.float64)
    for i, p in enumerate(lm):
        if not (math.isfinite(p.x) and math.isfinite(p.y)):
            return None
        pts[i, 0] = p.x * w
        pts[i, 1] = p.y * h
    return pts


def select_primary_face(multi_face_landmarks, w: int, h: int) -> Optional[np.ndarray]:
    """Select the largest/closest valid face when multiple faces are present (#1)."""
    best_pts = None
    best_area = -1.0
    for face_lm in multi_face_landmarks:
        pts = validate_landmarks(face_lm.landmark, w, h)
        if pts is None:
            continue
        xs, ys = pts[REQUIRED_LANDMARKS, 0], pts[REQUIRED_LANDMARKS, 1]
        area = float((np.max(xs) - np.min(xs)) * (np.max(ys) - np.min(ys)))
        if area > best_area:
            best_area = area
            best_pts = pts
    return best_pts


def eye_aspect_ratio(p: np.ndarray, idx: List[int]) -> float:
    p1, p2, p3, p4, p5, p6 = (p[i] for i in idx)
    return (dist(p2, p6) + dist(p3, p5)) / (2.0 * dist(p1, p4) + 1e-6)


def mouth_aspect_ratio(p: np.ndarray) -> float:
    v = np.mean([dist(p[a], p[b]) for a, b in MOUTH_V])
    return float(v / (dist(p[MOUTH_H[0]], p[MOUTH_H[1]]) + 1e-6))


def estimate_head_pose(
    p: np.ndarray,
    w: int,
    h: int,
    fov_deg: float = 60.0,
    scale_x: float = 1.0,
    scale_y: float = 1.0,
    dist_coeffs: Optional[np.ndarray] = None,
) -> Optional[Tuple[float, float, float, float]]:
    """
    Estimate (yaw, pitch, roll, reproj_error) using a 10-point 3D model (#21-#26).
    Pitch > 0 means looking down.
    """
    img = np.array([p[i] for i in POSE_IDX], dtype=np.float64)
    model = MODEL_3D.copy()
    model[:, 0] *= scale_x
    model[:, 1] *= scale_y

    focal = (w / 2.0) / math.tan(math.radians(max(20.0, min(120.0, fov_deg)) / 2.0))
    cam = np.array([[focal, 0.0, w / 2.0], [0.0, focal, h / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    dcoeffs = np.zeros((4, 1), dtype=np.float64) if dist_coeffs is None else dist_coeffs

    ok, rvec, tvec = cv2.solvePnP(model, img, cam, dcoeffs, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return None

    proj, _ = cv2.projectPoints(model, rvec, tvec, cam, dcoeffs)
    reproj_err = float(np.mean(np.linalg.norm(proj.reshape(-1, 2) - img, axis=1)))

    rmat, _ = cv2.Rodrigues(rvec)
    pitch, yaw, roll = cv2.RQDecomp3x3(rmat)[0]
    if pitch > 90:
        pitch -= 180
    elif pitch < -90:
        pitch += 180
    if roll > 90:
        roll -= 180
    elif roll < -90:
        roll += 180
    return float(yaw), float(pitch), float(roll), reproj_err


def gaze_2d(p: np.ndarray, yaw: float = 0.0, pitch: float = 0.0) -> Tuple[float, float, float]:
    """
    Calculate separate left/right 2D iris ratios (gx, gy, eye_agreement) with head-pose
    compensation (#27, #28, #29).
    """
    gx_list, gy_list = [], []
    for iris, (c1, c2), (top, bot) in (
        (R_IRIS, R_CORNERS, R_LIDS),
        (L_IRIS, L_CORNERS, L_LIDS),
    ):
        a = p[c1]
        v_h = p[c2] - a
        gx = float(np.dot(p[iris] - a, v_h) / (np.dot(v_h, v_h) + 1e-6))

        t = p[top]
        v_v = p[bot] - t
        gy = float(np.dot(p[iris] - t, v_v) / (np.dot(v_v, v_v) + 1e-6))

        gx_list.append(float(np.clip(gx, 0.0, 1.0)))
        gy_list.append(float(np.clip(gy, 0.0, 1.0)))

    # Reliability check between left and right eyes (#29)
    diff = abs(gx_list[0] - gx_list[1]) + abs(gy_list[0] - gy_list[1])
    agreement = float(np.clip(1.0 - diff * 1.5, 0.0, 1.0))

    # Head-pose perspective compensation (#28)
    gx_comp = float(np.mean(gx_list)) - 0.0025 * yaw
    gy_comp = float(np.mean(gy_list)) - 0.0025 * pitch
    return float(np.clip(gx_comp, 0.0, 1.0)), float(np.clip(gy_comp, 0.0, 1.0)), agreement


def robust_median_iqr(values: List[float]) -> Tuple[float, float]:
    """Outlier-resistant median and IQR-based standard deviation estimate (#9)."""
    if not values:
        return 0.0, 0.01
    arr = np.asarray(values, dtype=np.float64)
    q25, q50, q75 = np.percentile(arr, [25, 50, 75])
    iqr = max(1e-5, float(q75 - q25))
    valid = arr[(arr >= q25 - 1.5 * iqr) & (arr <= q75 + 1.5 * iqr)]
    if len(valid) == 0:
        valid = arr
    return float(np.median(valid)), float(np.std(valid) + 1e-4)


def exp_smooth(prev: float, target: float, dt: float, tau: float = 0.12) -> float:
    """FPS-independent time-constant exponential smoothing (#53)."""
    if tau <= 1e-5 or dt <= 0.0:
        return target
    alpha = 1.0 - math.exp(-dt / tau)
    return prev + alpha * (target - prev)


def fmt(sec: float) -> str:
    sec_i = max(0, int(round(sec)))
    h, r = divmod(sec_i, 3600)
    m, s = divmod(r, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


# ----------------------------------------------------- Cross-Platform Alerts
class Alerts:
    """Cross-platform notifications with priority, cooldowns, and alert history (#54-#58)."""

    LINUX_SOUNDS = [
        "/usr/share/sounds/freedesktop/stereo/message.oga",
        "/usr/share/sounds/freedesktop/stereo/bell.oga",
    ]
    MAC_SOUNDS = ["/System/Library/Sounds/Glass.aiff", "/System/Library/Sounds/Ping.aiff"]

    def __init__(self, cfg: MonitorConfig, enabled: bool = True):
        self.cfg = cfg
        self.enabled = enabled
        self.sys_name = platform.system()
        self.last: Dict[str, float] = {}
        self.history: Deque[Tuple[str, str, str, str]] = deque(maxlen=100)
        self.notify_bin = shutil.which("notify-send")
        self.paplay_bin = shutil.which("paplay")
        self.afplay_bin = shutil.which("afplay")
        self.osascript_bin = shutil.which("osascript")

    def _resolve_sound(self) -> Optional[str]:
        if self.cfg.custom_sound and Path(self.cfg.custom_sound).expanduser().exists():
            return str(Path(self.cfg.custom_sound).expanduser())
        candidates = self.MAC_SOUNDS if self.sys_name == "Darwin" else self.LINUX_SOUNDS
        return next((s for s in candidates if Path(s).exists()), None)

    def fire(
        self,
        key: str,
        title: str,
        msg: str,
        cooldown: float = 30.0,
        priority: str = "normal",
    ) -> bool:
        if not self.enabled:
            return False
        # Per-category alert filtering (#56)
        if key == "distract" and not self.cfg.alert_distract:
            return False
        if key == "drowsy" and not self.cfg.alert_drowsy:
            return False
        if key == "yawn" and not self.cfg.alert_yawn:
            return False
        if key == "blink" and not self.cfg.alert_blink:
            return False
        if key == "pomo" and not self.cfg.alert_pomo:
            return False

        t = time.monotonic()
        if t - self.last.get(key, -1e9) < cooldown:
            return False
        self.last[key] = t
        stamp = datetime.now().strftime("%H:%M:%S")
        self.history.append((stamp, key, priority, f"{title}: {msg}"))

        try:
            if self.sys_name == "Linux" and self.notify_bin:
                urg = "critical" if priority == "high" else "normal"
                subprocess.Popen(
                    [self.notify_bin, "-u", urg, "-a", "Study Monitor", title, msg],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            elif self.sys_name == "Darwin" and self.osascript_bin:
                script = f'display notification "{msg}" with title "{title}"'
                subprocess.Popen(
                    [self.osascript_bin, "-e", script],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
        except Exception as e:
            logger.debug("Notification error: %s", e)

        sound = self._resolve_sound()
        try:
            if self.sys_name == "Linux" and self.paplay_bin and sound:
                subprocess.Popen(
                    [self.paplay_bin, sound],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            elif self.sys_name == "Darwin" and self.afplay_bin and sound:
                subprocess.Popen(
                    [self.afplay_bin, sound],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            elif self.sys_name == "Windows":
                import winsound

                winsound.MessageBeep()
            else:
                sys.stdout.write("\a")
                sys.stdout.flush()
        except Exception:
            pass
        return True


# --------------------------------------------------------------- Pomodoro (#38-#43)
class Pomodoro:
    """Supports strict focus-gated or wall-clock timers, break skipping & extensions."""

    def __init__(self, work_min: float, break_min: float, strict: bool = True):
        if work_min <= 0 or break_min <= 0:
            raise ValueError("Pomodoro work and break durations must be > 0 minutes.")
        self.work_s = work_min * 60.0
        self.break_s = break_min * 60.0
        self.strict = strict
        self.phase = "WORK"
        self.elapsed = 0.0
        self.done = 0

    def tick(self, dt: float, focused: bool) -> Optional[str]:
        if dt <= 0:
            return None
        if self.phase == "WORK":
            if focused or not self.strict:
                self.elapsed += dt
            if self.elapsed >= self.work_s:
                self.phase, self.elapsed = "BREAK", 0.0
                self.done += 1
                return "break_start"
        else:
            self.elapsed += dt
            if self.elapsed >= self.break_s:
                self.phase, self.elapsed = "WORK", 0.0
                return "work_start"
        return None

    def skip_break(self) -> bool:
        if self.phase == "BREAK":
            self.phase, self.elapsed = "WORK", 0.0
            return True
        return False

    def extend_break(self, extra_sec: float = 120.0) -> bool:
        if self.phase == "BREAK":
            self.elapsed = max(-extra_sec, self.elapsed - extra_sec)
            return True
        return False

    @property
    def remaining(self) -> float:
        total = self.work_s if self.phase == "WORK" else self.break_s
        return max(0.0, total - self.elapsed)


# ------------------------------------------------------------ Phone + Video
def box_iou(a, b) -> float:
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


class PhoneDetector:
    SIZES = {"nano": 416, "tiny": 416, "s": 640}

    def __init__(self, path: Path, size: int, conf: float = 0.30, nms_thr: float = 0.45):
        import onnxruntime as ort

        avail = ort.get_available_providers()
        providers = [p for p in ("CUDAExecutionProvider", "CoreMLExecutionProvider", "CPUExecutionProvider") if p in avail]
        self.sess = ort.InferenceSession(str(path), providers=providers or ["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0].name
        self.size, self.conf, self.nms_thr = size, conf, nms_thr
        grids, strides = [], []
        for st in (8, 16, 32):
            n = size // st
            xv, yv = np.meshgrid(np.arange(n), np.arange(n))
            grids.append(np.stack((xv, yv), 2).reshape(-1, 2))
            strides.append(np.full((n * n, 1), st))
        self.grids, self.strides = np.concatenate(grids), np.concatenate(strides)

    def detect(self, frame: np.ndarray, cls: int = COCO_CELL_PHONE):
        h, w = frame.shape[:2]
        r = min(self.size / h, self.size / w)
        nh, nw = int(h * r), int(w * r)
        pad = np.full((self.size, self.size, 3), 114, np.uint8)
        pad[:nh, :nw] = cv2.resize(frame, (nw, nh))
        blob = np.ascontiguousarray(pad.transpose(2, 0, 1)[None], dtype=np.float32)
        out = self.sess.run(None, {self.inp: blob})[0][0].copy()
        out[:, :2] = (out[:, :2] + self.grids) * self.strides
        out[:, 2:4] = np.exp(out[:, 2:4]) * self.strides
        sc = out[:, 4] * out[:, 5 + cls]
        keep = np.where(sc >= self.conf)[0]
        if not keep.size:
            return []
        o, sc = out[keep], sc[keep]
        xyxy = (
            np.stack(
                [
                    o[:, 0] - o[:, 2] / 2,
                    o[:, 1] - o[:, 3] / 2,
                    o[:, 0] + o[:, 2] / 2,
                    o[:, 1] + o[:, 3] / 2,
                ],
                1,
            )
            / r
        )
        idx = cv2.dnn.NMSBoxes(
            [[float(a), float(b), float(c - a), float(d - b)] for a, b, c, d in xyxy],
            sc.tolist(),
            self.conf,
            self.nms_thr,
        )
        idx = np.array(idx).reshape(-1)
        return [(*np.clip(xyxy[i], 0, [w, h, w, h]).tolist(), float(sc[i])) for i in idx]


def load_phone_detector(name: str) -> Optional[PhoneDetector]:
    try:
        import onnxruntime  # noqa: F401
    except ImportError:
        logger.info("Phone detection is OFF: install onnxruntime to enable.")
        return None
    PHONE_CACHE.mkdir(parents=True, exist_ok=True)
    path = PHONE_CACHE / f"yolox_{name}.onnx"
    if not path.exists() or path.stat().st_size < PHONE_MIN_BYTES[name]:
        part = path.with_suffix(".part")
        try:
            logger.info("Downloading YOLOX-%s phone detector model...", name)
            urllib.request.urlretrieve(PHONE_URL.format(name), part)
            part.rename(path)
        except Exception as e:
            part.unlink(missing_ok=True)
            logger.warning("Phone detection OFF: download failed (%s).", e)
            return None
    try:
        return PhoneDetector(path, PhoneDetector.SIZES[name])
    except Exception as e:
        logger.warning("Phone detection OFF: model load failed (%s).", e)
        return None


class PhoneWatch:
    def __init__(self, confirm_s: float = 2.0, release_s: float = 3.0, gap_s: float = 1.0):
        self.confirm_s, self.release_s, self.gap_s = confirm_s, release_s, gap_s
        self.first: Optional[float] = None
        self.last_seen: float = -1e9
        self.active: bool = False

    def update(self, seen: bool, now: float) -> bool:
        if seen:
            self.last_seen = now
            if self.first is None:
                self.first = now
        elif self.first is not None and now - self.last_seen > self.gap_s:
            self.first = None
        if not self.active:
            if self.first is not None and now - self.first >= self.confirm_s:
                self.active = True
        elif now - self.last_seen >= self.release_s:
            self.active, self.first = False, None
        return self.active


class Player:
    def __init__(self, cmd: List[str]):
        self.cmd, self.proc = cmd, None

    @classmethod
    def create(cls, video: Path, volume: int = 100, fullscreen: bool = False, max_height: int = 720):
        ffplay, mpv = shutil.which("ffplay"), shutil.which("mpv")
        if ffplay:
            cmd = [
                ffplay,
                "-autoexit",
                "-nostats",
                "-loglevel",
                "error",
                "-window_title",
                "Phone detected",
                "-volume",
                str(int(volume)),
                "-vf",
                f"scale=-2:min({int(max_height)}\\,ih)",
            ]
            if fullscreen:
                cmd.append("-fs")
            return cls(cmd + [str(video)])
        if mpv:
            cmd = [mpv, "--really-quiet", f"--volume={int(volume)}"]
            if fullscreen:
                cmd.append("--fs")
            return cls(cmd + [str(video)])
        return None

    @property
    def playing(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def play(self) -> None:
        if not self.playing:
            self.proc = subprocess.Popen(
                self.cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True
            )

    def stop(self) -> None:
        if self.playing and self.proc:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.proc.kill()

    def reap(self) -> None:
        if self.proc is not None and self.proc.poll() is not None:
            self.proc = None


# --------------------------------------------------------------------- Tracker
class Tracker:
    """Core visual engagement & drowsiness state machine addressing Limitations #1-#53."""

    def __init__(self, cfg: MonitorConfig, alerts: Alerts, work_min: float, break_min: float):
        now = time.monotonic()
        self.session_id = uuid.uuid4().hex[:10]
        self.cfg = cfg
        self.alerts = alerts
        self.pomo = Pomodoro(work_min, break_min, strict=cfg.strict_pomodoro)
        self.t0 = now
        self.started = datetime.now()
        self.paused = False
        self.pts: Optional[np.ndarray] = None
        self.prev_pts: Optional[np.ndarray] = None
        self.seeded = False

        # Left/right independent eye measurements & 2D gaze (#7, #27, #29)
        self.ear_l, self.ear_r, self.ear = 0.28, 0.28, 0.28
        self.mar = 0.15
        self.yaw, self.pitch, self.roll = 0.0, 0.0, 0.0
        self.gaze_x, self.gaze_y, self.gaze_agree = 0.5, 0.5, 1.0
        self.reproj_err = 0.0
        self.brightness = 128.0
        self.low_light = False
        self.confidence = 1.0

        # Baselines & calibration quality (#8, #9, #10, #18, #75)
        self.ear_thresh_l = max(0.14, cfg.ear_l0 * cfg.ear_closed_ratio)
        self.ear_thresh_r = max(0.14, cfg.ear_r0 * cfg.ear_closed_ratio)
        self.calibrating = True
        self.cal_start = now
        self.cal_quality = 0.0
        self.cal: Dict[str, List[float]] = {
            "ear_l": [],
            "ear_r": [],
            "mar": [],
            "yaw": [],
            "pitch": [],
            "roll": [],
            "gx": [],
            "gy": [],
            "w_ratio": [],
            "h_ratio": [],
        }

        # Eye closure, blink classification & time-weighted PERCLOS (#11, #12, #14, #47)
        self.closed_t = 0.0
        self.microsleep_flag = False
        self.drowsy_until = 0.0
        self.blinks: Deque[float] = deque()
        self.blinks_normal = 0
        self.blinks_prolonged = 0
        self.pcl: Deque[Tuple[float, float, bool]] = deque()  # (timestamp, dt_actual, is_closed)
        self.yawn_t = 0.0
        self.yawn_active = False
        self.yawns = 0
        self.yawn_new = False
        self.obs_start = now

        # Visual engagement score & state machine (#31, #36, #37, #46)
        self.score = 100.0
        self.low_t = 0.0
        self.high_t = 0.0
        self.gaze_away_t = 0.0
        self.attn = "FOCUSED"
        self.drowsy = False
        self.status = "CALIBRATING"
        self.status_since = now
        self.last_face = now
        self.face = False
        self.needs_recal_prompt = False
        self.frame_count = 0

        # Comprehensive time accounting (#44, #45)
        self.t_focused = 0.0
        self.t_thinking = 0.0
        self.t_distracted = 0.0
        self.t_away = 0.0
        self.t_face_missing = 0.0
        self.t_unknown = 0.0
        self.t_drowsy = 0.0
        self.t_calibrating = 0.0
        self.t_paused = 0.0
        self.t_break = 0.0
        self.t_phone = 0.0

        self.distraction_events = 0
        self.drowsy_events = 0
        self.phone_events = 0
        self.phone_started = False
        self.score_sum = 0.0
        self.score_t = 0.0
        self.conf_sum = 0.0
        self.last_state_save = now

    # ---- Controls
    def start_calibration(self, now: Optional[float] = None) -> None:
        t = time.monotonic() if now is None else now
        self.calibrating = True
        self.cal_start = t
        self.cal = {k: [] for k in self.cal}
        self.status = "CALIBRATING"
        self.needs_recal_prompt = False

    def toggle_pause(self) -> None:
        self.paused = not self.paused
        self.last_face = time.monotonic()

    def toggle_mode(self) -> None:
        modes = ["screen", "book", "custom"]
        idx = (modes.index(self.cfg.mode) + 1) % len(modes) if self.cfg.mode in modes else 0
        self.cfg.mode = modes[idx]

    @property
    def cal_progress(self) -> float:
        time_prog = (time.monotonic() - self.cal_start) / max(0.5, self.cfg.cal_duration_s)
        samp_prog = len(self.cal["ear_l"]) / max(1, self.cfg.cal_min_samples)
        return float(min(1.0, min(time_prog, samp_prog)))

    # ---- Metrics
    def blink_rate(self, now: float) -> Optional[float]:
        while self.blinks and now - self.blinks[0] > 60.0:
            self.blinks.popleft()
        elapsed = now - self.obs_start
        if elapsed < 20.0:
            return None
        return len(self.blinks) * 60.0 / min(elapsed, 60.0)

    def perclos(self, now: float) -> Optional[float]:
        """Time-weighted PERCLOS calculation (#14, #47)."""
        while self.pcl and now - self.pcl[0][0] > self.cfg.perclos_window_s:
            self.pcl.popleft()
        total_dt = sum(dt for _, dt, _ in self.pcl)
        if total_dt < 15.0:
            return None
        closed_dt = sum(dt for _, dt, is_closed in self.pcl if is_closed)
        return float(closed_dt / total_dt)

    def _finish_calibration(self, now: float) -> None:
        """Compute outlier-resistant baselines, adaptive EAR ratios, and calibration quality (#8-#10, #18, #75)."""
        el_med, el_std = robust_median_iqr(self.cal["ear_l"])
        er_med, er_std = robust_median_iqr(self.cal["ear_r"])
        mar_med, _ = robust_median_iqr(self.cal["mar"])
        yaw_med, yaw_std = robust_median_iqr(self.cal["yaw"])
        pitch_med, pitch_std = robust_median_iqr(self.cal["pitch"])
        roll_med, _ = robust_median_iqr(self.cal["roll"])
        gx_med, _ = robust_median_iqr(self.cal["gx"])
        gy_med, _ = robust_median_iqr(self.cal["gy"])

        self.cfg.ear_l0, self.cfg.ear_r0 = el_med, er_med
        self.cfg.ear_std = 0.5 * (el_std + er_std)
        self.cfg.mar0 = mar_med
        self.cfg.yaw0, self.cfg.pitch0, self.cfg.roll0 = yaw_med, pitch_med, roll_med
        self.cfg.gaze_x0, self.cfg.gaze_y0 = gx_med, gy_med

        # Personalize 3D face proportions (#21)
        if self.cal["w_ratio"]:
            self.cfg.model_scale_x = float(np.clip(np.median(self.cal["w_ratio"]), 0.8, 1.25))
            self.cfg.model_scale_y = float(np.clip(np.median(self.cal["h_ratio"]), 0.8, 1.25))

        # Adaptive closed-eye threshold based on user baseline and variance (#10)
        adaptive_l = min(el_med * self.cfg.ear_closed_ratio, el_med - 2.5 * el_std)
        adaptive_r = min(er_med * self.cfg.ear_closed_ratio, er_med - 2.5 * er_std)
        self.ear_thresh_l = float(np.clip(adaptive_l, 0.12, 0.27))
        self.ear_thresh_r = float(np.clip(adaptive_r, 0.12, 0.27))

        # Calibration quality score (0..100%) based on stability (#4, #75)
        pose_jitter = yaw_std + pitch_std
        ear_jitter = (el_std + er_std) * 50.0
        self.cal_quality = float(np.clip(100.0 - pose_jitter * 4.0 - ear_jitter * 10.0, 20.0, 100.0))

        self.calibrating = False
        self.obs_start = now
        self.blinks.clear()
        self.pcl.clear()
        self.score, self.attn = 100.0, "FOCUSED"
        self.low_t = self.high_t = self.closed_t = 0.0
        self.status, self.status_since = "FOCUSED", now
        self.cfg.save()
        logger.info(
            "Calibration complete (Quality %.0f%%): EAR_L=%.2f EAR_R=%.2f Yaw0=%.1f Pitch0=%.1f",
            self.cal_quality,
            self.ear_thresh_l,
            self.ear_thresh_r,
            self.cfg.yaw0,
            self.cfg.pitch0,
        )

    def _check_landmark_quality(self, pts: np.ndarray) -> float:
        """Confidence & stability validation for facial landmarks (#5, #37)."""
        face_size = dist(pts[33], pts[263]) + 1e-6
        if face_size < 25.0:
            return 0.1
        jump_penalty = 0.0
        if self.prev_pts is not None:
            mean_shift = float(np.mean(np.linalg.norm(pts[POSE_IDX] - self.prev_pts[POSE_IDX], axis=1)))
            if mean_shift / face_size > self.cfg.max_landmark_jump_ratio:
                jump_penalty = 0.6
        self.prev_pts = pts.copy()
        light_pen = 0.35 if self.low_light else 0.0
        reproj_pen = min(0.4, max(0.0, (self.reproj_err - 5.0) / 15.0))
        conf = 1.0 - jump_penalty - light_pen - reproj_pen
        return float(np.clip(conf, 0.0, 1.0))

    def _measure(self, pts: np.ndarray, w: int, h: int, dt_actual: float, dt_clamped: float, now: float) -> None:
        self.pts = pts
        self.frame_count += 1

        raw_el = eye_aspect_ratio(pts, R_EYE)
        raw_er = eye_aspect_ratio(pts, L_EYE)
        raw_mar = mouth_aspect_ratio(pts)

        # Throttle solvePnP if configured (#49)
        pose = None
        if not self.seeded or self.frame_count % max(1, self.cfg.pose_every_n) == 0:
            pose = estimate_head_pose(
                pts,
                w,
                h,
                self.cfg.camera_fov_deg,
                self.cfg.model_scale_x,
                self.cfg.model_scale_y,
            )

        if pose is not None:
            yaw_raw, pitch_raw, roll_raw, reproj = pose
            self.reproj_err = reproj
            # Reject high reprojection error poses (#25)
            if reproj <= self.cfg.max_reproj_err:
                if not self.seeded:
                    self.yaw, self.pitch, self.roll = yaw_raw, pitch_raw, roll_raw
                else:
                    self.yaw = exp_smooth(self.yaw, yaw_raw, dt_clamped, 0.12)
                    self.pitch = exp_smooth(self.pitch, pitch_raw, dt_clamped, 0.12)
                    self.roll = exp_smooth(self.roll, roll_raw, dt_clamped, 0.15)

        gx_raw, gy_raw, agree = gaze_2d(pts, self.yaw - self.cfg.yaw0, self.pitch - self.cfg.pitch0)
        self.gaze_agree = agree
        if not self.seeded:
            self.ear_l, self.ear_r = raw_el, raw_er
            self.mar = raw_mar
            self.gaze_x, self.gaze_y = gx_raw, gy_raw
            self.seeded = True
        else:
            self.ear_l = exp_smooth(self.ear_l, raw_el, dt_clamped, 0.05)
            self.ear_r = exp_smooth(self.ear_r, raw_er, dt_clamped, 0.05)
            self.mar = exp_smooth(self.mar, raw_mar, dt_clamped, 0.08)
            if agree > 0.35:
                self.gaze_x = exp_smooth(self.gaze_x, gx_raw, dt_clamped, 0.10)
                self.gaze_y = exp_smooth(self.gaze_y, gy_raw, dt_clamped, 0.10)

        self.ear = 0.5 * (self.ear_l + self.ear_r)
        self.confidence = self._check_landmark_quality(pts)

        # Time-based calibration with valid sample filtering (#8, #9)
        if self.calibrating:
            if self.confidence >= 0.45 and raw_mar < 0.45 and raw_el > 0.15 and raw_er > 0.15:
                self.cal["ear_l"].append(raw_el)
                self.cal["ear_r"].append(raw_er)
                self.cal["mar"].append(raw_mar)
                self.cal["yaw"].append(self.yaw)
                self.cal["pitch"].append(self.pitch)
                self.cal["roll"].append(self.roll)
                self.cal["gx"].append(gx_raw)
                self.cal["gy"].append(gy_raw)
                # Geometric face proportions for 3D model scaling (#21)
                eye_span = dist(pts[33], pts[263]) + 1e-6
                nose_chin = dist(pts[1], pts[152]) + 1e-6
                self.cal["w_ratio"].append((eye_span / nose_chin) / (450.0 / 330.0))
                self.cal["h_ratio"].append(1.0)

            elapsed_cal = now - self.cal_start
            if elapsed_cal >= self.cfg.cal_duration_s and len(self.cal["ear_l"]) >= self.cfg.cal_min_samples:
                self._finish_calibration(now)
            return

        # Continuous head-pose-aware EAR scaling (#13)
        pitch_down = max(0.0, self.pitch - self.cfg.pitch0)
        pose_factor = float(np.clip(1.0 - 0.008 * max(0.0, pitch_down - 8.0), 0.72, 1.0))
        closed_l = self.ear_l < (self.ear_thresh_l * pose_factor)
        closed_r = self.ear_r < (self.ear_thresh_r * pose_factor)
        # Require both eyes closed or significant bilateral drop (#7)
        both_closed = (closed_l and closed_r) or (self.ear < 0.5 * (self.ear_thresh_l + self.ear_thresh_r) * pose_factor * 0.92)

        if both_closed:
            self.closed_t += dt_actual
            if self.closed_t >= self.cfg.microsleep_s and not self.microsleep_flag:
                self.microsleep_flag = True
                self.drowsy_until = now + 10.0
        else:
            if self.cfg.blink_min_s <= self.closed_t <= self.cfg.blink_max_s:
                self.blinks.append(now)
                self.blinks_normal += 1
            elif self.cfg.blink_max_s < self.closed_t < self.cfg.microsleep_s:
                self.blinks.append(now)
                self.blinks_prolonged += 1
            self.closed_t = 0.0
            self.microsleep_flag = False

        self.pcl.append((now, dt_actual, both_closed))

        # Personalized yawning detection combining MAR baseline delta + duration (#17, #18)
        yawn_thr = max(self.cfg.mar_yawn_min, self.cfg.mar0 + self.cfg.mar_yawn_delta)
        if self.mar > yawn_thr and abs(self.yaw - self.cfg.yaw0) < 30.0:
            self.yawn_t += dt_actual
            if self.yawn_t >= self.cfg.yawn_min_s and not self.yawn_active:
                self.yawn_active = True
                self.yawns += 1
                self.yawn_new = True
        else:
            self.yawn_t, self.yawn_active = 0.0, False

    def _raw_score(self) -> float:
        """Configurable visual engagement heuristic incorporating yaw, pitch, roll, 2D gaze, and eye closure (#26, #27, #32-#36)."""
        pen = 0.0
        yaw_dev = abs(self.yaw - self.cfg.yaw0)
        pen += min(45.0, max(0.0, yaw_dev - self.cfg.yaw_ok) * self.cfg.weight_yaw)

        pitch_dev = self.pitch - self.cfg.pitch0
        down_map = {
            "screen": self.cfg.pitch_down_screen,
            "book": self.cfg.pitch_down_book,
            "custom": self.cfg.pitch_down_custom,
        }
        down_ok = down_map.get(self.cfg.mode, self.cfg.pitch_down_screen)
        if pitch_dev > down_ok:
            pen += min(40.0, (pitch_dev - down_ok) * self.cfg.weight_pitch)
        elif pitch_dev < -self.cfg.pitch_up_ok:
            pen += min(40.0, (-pitch_dev - self.cfg.pitch_up_ok) * self.cfg.weight_pitch)

        roll_dev = abs(self.roll - self.cfg.roll0)
        if roll_dev > self.cfg.roll_ok:
            pen += min(20.0, (roll_dev - self.cfg.roll_ok) * self.cfg.weight_roll)

        if self.closed_t < 0.2 and self.gaze_agree > 0.35:
            gx_dev = abs(self.gaze_x - self.cfg.gaze_x0)
            gy_dev = abs(self.gaze_y - self.cfg.gaze_y0)
            g_excess = max(0.0, gx_dev - self.cfg.gaze_x_ok) + max(0.0, gy_dev - self.cfg.gaze_y_ok)
            if g_excess > 0.0:
                # Reduced penalty during brief cognitive thinking glances (#31)
                mult = 0.35 if self.gaze_away_t < self.cfg.thinking_grace_s else 1.0
                pen += min(25.0, g_excess * self.cfg.weight_gaze * mult)

        if self.closed_t > 0.4:
            pen += min(50.0, self.closed_t * self.cfg.weight_eye_close)

        return max(0.0, 100.0 - pen)

    def update(
        self,
        pts: Optional[np.ndarray],
        w: int,
        h: int,
        dt_actual: float,
        Now: float,
        phone: bool = False,
        frame_brightness: Optional[float] = None,
    ) -> None:
        dt_clamped = min(max(dt_actual, 1e-4), 0.25)

        if frame_brightness is not None:
            self.brightness = frame_brightness
            self.low_light = frame_brightness < self.cfg.min_brightness

        self.face = pts is not None
        if self.face and pts is not None:
            if Now - self.last_face > self.cfg.recal_prompt_s and not self.calibrating:
                self.needs_recal_prompt = True
            self.last_face = Now
            self._measure(pts, w, h, dt_actual, dt_clamped, Now)
        else:
            self.pts = None
            self.prev_pts = None
            self.closed_t = 0.0
            self.confidence = 0.0

        # State accounting for non-active states (#45)
        if self.calibrating:
            self.status = "CALIBRATING"
            self.t_calibrating += dt_actual
            return
        if self.paused:
            self.status = "PAUSED"
            self.t_paused += dt_actual
            return
        if self.pomo.phase == "BREAK":
            self.status = "BREAK"
            self.t_break += dt_actual
            if self.pomo.tick(dt_actual, False) == "work_start":
                self.alerts.fire("pomo", "Break over", "Back to work. Good luck!", 0, priority="high")
            return

        missing_dur = Now - self.last_face
        away = missing_dur > self.cfg.away_grace_s

        if not self.face:
            self.drowsy = False
            if self.low_light:
                new_status = "UNKNOWN"
            elif away:
                new_status = "AWAY"
            else:
                new_status = "FACE_NOT_DETECTED"
        elif self.confidence < 0.30:
            new_status = "UNKNOWN"
        else:
            # Track brief gaze-only excursions as THINKING before DISTRACTED (#31)
            gx_dev = abs(self.gaze_x - self.cfg.gaze_x0)
            gy_dev = abs(self.gaze_y - self.cfg.gaze_y0)
            head_steady = abs(self.yaw - self.cfg.yaw0) <= self.cfg.yaw_ok and abs(self.pitch - self.cfg.pitch0) <= 20.0
            if head_steady and (gx_dev > self.cfg.gaze_x_ok or gy_dev > self.cfg.gaze_y_ok):
                self.gaze_away_t += dt_actual
            else:
                self.gaze_away_t = 0.0

            raw = self._raw_score()
            self.score = exp_smooth(self.score, raw, dt_clamped, 0.25)

            if self.score < self.cfg.distract_on:
                self.low_t += dt_actual
                self.high_t = 0.0
            elif self.score >= self.cfg.distract_off:
                self.high_t += dt_actual
                self.low_t = 0.0

            if self.attn in ("FOCUSED", "THINKING") and self.low_t >= 1.5:
                self.attn = "DISTRACTED"
                self.distraction_events += 1
            elif self.attn == "DISTRACTED" and self.high_t >= 1.0:
                self.attn = "FOCUSED"
            elif self.attn == "FOCUSED" and 0.4 <= self.gaze_away_t < self.cfg.thinking_grace_s:
                self.attn = "THINKING"
            elif self.attn == "THINKING" and self.gaze_away_t == 0.0:
                self.attn = "FOCUSED"

            p = self.perclos(Now)
            self.drowsy = (Now < self.drowsy_until) or (
                (p is not None and p > self.cfg.perclos_drowsy)
                or (p is not None and p > self.cfg.perclos_drowsy * 0.75 and self.yawns > 0)
            )
            new_status = "PHONE" if phone else ("DROWSY" if self.drowsy else self.attn)

        if new_status != self.status:
            if new_status == "DROWSY":
                self.drowsy_events += 1
            elif new_status == "PHONE":
                self.phone_events += 1
                self.phone_started = True
            self.status, self.status_since = new_status, Now

        # Full time-bucket accounting (#45)
        if new_status == "FOCUSED":
            self.t_focused += dt_actual
        elif new_status == "THINKING":
            self.t_thinking += dt_actual
            self.t_focused += dt_actual
        elif new_status == "DISTRACTED":
            self.t_distracted += dt_actual
        elif new_status == "AWAY":
            self.t_away += dt_actual
        elif new_status == "FACE_NOT_DETECTED":
            self.t_face_missing += dt_actual
        elif new_status == "UNKNOWN":
            self.t_unknown += dt_actual
        elif new_status == "DROWSY":
            self.t_drowsy += dt_actual
        elif new_status == "PHONE":
            self.t_phone += dt_actual

        if self.face and self.confidence >= 0.30:
            self.score_sum += self.score * dt_actual
            self.conf_sum += self.confidence * dt_actual
            self.score_t += dt_actual

        ev = self.pomo.tick(dt_actual, new_status in ("FOCUSED", "THINKING"))
        if ev == "break_start":
            self.alerts.fire(
                "pomo",
                "Pomodoro complete",
                "Take a break. Look away from the screen and stretch.",
                0,
                priority="high",
            )

        # Contextual alerts (#56, #57)
        if new_status == "DISTRACTED" and Now - self.status_since >= self.cfg.distract_alert_s:
            self.alerts.fire("distract", "Back to it", "You've looked away for a while.", 30)
        if new_status == "DROWSY":
            self.alerts.fire(
                "drowsy",
                "Visual drowsiness indicators",
                "Consider a short break, water, or stretching.",
                60,
                priority="high",
            )
        if self.yawn_new:
            self.yawn_new = False
            self.alerts.fire("yawn", "Yawning detected", "Consider a quick break.", 120)
        rate = self.blink_rate(Now)
        if rate is not None and rate < self.cfg.low_blink_rate and new_status == "FOCUSED":
            self.alerts.fire("blink", "Blink more", "Low blink rate: rest your eyes (20-20-20).", 300)

        # Periodic session recovery snapshot (#40)
        if Now - self.last_state_save >= 15.0:
            self.last_state_save = Now
            self.save_recovery_snapshot()

    def save_recovery_snapshot(self) -> None:
        try:
            APP_DIR.mkdir(parents=True, exist_ok=True)
            snap = APP_DIR / "active_session_recovery.json"
            snap.write_text(json.dumps(self.summary(), indent=2), encoding="utf-8")
        except OSError:
            pass

    def summary(self) -> dict:
        dur = time.monotonic() - self.t0
        avg_score = self.score_sum / self.score_t if self.score_t else 0.0
        avg_conf = self.conf_sum / self.score_t if self.score_t else 0.0
        return {
            "session_id": self.session_id,
            "profile": self.cfg.profile,
            "mode": self.cfg.mode,
            "date": self.started.strftime("%Y-%m-%d"),
            "start": self.started.strftime("%H:%M:%S"),
            "duration": dur,
            "focused": self.t_focused,
            "thinking": self.t_thinking,
            "distracted": self.t_distracted,
            "away": self.t_away,
            "face_missing": self.t_face_missing,
            "unknown": self.t_unknown,
            "drowsy": self.t_drowsy,
            "calibrating": self.t_calibrating,
            "paused": self.t_paused,
            "break": self.t_break,
            "phone": self.t_phone,
            "distraction_events": self.distraction_events,
            "drowsy_events": self.drowsy_events,
            "phone_events": self.phone_events,
            "yawns": self.yawns,
            "blinks": self.blinks_normal + self.blinks_prolonged,
            "blinks_prolonged": self.blinks_prolonged,
            "avg_score": avg_score,
            "avg_confidence": avg_conf,
            "cal_quality": self.cal_quality,
            "pomodoros": self.pomo.done,
        }


# --------------------------------------------------- Storage & Analytics (#59-#64, #78)
LOG_HEADER = [
    "session_id",
    "profile",
    "mode",
    "date",
    "start",
    "duration_min",
    "focused_min",
    "distracted_min",
    "away_min",
    "unknown_min",
    "drowsy_min",
    "break_min",
    "paused_min",
    "calibrating_min",
    "phone_min",
    "distraction_events",
    "drowsy_events",
    "phone_events",
    "yawns",
    "blinks",
    "blinks_prolonged",
    "avg_visual_engagement",
    "avg_confidence",
    "cal_quality",
    "pomodoros",
]


def apply_retention_policy(path: Path, retention_days: int) -> None:
    """Prune CSV records older than retention_days (#64)."""
    if retention_days <= 0 or not path.exists():
        return
    cutoff = (datetime.now() - timedelta(days=retention_days)).strftime("%Y-%m-%d")
    try:
        with path.open("r", newline="", encoding="utf-8") as f:
            rows = list(csv.reader(f))
        if len(rows) <= 1 or rows[0] != LOG_HEADER:
            return
        date_idx = LOG_HEADER.index("date")
        kept = [rows[0]] + [r for r in rows[1:] if len(r) > date_idx and r[date_idx] >= cutoff]
        if len(kept) < len(rows):
            with path.open("w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerows(kept)
    except OSError as e:
        logger.warning("Could not apply retention policy on %s: %s", path, e)


def save_log(
    tr: Tracker,
    csv_path: Path,
    json_export: Optional[Path] = None,
    html_export: Optional[Path] = None,
) -> Optional[Path]:
    s = tr.summary()
    if s["duration"] < 10:
        return None
    try:
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        if csv_path.exists():
            with csv_path.open("r", encoding="utf-8") as f:
                first = f.readline().strip().split(",")
            if first and first != LOG_HEADER:
                backup = csv_path.with_name(f"{csv_path.stem}_legacy_{datetime.now():%Y%m%d%H%M%S}.csv")
                csv_path.rename(backup)
        is_new = not csv_path.exists()
        with csv_path.open("a", newline="", encoding="utf-8") as f:
            wr = csv.writer(f)
            if is_new:
                wr.writerow(LOG_HEADER)
            wr.writerow(
                [
                    s["session_id"],
                    s["profile"],
                    s["mode"],
                    s["date"],
                    s["start"],
                    f"{s['duration'] / 60:.2f}",
                    f"{s['focused'] / 60:.2f}",
                    f"{s['distracted'] / 60:.2f}",
                    f"{(s['away'] + s['face_missing']) / 60:.2f}",
                    f"{s['unknown'] / 60:.2f}",
                    f"{s['drowsy'] / 60:.2f}",
                    f"{s['break'] / 60:.2f}",
                    f"{s['paused'] / 60:.2f}",
                    f"{s['calibrating'] / 60:.2f}",
                    f"{s['phone'] / 60:.2f}",
                    s["distraction_events"],
                    s["drowsy_events"],
                    s["phone_events"],
                    s["yawns"],
                    s["blinks"],
                    s["blinks_prolonged"],
                    f"{s['avg_score']:.1f}",
                    f"{s['avg_confidence'] * 100:.0f}",
                    f"{s['cal_quality']:.0f}",
                    s["pomodoros"],
                ]
            )
        apply_retention_policy(csv_path, tr.cfg.retention_days)

        if json_export:
            json_export.parent.mkdir(parents=True, exist_ok=True)
            payload = {**s, "alerts_history": list(tr.alerts.history)}
            json_export.write_text(json.dumps(payload, indent=2), encoding="utf-8")

        if html_export:
            html_export.parent.mkdir(parents=True, exist_ok=True)
            html_export.write_text(
                f"""<!DOCTYPE html><html><head><meta charset='utf-8'><title>Study Session {s['session_id']}</title>
                <style>body{{font-family:sans-serif;max-width:680px;margin:2rem auto;line-height:1.6}}</style></head>
                <body><h2>Smart Study Monitor Report ({s['date']} {s['start']})</h2>
                <p><b>Session ID:</b> {s['session_id']} | <b>Profile:</b> {s['profile']} | <b>Mode:</b> {s['mode']}</p>
                <ul>
                  <li><b>Total Duration:</b> {fmt(s['duration'])}</li>
                  <li><b>Focused Time:</b> {fmt(s['focused'])} (Pomodoros: {s['pomodoros']})</li>
                  <li><b>Distracted Time:</b> {fmt(s['distracted'])} ({s['distraction_events']} events)</li>
                  <li><b>Drowsy Time:</b> {fmt(s['drowsy'])} ({s['drowsy_events']} events, {s['yawns']} yawns)</li>
                  <li><b>Phone Time:</b> {fmt(s['phone'])} ({s['phone_events']} events)</li>
                  <li><b>Visual Engagement Score:</b> {s['avg_score']:.1f}/100 (Confidence: {s['avg_confidence']*100:.0f}%)</li>
                </ul></body></html>""",
                encoding="utf-8",
            )
        return csv_path
    except OSError as e:
        logger.error("Failed to save session log to %s: %s", csv_path, e)
        return None


def compute_historical_progress(csv_path: Path) -> Tuple[float, float, List[Tuple[str, float]]]:
    """Compute today's focused minutes, last 7 days' focused minutes, and daily bar trend (#43, #63, #74)."""
    today_str = datetime.now().strftime("%Y-%m-%d")
    week_cutoff = (datetime.now() - timedelta(days=7)).strftime("%Y-%m-%d")
    daily_totals: Dict[str, float] = {}
    today_min = 0.0
    week_min = 0.0
    if not csv_path.exists():
        return 0.0, 0.0, []
    try:
        with csv_path.open("r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                d = row.get("date", "")
                foc = float(row.get("focused_min", "0") or 0.0)
                if d == today_str:
                    today_min += foc
                if d >= week_cutoff:
                    week_min += foc
                    daily_totals[d] = daily_totals.get(d, 0.0) + foc
    except Exception:
        pass
    recent_days = sorted(daily_totals.items())[-7:]
    return today_min, week_min, recent_days


# --------------------------------------------------- Interface & Overlay (#73-#76)
def put(img: np.ndarray, text: str, org: Tuple[int, int], scale: float, color: Tuple[int, int, int], thick: int = 1):
    cv2.putText(img, text, org, FONT, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, FONT, scale, color, thick, cv2.LINE_AA)


def draw_overlay(
    frame: np.ndarray,
    tr: Tracker,
    fps: float,
    prof_ms: Tuple[float, float, float],
    show_landmarks: bool,
    show_settings: bool,
    show_history: bool,
    hist_stats: Tuple[float, float, List[Tuple[str, float]]],
    now: float,
    phone_boxes=(),
) -> None:
    h, w = frame.shape[:2]
    s = h / 480.0
    fs, th, lh = 0.46 * s, (1 if s < 1.4 else 2), int(20 * s)
    color = COLORS.get(tr.status, (255, 255, 255))

    if show_landmarks and tr.pts is not None:
        for i in R_EYE + L_EYE + [R_IRIS, L_IRIS, 13, 14, 78, 308]:
            cv2.circle(frame, (int(tr.pts[i][0]), int(tr.pts[i][1])), 2, (0, 255, 255), -1)

    for bx1, by1, bx2, by2, bsc in phone_boxes:
        cv2.rectangle(frame, (int(bx1), int(by1)), (int(bx2), int(by2)), COLORS["PHONE"], 2)
        put(frame, f"phone {bsc:.2f}", (int(bx1), max(14, int(by1) - 6)), 0.5 * s, COLORS["PHONE"], 1)

    rate = tr.blink_rate(now)
    p = tr.perclos(now)
    today_m, week_m, recent_days = hist_stats
    cur_today = today_m + tr.t_focused / 60.0

    lines = [
        f"Visual Engagement: {tr.score:.0f}/100  (Conf {tr.confidence * 100:.0f}%)",
        f"Focused {fmt(tr.t_focused)}   Distracted {fmt(tr.t_distracted)} ({tr.distraction_events})",
        f"Away {fmt(tr.t_away + tr.t_face_missing)}   Unknown {fmt(tr.t_unknown)}",
        f"{tr.pomo.phase} {fmt(tr.pomo.remaining)} left (done {tr.pomo.done}) [{'STRICT' if tr.pomo.strict else 'WALL'}]",
        f"EAR L:{tr.ear_l:.2f} R:{tr.ear_r:.2f}   Blinks {'--' if rate is None else f'{rate:.0f}'}/m",
        f"PERCLOS {'--' if p is None else f'{p * 100:.0f}%'}   MAR {tr.mar:.2f}   Yawns {tr.yawns}",
        f"Yaw {tr.yaw - tr.cfg.yaw0:+.0f} Pitch {tr.pitch - tr.cfg.pitch0:+.0f} Roll {tr.roll - tr.cfg.roll0:+.0f}",
        f"Gaze dX:{tr.gaze_x - tr.cfg.gaze_x0:+.2f} dY:{tr.gaze_y - tr.cfg.gaze_y0:+.2f}  CalQ:{tr.cal_quality:.0f}%",
        f"Goal Today: {cur_today:.0f}/{tr.cfg.daily_goal_min:.0f}m  Mode: {tr.cfg.mode.upper()}",
    ]

    pad, pw = int(10 * s), int(365 * s)
    big, bar_h = int(32 * s), int(13 * s)
    ph = pad * 2 + big + bar_h + int(10 * s) + len(lines) * lh
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (10 + pw, 10 + ph), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.60, frame, 0.40, 0, frame)

    x, y = 10 + pad, 10 + pad + int(22 * s)
    put(frame, tr.status, (x, y), 0.85 * s, color, 2 if s < 1.4 else 3)
    y += int(10 * s)
    bw = pw - 2 * pad - int(50 * s)
    cv2.rectangle(frame, (x, y), (x + bw, y + bar_h), (90, 90, 90), 1)
    sc = max(0.0, min(100.0, tr.score))
    bc = (80, 200, 80) if sc >= 70 else (0, 165, 255) if sc >= 60 else (60, 60, 255)
    cv2.rectangle(frame, (x + 1, y + 1), (x + 1 + int((bw - 2) * sc / 100), y + bar_h - 1), bc, -1)
    put(frame, f"{sc:.0f}", (x + bw + int(8 * s), y + bar_h), fs * 1.1, (255, 255, 255), th)
    y += bar_h + int(8 * s)
    for ln in lines:
        y += lh
        put(frame, ln, (x, y), fs, (235, 235, 235), th)

    # Performance profiling HUD (#52)
    det_ms, pose_ms, ui_ms = prof_ms
    put(
        frame,
        f"{fps:.0f} FPS (det:{det_ms:.0f}ms)",
        (w - int(185 * s), int(24 * s)),
        fs,
        (200, 200, 200),
        th,
    )

    # Low lighting & recalibration banners (#3, #6)
    if tr.low_light:
        put(
            frame,
            "WARNING: Low lighting reduces landmark reliability",
            (w - int(390 * s), int(50 * s)),
            fs,
            (0, 165, 255),
            th,
        )
    if tr.needs_recal_prompt:
        put(
            frame,
            "Face returned after long absence: press 'c' to recalibrate",
            (w - int(430 * s), int(72 * s)),
            fs,
            (0, 220, 255),
            th,
        )

    # Interactive Settings / History side panels (#73, #74)
    if show_settings or show_history:
        rx0, ry0 = w - int(350 * s) - 10, int(90 * s)
        rpw, rph = int(350 * s), int(230 * s)
        sub = frame.copy()
        cv2.rectangle(sub, (rx0, ry0), (rx0 + rpw, ry0 + rph), (25, 25, 35), -1)
        cv2.addWeighted(sub, 0.75, frame, 0.25, 0, frame)
        ty = ry0 + int(24 * s)
        if show_settings:
            put(frame, "SETTINGS PANEL ('s' to close)", (rx0 + 10, ty), fs * 1.05, (0, 220, 255), th)
            for sln in (
                f"Profile: {tr.cfg.profile}  |  Mode ('m'): {tr.cfg.mode}",
                f"Pomodoro Timer ('t'): {'Strict Focus' if tr.pomo.strict else 'Wall Clock'}",
                f"Break Controls: 'n' skip | 'b' +2m extend",
                f"Distract Threshold ('[' / ']'): {tr.cfg.distract_on:.0f}",
                f"PERCLOS Window: {tr.cfg.perclos_window_s:.0f}s (Thr {tr.cfg.perclos_drowsy*100:.0f}%)",
                f"Alerts Active: {'YES' if tr.alerts.enabled else 'NO'} (History: {len(tr.alerts.history)})",
            ):
                ty += lh
                put(frame, sln, (rx0 + 10, ty), fs * 0.92, (220, 220, 220), th)
        elif show_history:
            put(frame, "STUDY HISTORY ('h' to close)", (rx0 + 10, ty), fs * 1.05, (80, 200, 80), th)
            ty += lh
            put(
                frame,
                f"Today: {cur_today:.1f}m / {tr.cfg.daily_goal_min:.0f}m  |  7-Day: {week_m + tr.t_focused/60:.1f}m",
                (rx0 + 10, ty),
                fs * 0.92,
                (230, 230, 230),
                th,
            )
            for d_str, d_min in recent_days[-5:]:
                ty += lh
                bar_len = int(min(140 * s, (d_min / max(1.0, tr.cfg.daily_goal_min)) * 120 * s))
                put(frame, f"{d_str[-5:]}: {d_min:4.0f}m", (rx0 + 10, ty), fs * 0.9, (200, 200, 200), th)
                cv2.rectangle(
                    frame,
                    (rx0 + int(120 * s), ty - int(10 * s)),
                    (rx0 + int(120 * s) + bar_len, ty - 2),
                    (80, 200, 80),
                    -1,
                )

    put(
        frame,
        "q quit | c cal | m mode | p pause | n/b break | t timer | s settings | h history",
        (10, h - int(12 * s)),
        fs * 0.85,
        (200, 200, 200),
        th,
    )

    cx = w // 2
    if tr.calibrating:
        put(
            frame,
            "Calibrating: look at your screen, sit naturally",
            (max(10, cx - int(260 * s)), h // 2),
            0.7 * s,
            COLORS["CALIBRATING"],
            th + 1,
        )
        bw2 = int(300 * s)
        cv2.rectangle(
            frame,
            (cx - bw2 // 2, h // 2 + int(15 * s)),
            (cx - bw2 // 2 + int(bw2 * tr.cal_progress), h // 2 + int(30 * s)),
            COLORS["CALIBRATING"],
            -1,
        )
    elif tr.status == "BREAK":
        put(
            frame,
            "Break time: stretch & look away ('n' skip, 'b' +2m)",
            (max(10, cx - int(290 * s)), h // 2),
            0.68 * s,
            COLORS["BREAK"],
            th + 1,
        )
    elif tr.status == "PHONE":
        put(
            frame,
            "Phone detected: put it away",
            (max(10, cx - int(210 * s)), h // 2),
            0.8 * s,
            COLORS["PHONE"],
            th + 1,
        )
    elif tr.status in ("AWAY", "FACE_NOT_DETECTED"):
        put(
            frame,
            f"{tr.status}: focus timer paused",
            (max(10, cx - int(200 * s)), h // 2),
            0.7 * s,
            COLORS["AWAY"],
            th + 1,
        )


# ----------------------------------------------------- Built-in Unit Tests (#67)
class StudyMonitorTests(unittest.TestCase):
    def test_ear_and_mar(self):
        pts = np.zeros((478, 2), dtype=np.float64)
        # Construct open right eye [33, 160, 158, 133, 153, 144]
        pts[33], pts[133] = [0.0, 0.0], [10.0, 0.0]
        pts[160], pts[144] = [3.0, -3.0], [3.0, 3.0]
        pts[158], pts[153] = [7.0, -3.0], [7.0, 3.0]
        self.assertAlmostEqual(eye_aspect_ratio(pts, R_EYE), 0.6, places=3)

    def test_time_weighted_perclos(self):
        cfg = MonitorConfig()
        tr = Tracker(cfg, Alerts(cfg, enabled=False), 25, 5)
        tr.pcl.append((10.0, 10.0, True))
        tr.pcl.append((20.0, 30.0, False))
        self.assertAlmostEqual(tr.perclos(25.0), 0.25, places=3)

    def test_pomodoro_controls(self):
        pomo = Pomodoro(1.0, 1.0, strict=True)
        self.assertIsNone(pomo.tick(30.0, focused=False))
        self.assertEqual(pomo.elapsed, 0.0)
        self.assertEqual(pomo.tick(60.0, focused=True), "break_start")
        self.assertEqual(pomo.phase, "BREAK")
        self.assertTrue(pomo.skip_break())
        self.assertEqual(pomo.phase, "WORK")


# --------------------------------------------------------------- CLI & Main
def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Smart Study Monitor v2.0")
    ap.add_argument("--camera", type=int, default=0, help="camera index (default 0)")
    ap.add_argument("--profile", default="default", help="user profile name (default: default)")
    ap.add_argument("--mode", choices=["screen", "book", "custom"], default=None)
    ap.add_argument("--schedule", choices=list(POMODORO_SCHEDULES.keys()), default=None,
                    help="preset Pomodoro schedule (classic=25/5, deep=50/10, short=15/3)")
    ap.add_argument("--work", type=float, default=25.0, help="focused minutes per pomodoro (>0)")
    ap.add_argument("--break", dest="brk", type=float, default=5.0, help="break minutes (>0)")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--max-fps", type=float, default=30.0, help="processing FPS cap (#48)")
    ap.add_argument("--log-path", type=Path, default=Path.home() / "study_monitor_log.csv",
                    help="CSV log file path (#59)")
    ap.add_argument("--export-json", type=Path, default=None, help="export session summary to JSON (#78)")
    ap.add_argument("--export-html", type=Path, default=None, help="export session report to HTML (#78)")
    ap.add_argument("--no-alerts", action="store_true")
    ap.add_argument("--no-log", action="store_true")
    ap.add_argument("--no-phone", action="store_true")
    ap.add_argument("--phone-video", default="pr.mp4")
    ap.add_argument("--phone-model", choices=["nano", "tiny", "s"], default="tiny")
    ap.add_argument("--phone-seconds", type=float, default=2.0)
    ap.add_argument("--phone-every", type=int, default=3)
    ap.add_argument("--phone-cooldown", type=float, default=30.0)
    ap.add_argument("--volume", type=int, default=100)
    ap.add_argument("--video-fullscreen", action="store_true")
    ap.add_argument("--stop-on-phone-away", action="store_true")
    ap.add_argument("--self-test", action="store_true", help="run built-in unit tests and exit")
    args = ap.parse_args()

    # Validate CLI arguments (#38, #71)
    if args.schedule:
        args.work, args.brk = POMODORO_SCHEDULES[args.schedule]
    if args.work <= 0 or args.brk <= 0:
        ap.error("--work and --break durations must be positive numbers.")
    if not (160 <= args.width <= 7680 and 120 <= args.height <= 4320):
        ap.error("--width and --height must be within valid camera bounds (160x120 to 7680x4320).")
    if args.camera < 0:
        ap.error("--camera index must be >= 0.")
    if args.phone_every < 1:
        ap.error("--phone-every must be >= 1.")
    if not (0 <= args.volume <= 100):
        ap.error("--volume must be between 0 and 100.")
    return args


def main() -> None:
    args = parse_args()
    if args.self_test:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(StudyMonitorTests)
        res = unittest.TextTestRunner(verbosity=2).run(suite)
        sys.exit(0 if res.wasSuccessful() else 1)

    try:
        import mediapipe as mp
        face_mesh = mp.solutions.face_mesh
    except (ImportError, AttributeError):
        sys.exit("MediaPipe error. Run: pip install mediapipe==0.10.21")

    cfg = MonitorConfig.load(args.profile)
    if args.mode:
        cfg.mode = args.mode

    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    if not cap.isOpened():
        sys.exit(f"Could not open camera {args.camera}. Check `ls /dev/video*` or try --camera 1")

    alerts = Alerts(cfg, enabled=not args.no_alerts)
    tr = Tracker(cfg, alerts, args.work, args.brk)
    hist_stats = compute_historical_progress(args.log_path)

    phone_det = None if args.no_phone else load_phone_detector(args.phone_model)
    phone_watch = PhoneWatch(args.phone_seconds)
    player: Optional[Player] = None
    video = Path(args.phone_video).expanduser()
    if not video.exists() and (Path(__file__).resolve().parent / video.name).exists():
        video = Path(__file__).resolve().parent / video.name
    if video.exists():
        player = Player.create(video, args.volume, args.video_fullscreen)

    show_landmarks = True
    show_settings = False
    show_history = False
    fps = 0.0
    last = time.monotonic()
    min_frame_interval = 1.0 / max(1.0, args.max_fps)
    ignore_boxes, phone_boxes = [], []
    last_phone_seen, last_play = -1e9, -1e9
    fake_phone, frame_i = False, 0

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)

    # Guaranteed camera & subprocess cleanup via try...finally (#69)
    try:
        with face_mesh.FaceMesh(
            max_num_faces=2,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        ) as fm:
            while True:
                t_loop_start = time.monotonic()
                ok, frame = cap.read()
                if not ok or frame is None:
                    logger.warning("Camera frame not received; exiting.")
                    break

                frame = cv2.flip(frame, 1)
                h, w = frame.shape[:2]
                now = time.monotonic()
                dt_actual = max(1e-4, now - last)
                last = now
                fps += (1.0 / dt_actual - fps) * 0.1

                t_det0 = time.monotonic()
                gray_mean = float(np.mean(frame[::8, ::8]))
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                rgb.flags.writeable = False
                res = fm.process(rgb)
                pts = select_primary_face(res.multi_face_landmarks, w, h) if res.multi_face_landmarks else None
                det_ms = (time.monotonic() - t_det0) * 1000.0

                frame_i += 1
                if phone_det is not None and frame_i % args.phone_every == 0 and not tr.paused:
                    boxes = phone_det.detect(frame)
                    if tr.calibrating:
                        for b in boxes:
                            if len(ignore_boxes) < 10 and not any(box_iou(b, g) > 0.5 for g in ignore_boxes):
                                ignore_boxes.append(b)
                        boxes = []
                    else:
                        boxes = [b for b in boxes if not any(box_iou(b, g) > 0.5 for g in ignore_boxes)]
                    phone_boxes = boxes
                    if boxes:
                        last_phone_seen = now
                if now - last_phone_seen > 0.7:
                    phone_boxes = []
                seen = (now - last_phone_seen) < 0.7
                phone_on = phone_watch.update(seen, now) or fake_phone

                t_pose0 = time.monotonic()
                tr.update(pts, w, h, dt_actual, now, phone=phone_on, frame_brightness=gray_mean)
                pose_ms = (time.monotonic() - t_pose0) * 1000.0

                if player:
                    player.reap()
                if tr.phone_started:
                    tr.phone_started = False
                    if player and not player.playing and now - last_play >= args.phone_cooldown:
                        player.play()
                        last_play = now
                    else:
                        alerts.fire("phone", "Phone detected", "Put it away and get back to studying.", 60, priority="high")
                if args.stop_on_phone_away and player and player.playing and not phone_on:
                    player.stop()

                t_ui0 = time.monotonic()
                draw_overlay(
                    frame,
                    tr,
                    fps,
                    (det_ms, pose_ms, 0.0),
                    show_landmarks,
                    show_settings,
                    show_history,
                    hist_stats,
                    now,
                    phone_boxes,
                )
                ui_ms = (time.monotonic() - t_ui0) * 1000.0
                cv2.imshow(WINDOW, frame)

                # Frame rate pacing (#48)
                elapsed_loop = time.monotonic() - t_loop_start
                wait_ms = max(1, int((min_frame_interval - elapsed_loop) * 1000))
                key = cv2.waitKey(wait_ms) & 0xFF
                if key in (ord("q"), 27):
                    break
                elif key == ord("c"):
                    tr.start_calibration(now)
                    ignore_boxes.clear()
                elif key == ord("f"):
                    fake_phone = not fake_phone
                elif key == ord("m"):
                    tr.toggle_mode()
                elif key == ord("p"):
                    tr.toggle_pause()
                elif key == ord("l"):
                    show_landmarks = not show_landmarks
                elif key == ord("n"):
                    tr.pomo.skip_break()
                elif key == ord("b"):
                    tr.pomo.extend_break(120.0)
                elif key == ord("t"):
                    tr.pomo.strict = not tr.pomo.strict
                    tr.cfg.strict_pomodoro = tr.pomo.strict
                elif key == ord("s"):
                    show_settings = not show_settings
                    if show_settings:
                        show_history = False
                elif key == ord("h"):
                    show_history = not show_history
                    if show_history:
                        show_settings = False
                elif key == ord("["):
                    tr.cfg.distract_on = max(30.0, tr.cfg.distract_on - 5.0)
                elif key == ord("]"):
                    tr.cfg.distract_on = min(85.0, tr.cfg.distract_on + 5.0)

                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
    finally:
        if player:
            player.stop()
        cap.release()
        cv2.destroyAllWindows()
        tr.cfg.save()

    s = tr.summary()
    print(f"\n--- Session Summary (ID: {s['session_id']} | Profile: {s['profile']}) ---")
    print(f"Total Duration : {fmt(s['duration'])}")
    print(
        f"Categorized    : Focused {fmt(s['focused'])} | Distracted {fmt(s['distracted'])} | "
        f"Away {fmt(s['away'] + s['face_missing'])} | Unknown {fmt(s['unknown'])} | Drowsy {fmt(s['drowsy'])}"
    )
    print(
        f"Non-Work Time  : Calibrating {fmt(s['calibrating'])} | Break {fmt(s['break'])} | "
        f"Paused {fmt(s['paused'])} | Phone {fmt(s['phone'])}"
    )
    print(
        f"Events & Rates : Distractions {s['distraction_events']} | Drowsy {s['drowsy_events']} | "
        f"Yawns {s['yawns']} | Blinks {s['blinks']} (Prolonged: {s['blinks_prolonged']})"
    )
    print(
        f"Engagement Est : {s['avg_score']:.1f}/100 (Confidence: {s['avg_confidence'] * 100:.0f}%, "
        f"Cal Quality: {s['cal_quality']:.0f}%) | Pomodoros: {s['pomodoros']}"
    )
    if not args.no_log:
        saved = save_log(tr, args.log_path, args.export_json, args.export_html)
        if saved:
            print(f"Logged to {saved}")


if __name__ == "__main__":
    main()
