#!/usr/bin/env python3
"""
Hand Mouse: control your cursor with your hand through the webcam.

Gestures:
  - Point (index finger extended) -> Move cursor
  - Pinch thumb + index           -> Left click & drag
  - Pinch thumb + middle          -> Right click
  - Index + middle up, rest down  -> Scroll
  - Toggle key                    -> Press 'e' or hold Open Palm for 1.2s
"""

import argparse
import math
import os
import sys
import time
from collections import deque

import cv2
import numpy as np

# Landmark mappings (Tip, Pip, Mcp)
FINGERS = {
    "index": (8, 6, 5),
    "middle": (12, 10, 9),
    "ring": (16, 14, 13),
    "pinky": (20, 18, 17)
}

PINCH_ON, PINCH_OFF = 0.28, 0.38
FREEZE_S = 0.20
LOOKBACK_S = 0.12
PALM_HOLD_S = 1.2
LOST_S = 0.4


def dist(a, b):
    return float(np.linalg.norm(np.asarray(a) - np.asarray(b)))


def is_finger_extended(pts, tip_idx, pip_idx, mcp_idx):
    """Checks extension using relative coordinate angles rather than wrist distance."""
    tip = np.array(pts[tip_idx])
    pip = np.array(pts[pip_idx])
    mcp = np.array(pts[mcp_idx])
    v1 = tip - pip
    v2 = pip - mcp
    cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6)
    return cos_angle > 0.6 and dist(tip, mcp) > dist(pip, mcp)


class OneEuro:
    def __init__(self, min_cutoff=1.2, beta=10.0, d_cutoff=1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.reset()

    def reset(self):
        self.x = self.t = None
        self.dx = 0.0

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x, t):
        if self.x is None:
            self.x, self.t = x, t
            return x
        dt = max(t - self.t, 1e-3)
        dx = (x - self.x) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        self.dx = a_d * dx + (1 - a_d) * self.dx
        a = self._alpha(self.min_cutoff + self.beta * abs(self.dx), dt)
        self.x = a * x + (1 - a) * self.x
        self.t = t
        return self.x


# ------------------------------------------------------------ Mouse Backends
class PynputMouse:
    def __init__(self):
        from pynput.mouse import Controller, Button
        import tkinter as tk
        root = tk.Tk()
        self.sw = root.winfo_screenwidth()
        self.sh = root.winfo_screenheight()
        root.destroy()
        self.size = (self.sw, self.sh)
        self.controller = Controller()
        self.btn_left = Button.left
        self.btn_right = Button.right

    def move(self, x, y):
        self.controller.position = (int(x), int(y))

    def down(self):
        self.controller.press(self.btn_left)

    def up(self):
        self.controller.release(self.btn_left)

    def right_click(self):
        self.controller.click(self.btn_right)

    def scroll(self, n):
        self.controller.scroll(0, int(n))


class PyAutoGuiMouse:
    def __init__(self):
        import pyautogui
        pyautogui.FAILSAFE = False
        pyautogui.PAUSE = 0
        self.pg = pyautogui
        self.size = tuple(pyautogui.size())

    def move(self, x, y):
        self.pg.moveTo(int(x), int(y))

    def down(self):
        self.pg.mouseDown()

    def up(self):
        self.pg.mouseUp()

    def right_click(self):
        self.pg.rightClick()

    def scroll(self, n):
        self.pg.scroll(int(n))


class DryRunMouse:
    def __init__(self, size=(1920, 1080)):
        self.size = size
        self.events = []
        self.pos = (0, 0)

    def move(self, x, y):
        self.pos = (int(x), int(y))

    def down(self):
        self.events.append("down")

    def up(self):
        self.events.append("up")

    def right_click(self):
        self.events.append("right_click")

    def scroll(self, n):
        self.events.append(f"scroll {n}")


# ---------------------------------------------------------------- Controller
class HandMouse:
    def __init__(self, mouse, box=(0.15, 0.10, 0.85, 0.70), min_cutoff=1.2, beta=10.0,
                 scroll_speed=30.0, enabled=True):
        self.mouse = mouse
        self.sw, self.sh = mouse.size
        self.x0, self.y0, self.x1, self.y1 = box
        self.fx, self.fy = OneEuro(min_cutoff, beta), OneEuro(min_cutoff, beta)
        self.scroll_speed = scroll_speed
        self.enabled = enabled
        self.history = deque()
        self.last_seen = -1e9
        self.pinch = self.right_active = False
        self.pinch_t = 0.0
        self.palm_since = None
        self.scroll_prev, self.scroll_acc = None, 0.0
        self.label = "NO HAND"

    def _release(self):
        if self.pinch:
            self.mouse.up()
        self.pinch = self.right_active = False

    def _lookback(self, now):
        for t, x, y in reversed(self.history):
            if t <= now - LOOKBACK_S:
                return x, y
        if self.history:
            return self.history[0][1], self.history[0][2]
        return self.sw // 2, self.sh // 2

    def update(self, pts, w, h, now):
        if pts is None:
            if self.pinch and (now - self.last_seen > LOST_S):
                self._release()
            self.palm_since = None
            self.scroll_prev = None
            self.label = "NO HAND" if self.enabled else "PAUSED"
            return self.label

        if now - self.last_seen > LOST_S:
            self.fx.reset()
            self.fy.reset()
            self.history.clear()
        self.last_seen = now

        hs = dist(pts[0], pts[9]) + 1e-6
        up = {k: is_finger_extended(pts, tip, pip, mcp) for k, (tip, pip, mcp) in FINGERS.items()}
        r_l = dist(pts[4], pts[8]) / hs   # thumb-index
        r_r = dist(pts[4], pts[12]) / hs  # thumb-middle

        # Open palm detection (all 4 fingers straight and thumb away)
        thumb_out = dist(pts[4], pts[2]) > dist(pts[3], pts[2])
        if all(up.values()) and thumb_out and not self.pinch:
            if self.palm_since is None:
                self.palm_since = now
            held = now - self.palm_since
            if held >= PALM_HOLD_S:
                self.enabled = not self.enabled
                self.palm_since = None
                if not self.enabled:
                    self._release()
            self.label = f"PALM HOLD {min(held, PALM_HOLD_S):.1f}s"
            return self.label
        else:
            self.palm_since = None

        if not self.enabled:
            self.label = "PAUSED (Press 'e' or hold palm to enable)"
            return self.label

        # Scroll gesture: index + middle extended, ring + pinky curled
        scroll_pose = up["index"] and up["middle"] and not up["ring"] and not up["pinky"]
        if scroll_pose and not self.pinch:
            y = (pts[8][1] + pts[12][1]) / 2.0 / h
            if self.scroll_prev is not None:
                self.scroll_acc += (self.scroll_prev - y) * self.scroll_speed
                n = int(self.scroll_acc)
                if n:
                    self.mouse.scroll(n)
                    self.scroll_acc -= n
            self.scroll_prev = y
            self.label = "SCROLL"
            return self.label
        self.scroll_prev, self.scroll_acc = None, 0.0

        # Cursor mapping
        nx = (pts[8][0] / w - self.x0) / (self.x1 - self.x0)
        ny = (pts[8][1] / h - self.y0) / (self.y1 - self.y0)
        nx = min(max(nx, 0.0), 1.0)
        ny = min(max(ny, 0.0), 1.0)

        sx = self.fx(nx, now) * (self.sw - 1)
        sy = self.fy(ny, now) * (self.sh - 1)
        self.history.append((now, sx, sy))
        while self.history and now - self.history[0][0] > 0.6:
            self.history.popleft()

        # Left click / Drag
        if not self.pinch and not self.right_active and r_l < PINCH_ON:
            bx, by = self._lookback(now)
            self.mouse.move(bx, by)
            self.mouse.down()
            self.pinch, self.pinch_t = True, now
        elif self.pinch and r_l > PINCH_OFF:
            self.pinch = False
            self.mouse.up()

        # Right click
        if not self.pinch:
            if not self.right_active and r_r < PINCH_ON and r_l > PINCH_OFF:
                bx, by = self._lookback(now)
                self.mouse.move(bx, by)
                self.mouse.right_click()
                self.right_active = True
            elif self.right_active and r_r > PINCH_OFF:
                self.right_active = False

        frozen = (self.pinch and now - self.pinch_t < FREEZE_S) or self.right_active
        if not frozen:
            self.mouse.move(sx, sy)

        self.label = "CLICK / DRAG" if self.pinch else "RIGHT CLICK" if self.right_active else "MOVE"
        return self.label


# ------------------------------------------------------------------ Drawing
def draw(frame, pts, hm, fps, box, show_landmarks, mp_draw, mp_hands, hand_lm):
    h, w = frame.shape[:2]
    on = hm.enabled
    col = (80, 200, 80) if on else (0, 0, 220)
    x0, y0, x1, y1 = box

    cv2.rectangle(frame, (int(x0 * w), int(y0 * h)), (int(x1 * w), int(y1 * h)), col, 2)
    if show_landmarks and hand_lm is not None:
        mp_draw.draw_landmarks(frame, hand_lm, mp_hands.HAND_CONNECTIONS)
    if pts is not None:
        c = (0, 0, 255) if hm.pinch else (255, 200, 0)
        cv2.circle(frame, (int(pts[8][0]), int(pts[8][1])), 8, c, -1)

    state = "ENABLED" if on else "PAUSED"
    for txt, org, sc, colr in (
        (f"Status: {state}", (12, 30), 0.7, col),
        (f"Action: {hm.label}", (12, 60), 0.65, (255, 255, 255)),
        (f"{fps:.0f} FPS", (w - 100, 30), 0.6, (200, 200, 200)),
        ("q: quit | e: toggle | l: landmarks", (10, h - 15), 0.5, (180, 180, 180))
    ):
        cv2.putText(frame, txt, org, cv2.FONT_HERSHEY_SIMPLEX, sc, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(frame, txt, org, cv2.FONT_HERSHEY_SIMPLEX, sc, colr, 1, cv2.LINE_AA)


def parse_args():
    ap = argparse.ArgumentParser(description="Control the mouse with your hand")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--margin-x", type=float, default=0.15)
    ap.add_argument("--margin-top", type=float, default=0.10)
    ap.add_argument("--margin-bottom", type=float, default=0.30)
    ap.add_argument("--smooth", type=float, default=1.2)
    ap.add_argument("--beta", type=float, default=10.0)
    ap.add_argument("--scroll-speed", type=float, default=30.0)
    ap.add_argument("--start-paused", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    return ap.parse_args()


def main():
    args = parse_args()

    try:
        import mediapipe as mp
        mp_hands = mp.solutions.hands
        mp_draw = mp.solutions.drawing_utils
    except (ImportError, AttributeError):
        sys.exit("MediaPipe error. Ensure an appropriate version is installed: pip install mediapipe==0.10.21")

    if args.dry_run:
        mouse = DryRunMouse()
    else:
        # Prioritize pynput for reliable direct event dispatching
        try:
            mouse = PynputMouse()
        except Exception:
            try:
                mouse = PyAutoGuiMouse()
            except Exception as e:
                sys.exit(f"Failed to initialize mouse controller: {e}")

    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    if not cap.isOpened():
        sys.exit(f"Camera index {args.camera} could not be opened.")

    box = (args.margin_x, args.margin_top, 1 - args.margin_x, 1 - args.margin_bottom)
    hm = HandMouse(mouse, box, args.smooth, args.beta, args.scroll_speed, enabled=not args.start_paused)

    show_landmarks = True
    fps = 0.0
    last = time.monotonic()
    win = "Hand Mouse Control"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    with mp_hands.Hands(max_num_hands=1, model_complexity=0,
                        min_detection_confidence=0.6, min_tracking_confidence=0.6) as hands:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            now = time.monotonic()
            if now > last:
                fps += (1.0 / (now - last) - fps) * 0.1
            last = now

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            res = hands.process(rgb)

            pts, hand_lm = None, None
            if res.multi_hand_landmarks:
                hand_lm = res.multi_hand_landmarks[0]
                pts = np.array([(p.x * w, p.y * h) for p in hand_lm.landmark])

            hm.update(pts, w, h, now)
            draw(frame, pts, hm, fps, box, show_landmarks, mp_draw, mp_hands, hand_lm)
            cv2.imshow(win, frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord("e"):
                hm.enabled = not hm.enabled
                if not hm.enabled:
                    hm._release()
            elif key == ord("l"):
                show_landmarks = not show_landmarks

            if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                break

    hm._release()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()