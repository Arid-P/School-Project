#!/usr/bin/env python3
"""
Age Determiner: estimate a person approximate age from a webcam or an image.

Face detection : OpenCV DNN (ResNet-10 SSD)
Age estimation : Levi & Hassner CNN (8 age buckets), turned into a smoothed
                 single estimate by averaging probabilities over recent frames.

Models (~56 MB) download once to ~/.cache/age_determiner. Everything runs
locally; nothing is uploaded and no video or images are saved.

Usage
  python age_determiner.py                  webcam
  python age_determiner.py --image me.jpg   single image
Keys: q quit | b toggle probability bars

This is a rough estimate (typically off by several years), not for age
verification or any decision about a person.
"""
import argparse
import sys
import time
import urllib.request
from collections import deque
from pathlib import Path

import cv2
import numpy as np

CACHE = Path.home() / ".cache" / "age_determiner"
FILES = {
    "deploy.prototxt": ("https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/"
                        "face_detector/deploy.prototxt", 20_000),
    "res10.caffemodel": ("https://raw.githubusercontent.com/opencv/opencv_3rdparty/"
                         "dnn_samples_face_detector_20170830/"
                         "res10_300x300_ssd_iter_140000.caffemodel", 10_000_000),
    "age_deploy.prototxt": ("https://raw.githubusercontent.com/smahesh29/"
                            "Gender-and-Age-Detection/master/age_deploy.prototxt", 1_000),
    "age_net.caffemodel": ("https://raw.githubusercontent.com/smahesh29/"
                           "Gender-and-Age-Detection/master/age_net.caffemodel", 40_000_000),
}
BUCKETS = ["0-2", "4-6", "8-12", "15-20", "25-32", "38-43", "48-53", "60+"]
MIDPOINTS = np.array([1.0, 5.0, 10.0, 17.5, 28.5, 40.5, 50.5, 68.0])
MEAN = (78.4263377603, 87.7689143744, 114.895847746)
FACE_CONF = 0.6
SMOOTH_FRAMES = 25
WINDOW = "Age Determiner"


# ------------------------------------------------------------------ models
def ensure_models():
    CACHE.mkdir(parents=True, exist_ok=True)
    for name, (url, min_size) in FILES.items():
        path = CACHE / name
        if path.exists() and path.stat().st_size >= min_size:
            continue
        print(f"Downloading {name} ...", flush=True)
        tmp = path.with_suffix(path.suffix + ".part")
        try:
            urllib.request.urlretrieve(url, tmp)
        except Exception as e:
            sys.exit(f"Download failed for {name}: {e}\nCheck your internet connection "
                     f"or download it manually from:\n  {url}\nand save it as {path}")
        if tmp.stat().st_size < min_size:
            tmp.unlink()
            sys.exit(f"{name} downloaded incompletely. Please run again.")
        tmp.rename(path)
    return CACHE


class AgeModel:
    def __init__(self):
        if not hasattr(cv2.dnn, "readNetFromCaffe"):
            sys.exit(f"OpenCV {cv2.__version__} has no Caffe model support.\n"
                     "Install OpenCV 4 instead:\n"
                     "  pip uninstall -y opencv-python opencv-contrib-python "
                     "opencv-python-headless\n"
                     "  pip install \"opencv-python<5\" numpy")
        d = ensure_models()
        self.face = cv2.dnn.readNetFromCaffe(str(d / "deploy.prototxt"),
                                             str(d / "res10.caffemodel"))
        self.age = cv2.dnn.readNetFromCaffe(str(d / "age_deploy.prototxt"),
                                            str(d / "age_net.caffemodel"))

    def detect(self, frame, conf=FACE_CONF):
        h, w = frame.shape[:2]
        blob = cv2.dnn.blobFromImage(cv2.resize(frame, (300, 300)), 1.0, (300, 300),
                                     (104.0, 177.0, 123.0))
        self.face.setInput(blob)
        out = self.face.forward()[0, 0]
        boxes = []
        for det in out:
            if det[2] < conf:
                continue
            x1, y1, x2, y2 = (det[3:7] * np.array([w, h, w, h])).astype(int)
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w - 1, x2), min(h - 1, y2)
            if x2 - x1 > 40 and y2 - y1 > 40:
                boxes.append((x1, y1, x2, y2))
        return boxes

    def probs(self, frame, box, pad=0.2):
        x1, y1, x2, y2 = box
        h, w = frame.shape[:2]
        px, py = int((x2 - x1) * pad), int((y2 - y1) * pad)
        crop = frame[max(0, y1 - py):min(h, y2 + py), max(0, x1 - px):min(w, x2 + px)]
        if crop.size == 0:
            return None
        blob = cv2.dnn.blobFromImage(crop, 1.0, (227, 227), MEAN, swapRB=False)
        self.age.setInput(blob)
        return self.age.forward()[0]


def summarize(p):
    """Averaged probabilities -> (age estimate, bucket label, confidence)."""
    i = int(np.argmax(p))
    return float(np.dot(p, MIDPOINTS)), BUCKETS[i], float(p[i])


# --------------------------------------------------------------- tracking
class Track:
    def __init__(self, tid, box, now):
        self.id, self.box, self.seen = tid, box, now
        self.hist = deque(maxlen=SMOOTH_FRAMES)

    def mean_probs(self):
        return np.mean(self.hist, axis=0)

def iou(a, b):
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0

class Tracker:
    """Keeps a rolling history per face so the age estimate stops flickering."""

    def __init__(self):
        self.tracks, self.next_id = [], 1

    def update(self, boxes, now):
        used = set()
        for box in boxes:
            best, best_iou = None, 0.3
            for t in self.tracks:
                if t.id in used:
                    continue
                v = iou(box, t.box)
                if v > best_iou:
                    best, best_iou = t, v
            if best is None:
                best = Track(self.next_id, box, now)
                self.next_id += 1
                self.tracks.append(best)
            best.box, best.seen = box, now
            used.add(best.id)
            yield best
        self.tracks = [t for t in self.tracks if now - t.seen < 1.0]


# ------------------------------------------------------------------ drawing
def label_color(n):
    return (80, 200, 80) if n >= SMOOTH_FRAMES // 2 else (0, 200, 255)  # yellow = still warming up


def put(img, text, org, scale, color, thick=1):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def draw_face(frame, box, p, n, show_bars, tid=None):
    x1, y1, x2, y2 = box
    age, bucket, conf = summarize(p)
    col = label_color(n)
    cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2)
    tag = f"~{age:.0f} yrs ({bucket})" if tid is None else f"#{tid} ~{age:.0f} yrs ({bucket})"
    put(frame, tag, (x1, max(20, y1 - 8)), 0.65, col, 2)
    put(frame, f"conf {conf * 100:.0f}%", (x1, y2 + 20), 0.5, (230, 230, 230))
    if show_bars:
        bw = max(60, x2 - x1)
        for i, (lab, v) in enumerate(zip(BUCKETS, p)):
            y = y2 + 32 + i * 14
            cv2.rectangle(frame, (x1 + 42, y), (x1 + 42 + int(bw * v), y + 9), col, -1)
            put(frame, lab, (x1, y + 9), 0.35, (230, 230, 230))


# --------------------------------------------------------------------- modes
def run_image(model, path):
    img = cv2.imread(path)
    if img is None:
        sys.exit(f"Could not read image: {path}")
    boxes = model.detect(img)
    if not boxes:
        sys.exit("No face found in the image.")
    for k, box in enumerate(boxes, 1):
        p = model.probs(img, box)
        age, bucket, conf = summarize(p)
        print(f"Face {k}: about {age:.0f} years (most likely bucket {bucket}, "
              f"confidence {conf * 100:.0f}%)")
        draw_face(img, box, p, SMOOTH_FRAMES, True)
    cv2.imshow(WINDOW, img)
    print("Press any key in the window to close.")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def run_webcam(model, args):
    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    if not cap.isOpened():
        sys.exit("Could not open camera. Check `ls /dev/video*` or try --camera 1")
    tracker, show_bars, fps, last = Tracker(), False, 0.0, time.monotonic()
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    frame_i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            print("Camera frame not received; exiting.")
            break
        frame = cv2.flip(frame, 1)
        now = time.monotonic()
        if now > last:
            fps += (1.0 / (now - last) - fps) * 0.1
        last = now
        frame_i += 1

        if frame_i % args.every == 0:  # detect every Nth frame to save CPU
            boxes = model.detect(frame)
            for t in tracker.update(boxes, now):
                p = model.probs(frame, t.box)
                if p is not None:
                    t.hist.append(p)
        for t in tracker.tracks:
            if t.hist and now - t.seen < 0.5:
                draw_face(frame, t.box, t.mean_probs(), len(t.hist), show_bars,
                          t.id if len(tracker.tracks) > 1 else None)

        if not tracker.tracks:
            put(frame, "No face detected", (12, 30), 0.7, (200, 200, 200), 2)
        put(frame, f"{fps:.0f} FPS", (frame.shape[1] - 90, 24), 0.55, (200, 200, 200))
        put(frame, "q quit | b probability bars   (rough estimate, not exact)",
            (10, frame.shape[0] - 12), 0.5, (200, 200, 200))
        cv2.imshow(WINDOW, frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        elif key == ord("b"):
            show_bars = not show_bars
        if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            break
    cap.release()
    cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser(description="Estimate age from a face (webcam or image)")
    ap.add_argument("--image", help="estimate from an image file instead of the webcam")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--every", type=int, default=2,
                    help="run the models every Nth frame (raise it on slow CPUs)")
    args = ap.parse_args()
    model = AgeModel()
    if args.image:
        run_image(model, args.image)
    else:
        run_webcam(model, args)


if __name__ == "__main__":
    main()
