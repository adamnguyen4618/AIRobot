import os
import time
from collections import namedtuple

import cv2
import numpy as np
from PyQt5.QtCore import QTimer

from Command import COMMAND as cmd

# Red wraps around hue 0 in OpenCV's 0-179 hue scale, so it needs two bands. Loosen S/V for dim rooms.
RED_HSV_RANGES = [((0, 120, 70), (10, 255, 255)), ((170, 120, 70), (179, 255, 255))]
MIN_RADIUS_FRAC = 0.02
# Blob area / enclosing-circle area; a half-visible ball clipped by the frame edge is ~0.5.
MIN_FILL_RATIO = 0.45
# 4*pi*area / perimeter^2 of the blob's convex hull, so shadow/highlight bites don't count against it.
# 1 for a circle, ~0.75 for a half-clipped ball, low for long shapes.
MIN_CIRCULARITY = 0.65

# Firmware bumps any nonzero speed up to 1600, so "slow" spinning is done with short pulses instead.
TURN_SPEED = 1600
SEARCH_PULSE_MS = 175
SEARCH_DIRECTION = 1
MAX_SEARCH_PULSES = 26
# The first search after Start gets an extra round; re-searches after losing the target get one.
FIRST_SEARCH_ROUNDS = 2

# While standing still, skip frames that were already in flight so each look sees a fresh one.
FRAME_LAG_S = 0.25
# After a move, wait for the camera head to stop wobbling so the ball isn't blurred.
SETTLE_S = 0.5
# Search frames may still be blurred or lagging; a sighting is rechecked SETTLE_S after the stop.
SEARCH_SETTLE_S = 0.15
FRAME_POLL_MS = 50
# Long enough to ride out a video dropout: stale detection (6 s) + reconnect delay + car reboot.
LOOK_TIMEOUT_S = 15.0

# A sighting only counts once this many fresh frames in a row see the ball in about the same place.
CONFIRM_LOOKS = 3
CONFIRM_MAX_SHIFT = 0.15

ALIGN_TOLERANCE = 0.25
TURN_MS_PER_OFFSET = 180
MIN_TURN_MS = 60
DRIVE_SPEED = 2000
STEER_GAIN = 0.8
MAX_FORWARD_MS = 500
MIN_FORWARD_MS = 150
MAX_MISSES = 3

# Ball radius / frame width at which it counts as reached; tune on the real car and ball.
CLOSE_RADIUS_FRAC = 0.4
CLOSE_CLIPPED_RADIUS_FRAC = 0.3
# Half the person's box width / frame width; their box nearly always touches the bottom up close, so no clipped rule.
PERSON_CLOSE_RADIUS_FRAC = 0.38
# Up close the ball can drop below the frame; if it was this big at the bottom edge when lost, it's right in front.
LOST_UNDER_RADIUS_FRAC = 0.15
# Too close, the clipped ball stops looking like a ball to YOLO; losing a centered ball this big means it's right in front.
LOST_AHEAD_RADIUS_FRAC = 0.1

BEEP_COUNT = 3
BEEP_FREQ = 2000
BEEP_MS = 200
BEEP_GAP_MS = 200
BUZZER_OFF = f"{cmd.CMD_BUZZER}#0\n"

# COCO-pretrained YOLO; downloaded next to main.py on first use. The nano model mislabels the car's low-res ball as car/dog.
YOLO_MODEL_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "yolo11s.pt")
YOLO_PERSON_CLASS = 0
YOLO_SPORTS_BALL_CLASS = 32
# Low on purpose: the multi-frame confirmation filters out flukes.
YOLO_MIN_CONF = 0.2
YOLO_LOG_CONF = 0.05
# Up close the ball fills the frame and YOLO's confidence collapses, so while approaching accept
# weak "sports ball" boxes as long as they're where the ball was and not smaller.
YOLO_TRACK_CONF = 0.05
TRACK_MAX_SHIFT = 0.5
TRACK_MIN_GROWTH = 0.7
# Share of a YOLO ball box that must pass the red mask (a full ball fills ~0.785 of its box).
MIN_RED_IN_BOX = 0.2

DEBUG_IMAGE_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "find_ball_debug.jpg")
# Every frame a run looks at, with YOLO's boxes drawn, goes to a timestamped subfolder here.
DEBUG_FRAMES_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "debug_frames")

# offset: -1 at the left edge, 1 at the right; radius_frac: radius / frame width.
Ball = namedtuple("Ball", "offset radius_frac touches_bottom")


def red_mask(img):
    hsv = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2HSV)
    mask = np.zeros(img.shape[:2], np.uint8)
    for lo, hi in RED_HSV_RANGES:
        mask |= cv2.inRange(hsv, np.array(lo), np.array(hi))
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)


def detect_red_ball(img):
    """Return the biggest round red blob in a BGR frame as a Ball, or None."""
    h, w = img.shape[:2]
    # [-2] works with both the OpenCV 3 and 4 return signatures.
    contours = cv2.findContours(red_mask(img), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]

    best = None
    for contour in contours:
        (x, y), r = cv2.minEnclosingCircle(contour)
        if r < MIN_RADIUS_FRAC * w:
            continue
        if cv2.contourArea(contour) / (np.pi * r * r) < MIN_FILL_RATIO:
            continue
        hull = cv2.convexHull(contour)
        perimeter = cv2.arcLength(hull, True)
        if 4 * np.pi * cv2.contourArea(hull) / (perimeter * perimeter) < MIN_CIRCULARITY:
            continue
        if best is None or r > best[2]:
            best = (x, y, r)
    if best is None:
        return None
    x, y, r = best
    return Ball(offset=(x - w / 2) / (w / 2), radius_frac=r / w, touches_bottom=y + r >= h * 0.97)


_yolo = None
_last_yolo_plot = None
_log_yolo = True
_save_frames = False


def set_save_frames(enabled):
    global _save_frames
    _save_frames = enabled


def load_yolo():
    global _yolo
    if _yolo is None:
        # Lazy import: ultralytics pulls in PyTorch, which takes a few seconds to load.
        from ultralytics import YOLO
        _yolo = YOLO(YOLO_MODEL_PATH)
    return _yolo


def ball_from_box(b, w, h):
    x1, y1, x2, y2 = b
    # The longer side is the diameter even when the frame edge clips the ball.
    r = max(x2 - x1, y2 - y1) / 2
    return Ball(offset=((x1 + x2) / 2 - w / 2) / (w / 2), radius_frac=r / w, touches_bottom=y2 >= h * 0.97)


def person_from_box(b, w, h):
    x1, y1, x2, y2 = b
    # The frame cuts off a person's height long before the car is close, so size them by width.
    return Ball(offset=((x1 + x2) / 2 - w / 2) / (w / 2), radius_frac=(x2 - x1) / 2 / w, touches_bottom=y2 >= h * 0.97)


def yolo_boxes(img, cls, last=None, to_target=ball_from_box):
    """Return YOLO boxes of class `cls` as [x1, y1, x2, y2] lists; `last` is the target being approached, if any."""
    global _last_yolo_plot
    h, w = img.shape[:2]
    # Run on all classes at low confidence so the log shows what YOLO thinks the ball is when it misses it.
    result = load_yolo().predict(img, conf=YOLO_LOG_CONF, verbose=False)[0]
    _last_yolo_plot = result.plot() if _save_frames else None
    seen = sorted(zip(result.boxes.conf.tolist(), result.boxes.cls.tolist(), result.boxes.xyxy.tolist()), reverse=True)
    if _log_yolo:
        print("YOLO sees: " + (", ".join(f"{result.names[int(c)]} {p:.2f} ({b[2] - b[0]:.0f}px)" for p, c, b in seen[:3]) or "nothing"))

    def tracks_last(b):
        t = to_target(b, w, h)
        return (abs(t.offset - last.offset) <= TRACK_MAX_SHIFT
                and t.radius_frac >= last.radius_frac * TRACK_MIN_GROWTH)

    return [b for p, c, b in seen if int(c) == cls and (
        p >= YOLO_MIN_CONF or (last is not None and p >= YOLO_TRACK_CONF and tracks_last(b)))]


def biggest_ball(boxes, w, h, to_target=ball_from_box):
    return max((to_target(b, w, h) for b in boxes), key=lambda t: t.radius_frac, default=None)


def detect_ball(img, last=None):
    """Return the biggest red ball YOLO finds, else fall back to the colour detector; None if neither sees one."""
    h, w = img.shape[:2]
    mask = red_mask(img)
    red_boxes = []
    for x1, y1, x2, y2 in yolo_boxes(img, YOLO_SPORTS_BALL_CLASS, last):
        box = mask[int(y1):int(y2), int(x1):int(x2)]
        if box.size and np.count_nonzero(box) / box.size >= MIN_RED_IN_BOX:
            red_boxes.append((x1, y1, x2, y2))
    # COCO's "sports ball" can miss plain toy balls, so keep the colour detector as a backup.
    return biggest_ball(red_boxes, w, h) or detect_red_ball(img)


def detect_any_ball(img, last=None):
    """Return the biggest ball of any colour YOLO finds, or None."""
    h, w = img.shape[:2]
    return biggest_ball(yolo_boxes(img, YOLO_SPORTS_BALL_CLASS, last), w, h)


def detect_person(img, last=None):
    """Return the widest person YOLO finds, or None."""
    h, w = img.shape[:2]
    return biggest_ball(yolo_boxes(img, YOLO_PERSON_CLASS, last, person_from_box), w, h, person_from_box)


def is_close(ball):
    return (ball.radius_frac >= CLOSE_RADIUS_FRAC
            or (ball.touches_bottom and ball.radius_frac >= CLOSE_CLIPPED_RADIUS_FRAC))


def is_person_close(person):
    return person.radius_frac >= PERSON_CLOSE_RADIUS_FRAC


class FindRedBall:
    """Spin in place until a ball is seen, drive to it in stop-and-look steps, then beep three times."""

    search_forever = False

    def __init__(self, tcp, on_state_changed=None, detect=detect_ball, is_close=is_close):
        self.tcp = tcp
        self.on_state_changed = on_state_changed  # called with (running)
        self.detect = detect
        self.is_close = is_close
        self.running = False
        self._frame = None  # (received_at, bgr image); written by the network thread
        self._next = None
        self._beeping = False
        self._timer = QTimer()
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._fire)
        self._scan_timer = QTimer()
        self._scan_timer.timeout.connect(self._scan)

    def feed_frame(self, img):
        self._frame = (time.monotonic(), img)

    def toggle(self):
        if self.running:
            self.stop()
        else:
            self.start()

    def start(self):
        if not self.tcp.connect_Flag:
            print("Find ball: car is not connected")
            return
        load_yolo()
        self._debug_dir = os.path.join(DEBUG_FRAMES_DIR, time.strftime("%Y%m%d-%H%M%S"))
        self._look_count = 0
        if _save_frames:
            print(f"Find ball: saving looked-at frames to {self._debug_dir}")
        self._search_pulses = 0
        self._search_limit = FIRST_SEARCH_ROUNDS * MAX_SEARCH_PULSES
        self._search_dir = SEARCH_DIRECTION
        self._approaching = False
        self._set_running(True)
        self._look(self._on_search_look)

    def stop(self):
        self._timer.stop()
        self._scan_timer.stop()
        self._next = None
        if not self.running:
            return
        self.tcp.send_motor_stop()
        if self._beeping:
            self.tcp.sendData(BUZZER_OFF)
            self._beeping = False
        self._set_running(False)

    def _after(self, ms, fn):
        self._next = fn
        self._timer.start(int(ms))

    def _fire(self):
        fn, self._next = self._next, None
        if fn and self.running:
            fn()

    def _drive(self, left, right, ms, then, settle_s=SETTLE_S):
        if not self.tcp.sendData(f"{cmd.CMD_MOTOR}#{left}#{left}#{right}#{right}\n"):
            print("Find ball: lost connection")
            self.stop()
            return
        self._after(ms, lambda: self._halt_then_look(then, settle_s))

    def _turn(self, direction, ms, then, settle_s=SETTLE_S):
        # Positive direction turns right (clockwise), matching Spin.
        left = TURN_SPEED * direction
        self._drive(left, -left, ms, then, settle_s)

    def _halt_then_look(self, then, settle_s):
        self.tcp.send_motor_stop()
        self._look(then, settle_s)

    def _look(self, then, wait_s=FRAME_LAG_S):
        now = time.monotonic()
        self._look_since = now + wait_s
        self._look_deadline = now + LOOK_TIMEOUT_S
        self._look_then = then
        self._after(FRAME_POLL_MS, self._poll_frame)

    def _poll_frame(self):
        frame = self._frame
        if frame and frame[0] >= self._look_since:
            ball = self.detect(frame[1], self._last_ball if self._approaching else None)
            self._save_look(frame[1], ball)
            self._look_then(ball)
        elif time.monotonic() > self._look_deadline:
            print("Find ball: no video frames; open the video first")
            self.stop()
        else:
            self._after(FRAME_POLL_MS, self._poll_frame)

    def _on_search_look(self, ball, scan=True):
        self._scan_timer.stop()
        if ball:
            # The short search settle can catch a lagging mid-spin frame, so recheck once the car has fully settled.
            self._recheck_sighting(SETTLE_S - SEARCH_SETTLE_S)
            return
        if not self.search_forever and self._search_pulses >= self._search_limit:
            print("Find ball: no ball found")
            self._save_debug_image()
            self.stop()
            return
        self._search_pulses += 1
        self._turn(self._search_dir, SEARCH_PULSE_MS, self._on_search_look, SEARCH_SETTLE_S)
        # Skipped right after a rejected sighting, or the same fluke would stop the spin again at once.
        if scan and self.running:
            self._scanned_at = time.monotonic()
            self._scan_timer.start(FRAME_POLL_MS)

    def _scan(self):
        # Detect on every new frame while spinning, so a sighting stops the car without waiting for the step's look.
        global _log_yolo
        frame = self._frame
        if not frame or frame[0] <= self._scanned_at:
            return
        self._scanned_at = frame[0]
        _log_yolo = False
        ball = self.detect(frame[1], None)
        _log_yolo = True
        if ball is None:
            return
        self._scan_timer.stop()
        self._timer.stop()
        self._next = None
        self.tcp.send_motor_stop()
        print(f"Find ball: spotted while spinning (offset={ball.offset:+.2f})")
        self._save_look(frame[1], ball)
        self._recheck_sighting(SETTLE_S)

    def _recheck_sighting(self, wait_s):
        self._first_sighting = None
        self._confirmations = 0
        self._look(self._on_confirm_look, wait_s)

    def _on_confirm_look(self, ball):
        first = self._first_sighting
        if first is None:
            if ball is None:
                print("Find ball: sighting gone once the car settled")
                self._on_search_look(None, scan=False)
            else:
                self._first_sighting = ball
                self._confirmations = 1
                self._look(self._on_confirm_look)
            return
        if ball is None or abs(ball.offset - first.offset) > CONFIRM_MAX_SHIFT:
            print(f"Find ball: ignored unconfirmed sighting (offset={first.offset:+.2f} "
                  f"radius_frac={first.radius_frac:.3f})")
            self._on_search_look(None, scan=False)
            return
        self._confirmations += 1
        if self._confirmations < CONFIRM_LOOKS:
            self._look(self._on_confirm_look)
            return
        print(f"Find ball: ball spotted (offset={ball.offset:+.2f} radius_frac={ball.radius_frac:.3f}), approaching")
        self._misses = 0
        self._last_ball = ball
        self._approaching = True
        self._on_approach_look(ball)

    def _on_approach_look(self, ball):
        if ball is None:
            self._misses += 1
            last = self._last_ball
            if self._misses < MAX_MISSES:
                self._look(self._on_approach_look)
            elif last.touches_bottom and last.radius_frac >= LOST_UNDER_RADIUS_FRAC:
                print("Find ball: ball went below the camera, reached the ball")
                self._found()
            elif abs(last.offset) <= ALIGN_TOLERANCE and last.radius_frac >= LOST_AHEAD_RADIUS_FRAC:
                print("Find ball: ball too close to recognize, reached the ball")
                self._found()
            else:
                # Resume searching toward the side the ball was last seen on.
                print("Find ball: lost the ball, searching again")
                self._approaching = False
                self._search_pulses = 0
                self._search_limit = MAX_SEARCH_PULSES
                self._on_search_look(None)
            return

        self._misses = 0
        self._last_ball = ball
        self._search_dir = 1 if ball.offset > 0 else -1
        print(f"Find ball: offset={ball.offset:+.2f} radius_frac={ball.radius_frac:.3f} "
              f"touches_bottom={ball.touches_bottom} close={self.is_close(ball)}")
        if self.is_close(ball):
            print("Find ball: reached the ball")
            self._found()
        elif abs(ball.offset) > ALIGN_TOLERANCE:
            ms = max(MIN_TURN_MS, TURN_MS_PER_OFFSET * abs(ball.offset))
            self._turn(self._search_dir, ms, self._on_approach_look)
        else:
            # Take shorter steps as the ball grows so the car doesn't overshoot it.
            closeness = min(ball.radius_frac / CLOSE_RADIUS_FRAC, 1.0)
            ms = max(MIN_FORWARD_MS, MAX_FORWARD_MS * (1 - closeness))
            steer = STEER_GAIN * ball.offset
            self._drive(int(DRIVE_SPEED * (1 + steer)), int(DRIVE_SPEED * (1 - steer)), ms,
                        self._on_approach_look)

    def _save_look(self, frame, ball):
        # Every detector runs YOLO first, so the plot is of the frame just looked at.
        if _last_yolo_plot is None:
            return
        # Created on first save, since saving can be switched on mid-run.
        os.makedirs(self._debug_dir, exist_ok=True)
        self._look_count += 1
        name = f"{self._look_count:03d}_{'ball' if ball else 'none'}.jpg"
        # Raw frame on the left so it can be re-tested without the drawn boxes.
        cv2.imwrite(os.path.join(self._debug_dir, name), np.hstack([frame, _last_yolo_plot]))
        print(f"  saved {name}")

    def _save_debug_image(self):
        if not _save_frames:
            return
        # Last frame next to what the detector counted as red (white), to see why the ball was missed.
        frame = self._frame[1]
        mask = cv2.cvtColor(red_mask(frame), cv2.COLOR_GRAY2BGR)
        cv2.imwrite(DEBUG_IMAGE_PATH, np.hstack([frame, mask]))
        print(f"Find ball: saved {DEBUG_IMAGE_PATH}")

    def _found(self):
        self._beeps_left = BEEP_COUNT
        self._beep_on()

    def _beep_on(self):
        self._beeping = True
        self.tcp.sendData(f"{cmd.CMD_BUZZER}#1#{BEEP_FREQ}\n")
        self._after(BEEP_MS, self._beep_off)

    def _beep_off(self):
        self.tcp.sendData(BUZZER_OFF)
        self._beeping = False
        self._beeps_left -= 1
        if self._beeps_left:
            self._after(BEEP_GAP_MS, self._beep_on)
        else:
            self.stop()

    def _set_running(self, value):
        self.running = value
        if self.on_state_changed:
            self.on_state_changed(value)
