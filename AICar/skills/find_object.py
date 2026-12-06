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

# While standing still, skip frames that were already in flight so each look sees a fresh one.
FRAME_LAG_S = 0.25
# After a move, wait for the camera head to stop wobbling so the ball isn't blurred.
SETTLE_S = 1.0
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
# Up close the ball can drop below the frame; if it was this big at the bottom edge when lost, it's right in front.
LOST_UNDER_RADIUS_FRAC = 0.15

BEEP_COUNT = 3
BEEP_FREQ = 2000
BEEP_MS = 200
BEEP_GAP_MS = 200
BUZZER_OFF = f"{cmd.CMD_BUZZER}#0\n"

# COCO-pretrained YOLO; downloaded next to main.py on first use.
YOLO_MODEL_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "yolo11n.pt")
YOLO_SPORTS_BALL_CLASS = 32
# Low on purpose: the multi-frame confirmation filters out flukes.
YOLO_MIN_CONF = 0.2
# Share of a YOLO ball box that must pass the red mask (a full ball fills ~0.785 of its box).
MIN_RED_IN_BOX = 0.2

DEBUG_IMAGE_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "find_ball_debug.jpg")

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


def load_yolo():
    global _yolo
    if _yolo is None:
        # Lazy import: ultralytics pulls in PyTorch, which takes a few seconds to load.
        from ultralytics import YOLO
        _yolo = YOLO(YOLO_MODEL_PATH)
    return _yolo


def detect_ball(img):
    """Return the biggest red ball YOLO finds, else fall back to the colour detector; None if neither sees one."""
    h, w = img.shape[:2]
    result = load_yolo().predict(img, classes=[YOLO_SPORTS_BALL_CLASS], conf=YOLO_MIN_CONF, verbose=False)[0]
    mask = red_mask(img)
    best = None
    for x1, y1, x2, y2 in result.boxes.xyxy.tolist():
        box = mask[int(y1):int(y2), int(x1):int(x2)]
        if box.size == 0 or np.count_nonzero(box) / box.size < MIN_RED_IN_BOX:
            continue
        # The longer side is the diameter even when the frame edge clips the ball.
        r = max(x2 - x1, y2 - y1) / 2
        if best is None or r > best[2]:
            best = ((x1 + x2) / 2, y2, r)
    if best is None:
        # COCO's "sports ball" can miss plain toy balls, so keep the colour detector as a backup.
        return detect_red_ball(img)
    x, bottom, r = best
    return Ball(offset=(x - w / 2) / (w / 2), radius_frac=r / w, touches_bottom=bottom >= h * 0.97)


def is_close(ball):
    return (ball.radius_frac >= CLOSE_RADIUS_FRAC
            or (ball.touches_bottom and ball.radius_frac >= CLOSE_CLIPPED_RADIUS_FRAC))


class FindRedBall:
    """Spin in place until a red ball is seen, drive to it in stop-and-look steps, then beep three times."""

    def __init__(self, tcp, on_state_changed=None):
        self.tcp = tcp
        self.on_state_changed = on_state_changed  # called with (running)
        self.running = False
        self._frame = None  # (received_at, bgr image); written by the network thread
        self._next = None
        self._beeping = False
        self._timer = QTimer()
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._fire)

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
        self._search_pulses = 0
        self._search_dir = SEARCH_DIRECTION
        self._set_running(True)
        self._look(self._on_search_look)

    def stop(self):
        self._timer.stop()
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

    def _drive(self, left, right, ms, then):
        if not self.tcp.sendData(f"{cmd.CMD_MOTOR}#{left}#{left}#{right}#{right}\n"):
            print("Find ball: lost connection")
            self.stop()
            return
        self._after(ms, lambda: self._halt_then_look(then))

    def _turn(self, direction, ms, then):
        # Positive direction turns right (clockwise), matching Spin.
        left = TURN_SPEED * direction
        self._drive(left, -left, ms, then)

    def _halt_then_look(self, then):
        self.tcp.send_motor_stop()
        self._look(then, SETTLE_S)

    def _look(self, then, wait_s=FRAME_LAG_S):
        now = time.monotonic()
        self._look_since = now + wait_s
        self._look_deadline = now + LOOK_TIMEOUT_S
        self._look_then = then
        self._after(FRAME_POLL_MS, self._poll_frame)

    def _poll_frame(self):
        frame = self._frame
        if frame and frame[0] >= self._look_since:
            self._look_then(detect_ball(frame[1]))
        elif time.monotonic() > self._look_deadline:
            print("Find ball: no video frames; open the video first")
            self.stop()
        else:
            self._after(FRAME_POLL_MS, self._poll_frame)

    def _on_search_look(self, ball):
        if ball:
            self._first_sighting = ball
            self._confirmations = 1
            self._look(self._on_confirm_look)
            return
        if self._search_pulses >= MAX_SEARCH_PULSES:
            print("Find ball: no red ball found")
            self._save_debug_image()
            self.stop()
            return
        self._search_pulses += 1
        self._turn(self._search_dir, SEARCH_PULSE_MS, self._on_search_look)

    def _on_confirm_look(self, ball):
        first = self._first_sighting
        if ball is None or abs(ball.offset - first.offset) > CONFIRM_MAX_SHIFT:
            print(f"Find ball: ignored unconfirmed sighting (offset={first.offset:+.2f} "
                  f"radius_frac={first.radius_frac:.3f})")
            self._on_search_look(None)
            return
        self._confirmations += 1
        if self._confirmations < CONFIRM_LOOKS:
            self._look(self._on_confirm_look)
            return
        print(f"Find ball: ball spotted (offset={ball.offset:+.2f} radius_frac={ball.radius_frac:.3f}), approaching")
        self._misses = 0
        self._last_ball = ball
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
            else:
                # Resume searching toward the side the ball was last seen on.
                print("Find ball: lost the ball, searching again")
                self._search_pulses = 0
                self._on_search_look(None)
            return

        self._misses = 0
        self._last_ball = ball
        self._search_dir = 1 if ball.offset > 0 else -1
        print(f"Find ball: offset={ball.offset:+.2f} radius_frac={ball.radius_frac:.3f} "
              f"touches_bottom={ball.touches_bottom} close={is_close(ball)}")
        if is_close(ball):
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

    def _save_debug_image(self):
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
