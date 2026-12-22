import difflib
import time
import warnings
from concurrent.futures import ThreadPoolExecutor

from PyQt5.QtCore import QObject, QTimer, pyqtSignal

from Command import COMMAND as cmd
from skills.circle import CIRCLE_DURATION_MS, Circle
from skills.spin import SPIN_DURATION_MS, Spin

SCAN_INTERVAL_MS = 2000
# Uppercase only, so look-alike digits (5, 1, 0) are forced to their letters; print signs in capitals.
OCR_ALLOWLIST = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
MIN_OCR_CONF = 0.4
MATCH_CUTOFF = 0.75
CONFIRM_READS = 2
# Frames right after a move are blurred or still in flight.
SETTLE_S = 0.5

BEEP_FREQ = 2500
BEEP_MS = 300
BUZZER_OFF = f"{cmd.CMD_BUZZER}#0\n"

_reader = None


def load_reader():
    global _reader
    if _reader is None:
        # Lazy import: easyocr pulls in torch and downloads its models on first use.
        import easyocr
        # easyocr's DataLoader always asks for pin_memory, which torch warns about on every read on Macs.
        warnings.filterwarnings("ignore", message="'pin_memory' argument is set as true but not supported on MPS")
        # quantize=False avoids torch's deprecated quantized-tensor API; the speed cost is negligible for a few words.
        _reader = easyocr.Reader(["en"], gpu=False, verbose=False, quantize=False)
    return _reader


def read_words(img):
    results = load_reader().readtext(img, allowlist=OCR_ALLOWLIST)
    return [w for _, text, conf in results if conf >= MIN_OCR_CONF for w in text.split()]


class ReadCommand(QObject):
    """Read text from the camera every few seconds; on a known command word, beep and run that skill."""

    _ocr_done = pyqtSignal(list)

    def __init__(self, tcp, spin, circle, on_state_changed=None):
        super().__init__()
        self.tcp = tcp
        self.spin = spin
        self.circle = circle
        self.on_state_changed = on_state_changed  # called with (running)
        # name -> (skill, direction, per-direction duration_ms)
        self.commands = {
            "SPIN": (spin, Spin.RIGHT, SPIN_DURATION_MS),
            "CIRCLE": (circle, Circle.RIGHT, CIRCLE_DURATION_MS),
        }
        self.running = False
        self._frame = None  # (received_at, bgr image); written by the network thread
        self._busy = False
        self._quiet_until = 0.0
        self._candidate = None
        self._hits = 0
        self._last_done = None
        self._pool = ThreadPoolExecutor(max_workers=1)
        self._ocr_done.connect(self._on_words)
        self._scan_timer = QTimer()
        self._scan_timer.timeout.connect(self._scan)
        self._beep_timer = QTimer()
        self._beep_timer.setSingleShot(True)
        self._beep_timer.timeout.connect(self._run_pending)
        self._pending = None

    def feed_frame(self, img):
        self._frame = (time.monotonic(), img)

    def toggle(self):
        if self.running:
            self.stop()
        else:
            self.start()

    def start(self):
        if not self.tcp.connect_Flag:
            print("Read command: car is not connected")
            return
        load_reader()
        self._candidate, self._hits, self._last_done = None, 0, None
        self._quiet_until = time.monotonic() + SETTLE_S
        self._set_running(True)
        self._scan_timer.start(SCAN_INTERVAL_MS)

    def stop(self):
        self._scan_timer.stop()
        if self._beep_timer.isActive():
            self._beep_timer.stop()
            self.tcp.sendData(BUZZER_OFF)
        self._pending = None
        if not self.running:
            return
        self.spin.stop()
        self.circle.stop()
        self._set_running(False)

    def _moving(self):
        return self.spin.spinning or self.circle.running

    def _scan(self):
        frame = self._frame
        if self._busy or self._pending or self._moving() or not frame or frame[0] < self._quiet_until:
            return
        self._busy = True
        self._pool.submit(self._ocr, frame[1])

    def _ocr(self, img):
        # Runs on the worker thread; an exception here would otherwise leave _busy stuck.
        try:
            words = read_words(img)
        except Exception as e:
            print(f"Read command: OCR failed: {e}")
            words = []
        self._ocr_done.emit(words)

    def _on_words(self, words):
        self._busy = False
        if not self.running:
            return
        match = next((m for w in words for m in difflib.get_close_matches(w, self.commands, 1, MATCH_CUTOFF)), None)
        print(f"Read command: saw {words or 'nothing'} -> {match or 'no command'}")
        if match is None or match == self._last_done:
            # A command re-arms only once its sign has left the view, so one sign runs it once.
            self._last_done = match
            self._candidate, self._hits = None, 0
            return
        self._hits = self._hits + 1 if match == self._candidate else 1
        self._candidate = match
        if self._hits < CONFIRM_READS:
            return
        print(f"Read command: running {match}")
        self._candidate, self._hits, self._last_done = None, 0, match
        self._pending = match
        self.tcp.sendData(f"{cmd.CMD_BUZZER}#1#{BEEP_FREQ}\n")
        self._beep_timer.start(BEEP_MS)

    def _run_pending(self):
        self.tcp.sendData(BUZZER_OFF)
        name, self._pending = self._pending, None
        if not name or not self.running:
            return
        skill, direction, durations = self.commands[name]
        skill.start(direction)
        self._quiet_until = time.monotonic() + durations[direction] / 1000 + SETTLE_S

    def _set_running(self, value):
        self.running = value
        if self.on_state_changed:
            self.on_state_changed(value)
