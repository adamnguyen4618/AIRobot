from Command import COMMAND as cmd
from skills.find_object import (BEEP_FREQ, BEEP_MS, BUZZER_OFF, DRIVE_SPEED, MAX_SEARCH_PULSES, MIN_TURN_MS,
                                TURN_MS_PER_OFFSET, FindRedBall, detect_person)

# Half the person's box width / frame width at which the car stops; Find Person uses 0.38.
FOLLOW_CLOSE_RADIUS_FRAC = 0.43
# Lower than FOLLOW_CLOSE_RADIUS_FRAC so box-width jitter at the stopping distance doesn't restart the approach.
FOLLOW_AGAIN_RADIUS_FRAC = 0.35
# Wider than ALIGN_TOLERANCE: a close person's box shifts a lot with arm movements.
WATCH_ALIGN_TOLERANCE = 0.4
# The person must look moved in this many watch looks in a row before the car reacts.
WATCH_CONFIRM_LOOKS = 3
WATCH_INTERVAL_S = 0.2
# About 2.5 s without seeing the person before searching again.
WATCH_MAX_MISSES = 10
# Extra forward drive when a short/seated person drops below the raised camera before looking close.
FINAL_CREEP_MS = 300

# CMD_MATRIX_MOD values from the car firmware's Emotion_Show().
JOY_FACE = 3  # smile
DEFAULT_FACE = 6  # blink; the app's Matrix_Mode4 default


def is_follow_close(person):
    return person.radius_frac >= FOLLOW_CLOSE_RADIUS_FRAC


class FollowPerson(FindRedBall):
    """Find a person and drive up to them, beep once, then wait and follow again whenever they move."""

    search_forever = True

    def __init__(self, tcp, on_state_changed=None):
        super().__init__(tcp, on_state_changed, detect_person, is_follow_close)
        self._watching = False
        self._joyful = False

    def start(self):
        super().start()
        if self.running:
            self._set_face(DEFAULT_FACE)

    def stop(self):
        self._watching = False
        if self._joyful:
            self._set_face(DEFAULT_FACE)
        super().stop()

    def _set_face(self, mode):
        self._joyful = mode == JOY_FACE
        self.tcp.sendData(f"{cmd.CMD_MATRIX_MOD}#{mode}\n")

    def _found(self):
        if not is_follow_close(self._last_ball):
            print("Follow person: lost below the camera, creeping closer")
            self.tcp.sendData(f"{cmd.CMD_MOTOR}#{DRIVE_SPEED}#{DRIVE_SPEED}#{DRIVE_SPEED}#{DRIVE_SPEED}\n")
            self._after(FINAL_CREEP_MS, self._creep_done)
            return
        self._beep()

    def _creep_done(self):
        self.tcp.send_motor_stop()
        self._beep()

    def _beep(self):
        self._beeping = True
        self.tcp.sendData(f"{cmd.CMD_BUZZER}#1#{BEEP_FREQ}\n")
        self._after(BEEP_MS, self._beep_done)

    def _beep_done(self):
        self.tcp.sendData(BUZZER_OFF)
        self._beeping = False
        self._set_face(JOY_FACE)
        print("Follow person: waiting for the person to move")
        self._watch()

    def _watch(self):
        self._watching = True
        self._watch_misses = 0
        self._moved_looks = 0
        self._look(self._on_watch_look, WATCH_INTERVAL_S)

    def _on_watch_look(self, person):
        if person is None:
            self._watch_misses += 1
            if self._watch_misses < WATCH_MAX_MISSES:
                self._look(self._on_watch_look, WATCH_INTERVAL_S)
                return
            print("Follow person: person left, searching again")
            self._set_face(DEFAULT_FACE)
            self._watching = False
            self._approaching = False
            self._search_pulses = 0
            self._search_limit = MAX_SEARCH_PULSES
            self._on_search_look(None)
            return

        self._watch_misses = 0
        self._last_ball = person
        moved_away = person.radius_frac < FOLLOW_AGAIN_RADIUS_FRAC
        off_center = abs(person.offset) > WATCH_ALIGN_TOLERANCE
        if moved_away or off_center:
            self._moved_looks += 1
        else:
            self._moved_looks = 0
        if self._moved_looks < WATCH_CONFIRM_LOOKS:
            self._look(self._on_watch_look, WATCH_INTERVAL_S)
            return

        self._watching = False
        self._search_dir = 1 if person.offset > 0 else -1
        if moved_away:
            print(f"Follow person: person moved away (radius_frac={person.radius_frac:.3f}), following")
            self._set_face(DEFAULT_FACE)
            self._misses = 0
            self._on_approach_look(person)
        else:
            # Still close, just turn to face them again without another beep.
            print(f"Follow person: person moved aside (offset={person.offset:+.2f}), turning")
            ms = max(MIN_TURN_MS, TURN_MS_PER_OFFSET * abs(person.offset))
            self._turn(self._search_dir, ms, lambda _: self._watch())

    def _save_look(self, frame, person):
        # Waiting can last minutes; don't fill the debug folder with near-identical frames.
        if not self._watching:
            super()._save_look(frame, person)
