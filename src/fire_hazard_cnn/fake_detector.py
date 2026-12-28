"""Pretends to be the detector, so the other programs can be tested without a fire.

It writes the same files as the real detector, once a second, from a script.
Every photo says TEST and the camera is called "TEST camera", so a fake alarm
can't be mistaken for a real one.

    uv run python -m fire_hazard_cnn.fake_detector alarm

Cases:
    alarm        fire for 20 s, then all clear
    long-fire    smoke first, then fire as well, for 2 min 30 s in total
    camera-lost  the camera drops out for 20 s, then comes back
    hot          the Pi overheats for 20 s, then cools down
    killed       the detector dies in the middle of an alarm
    all          the five above, in that order

After the last case it keeps reporting "all fine" until you press Ctrl-C.
Otherwise the other programs would report a dead detector after every case.
"""

from __future__ import annotations

import argparse
import os
import signal
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from fire_hazard_cnn.contract import Alarm, DetectorState, SharedFiles, new_alarm_id
from fire_hazard_cnn.settings import FAKE_DATA_DIR, FAKE_LIVE_DIR

CAMERA = "TEST camera"
CONFIDENCE = 0.87
TICK_S = 1.0

BOXES = {"fire": (380, 170, 500, 310), "smoke": (120, 90, 330, 250)}  # left, top, right, bottom
COLORS = {"fire": (0, 110, 255), "smoke": (190, 190, 190)}  # blue, green, red


# --------------------------------------------------------------------------- the scripts

@dataclass(frozen=True)
class Step:
    """What the detector reports for some seconds. An alarm lasts while ``kinds`` isn't empty."""

    seconds: int
    says: str
    kinds: tuple[str, ...] = ()
    camera_ok: bool = True
    cpu_temp_c: float = 55.0


CASES: dict[str, tuple[Step, ...]] = {
    "alarm": (
        Step(5, "all fine"),
        Step(20, "ALARM: fire", kinds=("fire",)),
        Step(5, "all clear"),
    ),
    "long-fire": (
        Step(5, "all fine"),
        Step(30, "ALARM: smoke", kinds=("smoke",)),
        Step(120, "same alarm, now fire as well", kinds=("fire", "smoke")),
        Step(5, "all clear"),
    ),
    "camera-lost": (
        Step(5, "all fine"),
        Step(20, "camera lost", camera_ok=False),
        Step(5, "camera is back"),
    ),
    "hot": (
        Step(5, "all fine"),
        Step(20, "too hot", cpu_temp_c=84.0),
        Step(5, "cooled down"),
    ),
    "killed": (
        Step(5, "all fine"),
        Step(5, "ALARM: fire", kinds=("fire",)),
        # main() then kills this program, and the alarm is left switched on
    ),
}


# --------------------------------------------------------------------------- the pictures

def draw_frame(kinds: tuple[str, ...], when: float, boxes: bool) -> bytes:
    """A JPEG that is clearly a test picture."""
    image = np.full((360, 640, 3), 60, np.uint8)
    for kind in kinds:
        left, top, right, bottom = BOXES[kind]
        middle, size = ((left + right) // 2, (top + bottom) // 2), ((right - left) // 2, (bottom - top) // 2)
        cv2.ellipse(image, middle, size, 0, 0, 360, COLORS[kind], -1, cv2.LINE_AA)
        if boxes:
            cv2.rectangle(image, (left, top), (right, bottom), (255, 255, 255), 2)
            cv2.putText(image, f"{kind} {CONFIDENCE:.2f}", (left, top - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(image, "TEST - NOT A REAL FIRE", (20, 45),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(image, f"{datetime.fromtimestamp(when):%Y-%m-%d %H:%M:%S}", (20, 340),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    ok, jpeg = cv2.imencode(".jpg", image)
    if not ok:
        raise RuntimeError("could not make the test picture")
    return jpeg.tobytes()


# --------------------------------------------------------------------------- the detector

class FakeDetector:
    """Plays steps into the shared files. Tests pass their own clock, so they don't wait."""

    def __init__(
        self,
        shared: SharedFiles,
        clock: Callable[[], float] = time.time,
        monotonic: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        say: Callable[[str], None] = print,
    ) -> None:
        self._shared = shared
        self._clock = clock
        self._monotonic = monotonic
        self._sleep = sleep
        self._say = say
        self._alarm: Alarm | None = None

    def play(self, steps: tuple[Step, ...]) -> None:
        for step in steps:
            self._say(f"{datetime.fromtimestamp(self._clock()):%H:%M:%S}  {step.says} ({step.seconds} s)")
            for _ in range(step.seconds):
                self._tick(step)

    def stay_healthy(self) -> None:
        """Keep reporting that all is fine, until the program is stopped."""
        while True:
            self._tick(Step(1, "all fine"))

    def _tick(self, step: Step) -> None:
        started = self._monotonic()
        self._report(step)
        self._sleep(max(0.0, TICK_S - (self._monotonic() - started)))

    def _report(self, step: Step) -> None:
        now = self._clock()
        if step.camera_ok:  # with no camera there is no new frame, so the old one stays
            self._shared.write_latest(draw_frame(step.kinds, now, boxes=False))
        if not step.kinds:
            self._alarm = None
        elif self._alarm is None:
            # The alarm file goes first, so whoever sees the alarm in the state
            # can already open it.
            self._alarm = self._shared.write_alarm(
                Alarm(id=new_alarm_id(now), camera=CAMERA, kind=step.kinds[0],
                      confidence=CONFIDENCE, started_at=now),
                draw_frame(step.kinds, now, boxes=True),
            )
        self._shared.write_state(DetectorState(
            alarm_id=self._alarm.id if self._alarm else None,
            kinds=step.kinds,
            alarm_started_at=self._alarm.started_at if self._alarm else None,
            camera_ok=step.camera_ok,
            cpu_temp_c=step.cpu_temp_c,
        ))


def another_detector_runs(shared: SharedFiles, sleep: Callable[[float], None] = time.sleep) -> bool:
    """True if something else keeps writing state.json here.

    A state that is only recent isn't enough: it may be left from our last run.
    """
    before = shared.read_state()
    if not shared.is_fresh(before):
        return False
    sleep(2.5 * TICK_S)
    after = shared.read_state()
    return after is not None and after.updated_mono != before.updated_mono


# --------------------------------------------------------------------------- command line

def main() -> None:
    parser = argparse.ArgumentParser(description="Play a scripted alarm without a camera or a fire.")
    parser.add_argument("case", choices=[*CASES, "all"])
    parser.add_argument("--data-dir", type=Path, default=FAKE_DATA_DIR, help="alarms and photos")
    parser.add_argument("--live-dir", type=Path, default=FAKE_LIVE_DIR, help="state.json and latest.jpg")
    args = parser.parse_args()

    shared = SharedFiles(args.data_dir, args.live_dir)
    if another_detector_runs(shared):
        raise SystemExit(f"Another detector is already writing to {args.live_dir}. Stop it first.")

    print(f"alarms: {shared.alarms_dir}\nstate:  {shared.state_path}")
    detector = FakeDetector(shared, say=lambda text: print(text, flush=True))
    try:
        for name in CASES if args.case == "all" else [args.case]:
            print(f"\n--- {name}", flush=True)
            detector.play(CASES[name])
            if name == "killed":
                print("killing this program. The alarm stays on in state.json, and "
                      "the other programs should report a fault 10 s from now", flush=True)
                os.kill(os.getpid(), signal.SIGKILL)  # no clean-up, as in a real crash
        print("\ndone. Reporting \"all fine\" until you press Ctrl-C", flush=True)
        detector.stay_healthy()
    except KeyboardInterrupt:
        print("\nstopped. The other programs should report a fault 10 s from now")


if __name__ == "__main__":
    main()
