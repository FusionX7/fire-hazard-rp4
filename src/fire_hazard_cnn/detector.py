"""Watches the camera for fire and smoke, and tells the other programs what it sees.

    uv run python -m fire_hazard_cnn.detector                    # the camera in settings.toml
    uv run python -m fire_hazard_cnn.detector --source 0         # another camera, such as the Mac's
    uv run python -m fire_hazard_cnn.detector --source clip.mp4  # a video, to try it out

A video is a test, so it goes to the same folders as the fake detector. Follow
it with "notifier --fake", which marks every message as TEST.

It writes state.json and latest.jpg every second, and a file and a photo for
each alarm. If the model fails, the program stops instead of carrying on blind:
then state.json goes stale, and the notifier says that the detector isn't running.
"""

from __future__ import annotations

import argparse
import logging
import os
import signal
import sys
import time
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import closing
from pathlib import Path

import cv2
import numpy as np

from fire_hazard_cnn.alarm import Detection, detections_from_result
from fire_hazard_cnn.contract import KINDS, SharedFiles
from fire_hazard_cnn.settings import FAKE_DATA_DIR, FAKE_LIVE_DIR, SettingsError, load_settings
from fire_hazard_cnn.state import AlarmTracker
from fire_hazard_cnn.video import CameraStuckError, is_file_source, iter_live, iter_video_file

log = logging.getLogger(__name__)

# Every second. A bit less, or the fifth frame of a second could come just too early.
REPORT_EVERY_S = 0.9
LOG_SPEED_EVERY_S = 60.0

COLORS = {"fire": (0, 80, 255), "smoke": (200, 200, 200)}  # blue, green, red
TEMPERATURE_FILE = Path("/sys/class/thermal/thermal_zone0/temp")  # the Pi has it, a Mac doesn't


class ModelError(RuntimeError):
    pass


class Model:
    """Finds fire and smoke in one picture."""

    def __init__(self, path: Path, confidence: Mapping[str, float]) -> None:
        if not path.exists():
            raise ModelError(f"there is no model at {path}. Check [detector] in settings.toml")
        # Ultralytics may otherwise install packages while a fire alarm is starting up.
        os.environ.setdefault("YOLO_AUTOINSTALL", "false")
        from ultralytics import YOLO  # takes seconds, so not when only the rest of this file is needed

        self._confidence = dict(confidence)
        self._yolo = YOLO(path, task="detect")
        self(np.zeros((720, 1280, 3), np.uint8))  # the first picture is slow, so get it over with
        missing = set(KINDS) - set(self._yolo.names.values())
        if missing:
            raise ModelError(f"{path.name} can't find {' or '.join(sorted(missing))}. Is it the right model?")

    def __call__(self, frame: np.ndarray) -> list[Detection]:
        result = self._yolo.predict(frame, conf=min(self._confidence.values()), verbose=False)[0]
        return [d for d in detections_from_result(result) if d.conf >= self._confidence.get(d.cls_name, 1.0)]


class Detector:
    def __init__(
        self,
        shared: SharedFiles,
        find: Callable[[np.ndarray], Sequence[Detection]],
        tracker: AlarmTracker,
        temperature: Callable[[], float | None],
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self._shared = shared
        self._find = find
        self._tracker = tracker
        self._temperature = temperature
        self._monotonic = monotonic
        self._reported: tuple | None = None
        self._reported_at = float("-inf")
        self._frames = 0
        self._busy_s = 0.0
        self._counting_since = monotonic()

    def run(self, frames: Iterable[tuple[float, np.ndarray | None]]) -> None:
        for t, frame in frames:
            self.step(t, frame)
            if self._monotonic() - self._counting_since >= LOG_SPEED_EVERY_S:
                self.log_speed()

    def step(self, t: float, frame: np.ndarray | None) -> None:
        """Handle one picture, or None while the camera is lost."""
        if frame is not None:
            started = self._monotonic()
            detections = self._find(frame)
            self._busy_s += self._monotonic() - started
            self._frames += 1
            alarm = self._tracker.update(t, detections)
            if alarm is not None:
                # Before the state, so that whoever reads the state can open the alarm.
                self._save("an alarm", lambda: self._shared.write_alarm(alarm, to_jpeg(draw(frame, detections))))
        self._report(frame)

    def _report(self, frame: np.ndarray | None) -> None:
        state = self._tracker.state(camera_ok=frame is not None, cpu_temp_c=self._temperature())
        news = (state.alarm_id, state.kinds, state.camera_ok)
        now = self._monotonic()
        due = now - self._reported_at >= REPORT_EVERY_S
        if not due and news == self._reported:
            return
        if self._reported is None or self._reported[2] != state.camera_ok:
            log.info("camera OK" if state.camera_ok else "camera lost")
        self._reported = news
        self._save("the state", lambda: self._shared.write_state(state))
        if due:
            self._reported_at = now
            if frame is not None:
                self._save("the newest picture", lambda: self._shared.write_latest(to_jpeg(frame)))

    def _save(self, what: str, write: Callable[[], object]) -> None:
        # With a full disk, watching on is still worth it: the state is in
        # memory, and the notifier sends an alarm even if its file is missing.
        try:
            write()
        except OSError:
            log.exception("couldn't save %s", what)

    def log_speed(self) -> None:
        now = self._monotonic()
        if self._frames:
            temp = self._temperature()
            log.info("%.1f frames a second, %.0f ms each%s", self._frames / max(now - self._counting_since, 1e-6),
                     1000 * self._busy_s / self._frames, f", {temp:.0f} °C" if temp is not None else "")
        self._frames, self._busy_s, self._counting_since = 0, 0.0, now


# --------------------------------------------------------------------------- pictures and time

def draw(frame: np.ndarray, detections: Sequence[Detection]) -> np.ndarray:
    """A copy of the picture with a box around everything that was found."""
    image = frame.copy()
    height, width = image.shape[:2]
    thick = max(1, round(height / 240))
    size = height / 720
    for d in detections:
        left, top, right, bottom = (round(v * side) for v, side in
                                    zip(d.xyxyn, (width, height, width, height), strict=True))
        cv2.rectangle(image, (left, top), (right, bottom), COLORS[d.cls_name], thick)
        text_at = (left, max(top - 2 * thick, round(24 * size)))  # inside the picture, also for a box at the top
        for color, extra in (((0, 0, 0), 2), (COLORS[d.cls_name], 0)):  # a dark edge, to read it on any background
            cv2.putText(image, f"{d.cls_name} {d.conf:.0%}", text_at, cv2.FONT_HERSHEY_SIMPLEX, size, color,
                        thick + extra, cv2.LINE_AA)
    return image


def to_jpeg(image: np.ndarray) -> bytes:
    ok, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise OSError("couldn't make a JPEG")
    return jpeg.tobytes()


def cpu_temperature() -> float | None:
    try:
        return int(TEMPERATURE_FILE.read_text()) / 1000
    except (OSError, ValueError):
        return None


def in_real_time(frames: Iterable[tuple[float, np.ndarray]]) -> Iterator[tuple[float, np.ndarray]]:
    """Play a video at its own speed. The other programs work with real seconds."""
    started = None
    for t, frame in frames:
        started = time.monotonic() - t if started is None else started
        time.sleep(max(0.0, started + t - time.monotonic()))
        yield t, frame


# --------------------------------------------------------------------------- command line

def main() -> None:
    parser = argparse.ArgumentParser(description="Watch a camera for fire and smoke.")
    parser.add_argument("--source", help="picam, a camera's number, a network address or a video file "
                                         "(default: from settings.toml)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S")
    # Stopping the service then closes the camera too, like Ctrl-C does.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))

    try:
        settings = load_settings()
    except SettingsError as e:
        raise SystemExit(str(e)) from None
    source = args.source or settings.camera_source
    is_test = is_file_source(source)
    shared = SharedFiles(FAKE_DATA_DIR, FAKE_LIVE_DIR) if is_test else settings.shared_files()
    camera = "TEST video" if is_test else settings.camera_name
    if shared.detector_is_running():
        raise SystemExit("Another detector is already running. Stop it first.")

    confidence = {"fire": settings.fire_confidence, "smoke": settings.smoke_confidence}
    log.info("loading the model")
    try:
        model = Model(settings.model_path, confidence)
    except ModelError as e:
        raise SystemExit(str(e)) from None
    detector = Detector(shared, model, AlarmTracker(camera, confidence), cpu_temperature)

    fps = settings.frames_per_second
    frames = in_real_time(iter_video_file(source, fps)) if is_test else iter_live(source, fps)
    log.info("watching %s", "the video. Alarms go to runs/fake" if is_test else camera)
    try:
        with closing(frames):
            detector.run(frames)
        log.info("the video is over")
    except CameraStuckError as e:
        raise SystemExit(str(e)) from None
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        detector.log_speed()


if __name__ == "__main__":
    main()
