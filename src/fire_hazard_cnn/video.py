"""Frame sources sampled at a fixed rate.

* Video files are sampled deterministically by frame index, so evaluation is
  reproducible and runs as fast as the model allows.
* Live cameras (USB, network, Pi camera) are read by a background thread that
  keeps only the newest frame. Without this, OpenCV buffers the frames of a
  network camera, and a slow model ends up looking at the past.

To see what happens when you unplug a camera, run this and pull the cable:

    uv run python -m fire_hazard_cnn.video 0
"""

from __future__ import annotations

import argparse
import logging
import threading
import time
from collections.abc import Callable, Iterator
from functools import partial
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

log = logging.getLogger(__name__)

Frame = tuple[float, np.ndarray]  # (t_seconds, BGR image)

LOST_AFTER_S = 3.0  # without a new picture
RECONNECT_AFTER_S = 5.0  # wait this long before opening the camera again
READ_TIMEOUT_S = 5.0
STUCK_AFTER_S = 60.0


class CameraStuckError(RuntimeError):
    """The camera's driver doesn't answer any more. Only restarting the program helps."""


def iter_video_file(path: str | Path, fps: float) -> Iterator[Frame]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise OSError(f"cannot open video: {path}")
    native = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1, round(native / fps))
    idx = 0
    try:
        while True:
            if idx % step == 0:
                ok, frame = cap.read()
                if not ok:
                    break
                yield idx / native, frame
            elif not cap.grab():
                break
            idx += 1
    finally:
        cap.release()


def video_duration_s(path: str | Path) -> float:
    cap = cv2.VideoCapture(str(path))
    try:
        native = cap.get(cv2.CAP_PROP_FPS) or 25.0
        return (cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) / native
    finally:
        cap.release()


class _Camera(Protocol):
    def read(self) -> np.ndarray | None:
        """The next picture. None, or an error, if there isn't one."""

    def close(self) -> None: ...


class _OpenCVCamera:
    """A USB camera (its number) or a network camera (its address)."""

    def __init__(self, source: int | str) -> None:
        if isinstance(source, str) and "://" in source:
            # Without these limits, a network camera that disappears blocks us for half a minute.
            limit_ms = int(READ_TIMEOUT_S * 1000)
            self._cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG, [
                cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, limit_ms, cv2.CAP_PROP_READ_TIMEOUT_MSEC, limit_ms])
        else:
            self._cap = cv2.VideoCapture(source)
        if not self._cap.isOpened():
            self._cap.release()
            raise OSError("cannot open the camera")  # not its address, which can hold a password
        self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    def read(self) -> np.ndarray | None:
        ok, frame = self._cap.read()
        return frame if ok else None

    def close(self) -> None:
        self._cap.release()


class _PiCamera:
    """The camera on the Pi's ribbon cable."""

    def __init__(self, size: tuple[int, int] = (1280, 720)) -> None:
        from picamera2 import Picamera2  # installed via apt on Raspberry Pi OS

        self._cam = Picamera2()
        try:
            self._cam.configure(self._cam.create_video_configuration(main={"size": size, "format": "RGB888"}))
            self._cam.start()
        except BaseException:
            self.close()
            raise

    def read(self) -> np.ndarray:
        # Picamera2's "RGB888" buffer is laid out B,G,R in memory, i.e.
        # already what OpenCV calls BGR.
        return self._cam.capture_array(wait=READ_TIMEOUT_S)

    def close(self) -> None:
        # After a read that timed out, closing would wait for that read for ever.
        self._cam.cancel_all_and_flush()
        self._cam.close()


class _LatestFrameReader:
    """Continuously reads a live camera, and keeps only the newest picture.

    When the pictures stop, it closes the camera and opens it again, until that works.
    """

    def __init__(self, open_camera: Callable[[], _Camera]) -> None:
        self._open_camera = open_camera
        self._lock = threading.Lock()
        self._frame: np.ndarray | None = None
        self._seq = 0
        self._last_problem = ""
        self._answered_at = time.monotonic()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="camera-reader", daemon=True)
        self._thread.start()

    def latest(self) -> tuple[int, np.ndarray | None]:
        """The newest picture, and its number. The same number means the same picture."""
        with self._lock:
            return self._seq, self._frame

    def silent_for_s(self) -> float:
        """How long the thread has been waiting for the driver. Long means that it hangs."""
        return time.monotonic() - self._answered_at

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2)  # so that the camera is closed when we return, unless it hangs

    def _run(self) -> None:
        while not self._stop.is_set():
            camera = None
            try:
                camera = self._open_camera()
                self._read(camera)
            except Exception as e:  # whatever goes wrong, trying again is all we can do
                self._report(f"{type(e).__name__}: {e}")
            finally:
                if camera is not None:
                    self._close(camera)
            self._answered_at = time.monotonic()
            self._stop.wait(RECONNECT_AFTER_S)

    def _read(self, camera: _Camera) -> None:
        last_picture_at = time.monotonic()
        while not self._stop.is_set():
            frame = camera.read()
            now = self._answered_at = time.monotonic()
            if frame is not None:
                last_picture_at = now
                self._last_problem = ""
                with self._lock:
                    self._frame, self._seq = frame, self._seq + 1
            elif now - last_picture_at > LOST_AFTER_S:
                raise OSError("no more pictures")
            else:
                time.sleep(0.02)

    def _close(self, camera: _Camera) -> None:
        try:
            camera.close()
        except Exception:
            log.exception("couldn't close the camera")

    def _report(self, problem: str) -> None:
        if problem != self._last_problem:  # an unplugged camera would fill the log otherwise
            log.warning("camera problem (%s). Trying again every %.0f s", problem, RECONNECT_AFTER_S)
            self._last_problem = problem


def iter_live(source: str, fps: float) -> Iterator[tuple[float, np.ndarray | None]]:
    """Yield (monotonic_t, frame) from a live camera at ~``fps``.

    While the camera is lost, this yields (monotonic_t, None) once a second, so
    the caller can say so and keeps running. The pictures come back by themselves.
    """
    if source == "picam":
        open_camera = _PiCamera
    else:
        open_camera = partial(_OpenCVCamera, int(source) if source.isdigit() else source)
    reader = _LatestFrameReader(open_camera)
    period = 1.0 / fps
    last_seq = 0
    try:
        next_t = last_frame_at = time.monotonic()
        last_yield_at = last_frame_at
        while True:
            now = time.monotonic()
            if now < next_t:
                time.sleep(next_t - now)
            now = time.monotonic()
            next_t = max(next_t + period, now)
            seq, frame = reader.latest()
            if seq != last_seq:
                last_seq, last_frame_at, last_yield_at = seq, now, now
                yield now, frame
            elif reader.silent_for_s() > STUCK_AFTER_S:
                raise CameraStuckError(f"the camera's driver hasn't answered for {STUCK_AFTER_S:.0f} s")
            elif now - last_frame_at >= LOST_AFTER_S and now - last_yield_at >= 1.0:
                last_yield_at = now
                yield now, None
    finally:
        reader.stop()


def is_file_source(source: str) -> bool:
    return Path(source).is_file()


# --------------------------------------------------------------------------- trying a camera by hand

def main() -> None:
    parser = argparse.ArgumentParser(description="Watch a camera, and say when it is lost and when it is back.")
    parser.add_argument("source", help="picam, a USB camera's number (0), or a network camera's address")
    source = parser.parse_args().source
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S")

    log.info("opening the camera. Stop with Ctrl-C")
    camera_ok = None
    try:
        for _, frame in iter_live(source, fps=5):
            if (frame is not None) != camera_ok:
                camera_ok = frame is not None
                log.info(f"CAMERA OK, {frame.shape[1]}x{frame.shape[0]}" if camera_ok else "CAMERA LOST")
    except KeyboardInterrupt:
        print("\nstopped")


if __name__ == "__main__":
    main()
