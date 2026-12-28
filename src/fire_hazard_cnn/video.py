"""Frame sources sampled at a fixed rate.

* Video files are sampled deterministically by frame index, so evaluation is
  reproducible and runs as fast as the model allows.
* Live sources (USB camera, RTSP, Pi camera) are read by a background thread
  that keeps only the newest frame. Without this, OpenCV buffers RTSP frames
  and a slow model ends up looking at the past.
"""
from __future__ import annotations

import logging
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger(__name__)

Frame = tuple[float, np.ndarray]  # (t_seconds, BGR image)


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


class _LatestFrameReader:
    """Continuously reads a live source, exposing only the newest frame."""

    def __init__(self, open_fn, reconnect_delay_s: float = 5.0):
        self._open_fn = open_fn
        self._delay = reconnect_delay_s
        self._lock = threading.Lock()
        self._frame: np.ndarray | None = None
        self._seq = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                read = self._open_fn()
            except Exception as e:
                log.warning("source open failed (%s); retrying in %.0fs", e, self._delay)
                self._stop.wait(self._delay)
                continue
            failures = 0
            while not self._stop.is_set():
                frame = read()
                if frame is None:
                    failures += 1
                    if failures > 50:
                        log.warning("source stalled; reconnecting")
                        break
                    time.sleep(0.02)
                    continue
                failures = 0
                with self._lock:
                    self._frame, self._seq = frame, self._seq + 1

    def latest(self) -> tuple[int, np.ndarray | None]:
        with self._lock:
            return self._seq, self._frame

    def stop(self) -> None:
        self._stop.set()


def _opencv_open(source):
    def open_fn():
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise OSError(f"cannot open {source}")
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        def read():
            ok, frame = cap.read()
            return frame if ok else None

        return read

    return open_fn


def _picamera_open(size=(1280, 720)):
    def open_fn():
        from picamera2 import Picamera2  # installed via apt on Raspberry Pi OS

        cam = Picamera2()
        cam.configure(cam.create_video_configuration(main={"size": size, "format": "RGB888"}))
        cam.start()

        def read():
            # Picamera2's "RGB888" buffer is laid out B,G,R in memory, i.e.
            # already what OpenCV calls BGR.
            return cam.capture_array()

        return read

    return open_fn


def iter_live(source: str, fps: float) -> Iterator[Frame]:
    """Yield (monotonic_t, frame) from a live source at ~``fps``."""
    if source == "picam":
        open_fn = _picamera_open()
    else:
        open_fn = _opencv_open(int(source) if source.isdigit() else source)
    reader = _LatestFrameReader(open_fn)
    period = 1.0 / fps
    last_seq = 0
    try:
        next_t = time.monotonic()
        while True:
            now = time.monotonic()
            if now < next_t:
                time.sleep(next_t - now)
            next_t = max(next_t + period, time.monotonic())
            seq, frame = reader.latest()
            if frame is None or seq == last_seq:
                continue
            last_seq = seq
            yield time.monotonic(), frame
    finally:
        reader.stop()


def is_file_source(source: str) -> bool:
    return Path(source).is_file()
