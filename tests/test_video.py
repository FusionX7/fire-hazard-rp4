"""Frames must come at the right times, and a live camera must never show the past."""

import itertools
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from fire_hazard_cnn import video
from fire_hazard_cnn.video import CameraStuckError, is_file_source, iter_live, iter_video_file, video_duration_s


def picture(number):
    return np.full((48, 64, 3), number, np.uint8)


# video files -----------------------------------------------------------------

@pytest.fixture
def clip(tmp_path):
    """Two seconds at 30 frames a second. Each frame is a bit brighter than the one before."""
    path = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, (64, 48))
    for number in range(60):
        writer.write(picture(number * 4))
    writer.release()
    return path


def test_file_is_sampled_at_the_asked_rate(clip):
    frames = list(iter_video_file(clip, fps=5))
    assert [t for t, _ in frames] == pytest.approx([n / 5 for n in range(10)])
    # and each picture is the one from that time
    assert [frame.mean() for _, frame in frames] == pytest.approx([n * 6 * 4 for n in range(10)], abs=2)


def test_asking_for_more_than_the_file_has_gives_every_frame(clip):
    assert len(list(iter_video_file(clip, fps=100))) == 60


def test_duration(clip):
    assert video_duration_s(clip) == pytest.approx(2.0)


def test_missing_file_is_an_error(tmp_path):
    with pytest.raises(OSError, match="cannot open"):
        next(iter_video_file(tmp_path / "nothing.mp4", fps=5))


def test_tells_files_from_cameras(clip):
    assert is_file_source(str(clip))
    assert not any(is_file_source(source) for source in ("0", "picam", "rtsp://camera/stream"))


# live cameras ----------------------------------------------------------------

class FakeCamera:
    """Numbers its pictures, and can be unplugged. Only one can be open at a time, like a real one."""

    def __init__(self):
        self.every_s = 0.005
        self.count = 0
        self.plugged_in = True
        self.when_unplugged = lambda: None  # what a read does then
        self.is_open = False
        self.opened = 0

    def open(self, *args):
        self.opened += 1
        if not self.plugged_in:
            raise OSError("no such camera")
        assert not self.is_open, "opened again without closing it first"
        self.is_open = True
        return self

    def read(self):
        time.sleep(self.every_s)
        if not self.plugged_in:
            return self.when_unplugged()
        self.count += 1
        return picture(self.count % 256)

    def close(self):
        self.is_open = False


@pytest.fixture
def camera(monkeypatch):
    camera = FakeCamera()
    monkeypatch.setattr(video, "_OpenCVCamera", camera.open)
    monkeypatch.setattr(video, "LOST_AFTER_S", 0.2)
    monkeypatch.setattr(video, "RECONNECT_AFTER_S", 0.05)
    return camera


def watch(frames, want_picture, seconds=10):
    """Goes on until there is a picture, or until the camera is reported lost."""
    end = time.monotonic() + seconds
    for _, frame in frames:
        if (frame is not None) == want_picture:
            return frame
        assert time.monotonic() < end, "took too long"


def raise_error():
    raise RuntimeError("the driver is upset")


@pytest.mark.parametrize("when_unplugged", [lambda: None, raise_error], ids=["no picture", "error"])
def test_unplugging_is_reported_and_replugging_recovers(camera, when_unplugged):
    camera.when_unplugged = when_unplugged
    frames = iter_live("0", fps=50)
    for _ in range(3):  # more than once, without a restart
        watch(frames, want_picture=True)
        camera.plugged_in = False
        watch(frames, want_picture=False)
        camera.plugged_in = True
    seen = camera.count
    assert watch(frames, want_picture=True)[0, 0, 0] >= seen % 256  # a new picture, not the last one again
    frames.close()
    assert not camera.is_open


def test_lost_camera_is_reported_once_a_second(camera):
    camera.plugged_in = False
    times = [t for t, frame in itertools.islice(iter_live("0", fps=50), 3) if frame is None]
    assert len(times) == 3
    assert times[2] - times[0] == pytest.approx(2.0, abs=0.2)


def test_short_hiccup_is_not_a_lost_camera(camera, monkeypatch):
    monkeypatch.setattr(video, "LOST_AFTER_S", 3.0)
    frames = iter_live("0", fps=50)
    watch(frames, want_picture=True)
    camera.plugged_in = False
    threading.Timer(1.5, lambda: setattr(camera, "plugged_in", True)).start()
    assert all(frame is not None for _, frame in itertools.islice(frames, 20))
    assert camera.opened == 1
    frames.close()


def test_camera_that_is_plugged_in_later_is_found(camera):
    camera.plugged_in = False
    frames = iter_live("0", fps=50)
    watch(frames, want_picture=False)
    camera.plugged_in = True
    watch(frames, want_picture=True)
    frames.close()


def test_a_long_outage_is_logged_once(camera, caplog):
    camera.plugged_in = False
    frames = iter_live("0", fps=50)
    watch(frames, want_picture=False)
    while camera.opened < 6:
        time.sleep(0.01)
    frames.close()
    assert len(caplog.records) == 1


def test_it_waits_between_tries(camera, monkeypatch):
    monkeypatch.setattr(video, "RECONNECT_AFTER_S", 0.2)
    camera.plugged_in = False
    frames = iter_live("0", fps=50)
    next(frames)  # the first report comes after a second
    frames.close()
    assert 3 <= camera.opened <= 7


def test_error_while_closing_does_not_stop_the_recovery(camera):
    def close():
        camera.is_open = False
        raise RuntimeError("already gone")

    camera.close = close
    frames = iter_live("0", fps=50)
    watch(frames, want_picture=True)
    camera.plugged_in = False
    watch(frames, want_picture=False)
    camera.plugged_in = True
    watch(frames, want_picture=True)
    frames.close()


def test_a_driver_that_hangs_is_an_error_so_the_program_can_restart(camera, monkeypatch):
    monkeypatch.setattr(video, "STUCK_AFTER_S", 1.5)
    let_go = threading.Event()
    camera.when_unplugged = lambda: let_go.wait(20) and None
    frames = iter_live("0", fps=50)
    watch(frames, want_picture=True)
    camera.plugged_in = False
    watch(frames, want_picture=False)  # first it is just lost
    with pytest.raises(CameraStuckError):
        watch(frames, want_picture=True)
    let_go.set()


def test_slow_model_gets_the_newest_picture_not_the_next_one(camera):
    frames = iter_live("0", fps=50)
    for _ in range(4):
        _, frame = next(frames)
        assert camera.count - int(frame[0, 0, 0]) <= 3
        time.sleep(0.15)  # the model is busy, and about 30 pictures go by
    assert camera.count > 60
    frames.close()


def test_slow_camera_gives_no_picture_twice(camera):
    camera.every_s = 0.05
    seen = [int(frame[0, 0, 0]) for _, frame in itertools.islice(iter_live("0", fps=100), 6)]
    assert len(set(seen)) == 6 and seen == sorted(seen)


def test_live_rate_is_limited(camera):
    times = [t for t, _ in itertools.islice(iter_live("0", fps=20), 6)]
    assert times[-1] - times[0] == pytest.approx(5 / 20, abs=0.08)


def test_stopping_closes_the_camera_and_ends_the_thread(camera):
    before = set(threading.enumerate())
    frames = iter_live("0", fps=50)
    next(frames)
    [reader] = set(threading.enumerate()) - before
    frames.close()
    assert not reader.is_alive()
    assert not camera.is_open


@pytest.mark.parametrize("source, opened", [
    ("0", ("opencv", 0)), ("rtsp://camera/stream", ("opencv", "rtsp://camera/stream")), ("picam", ("picamera",))])
def test_each_kind_of_source_opens_the_right_way(monkeypatch, source, opened):
    asked = []

    def opener(kind):
        return lambda *args: (asked.append((kind, *args)), FakeCamera().open())[1]

    monkeypatch.setattr(video, "_OpenCVCamera", opener("opencv"))
    monkeypatch.setattr(video, "_PiCamera", opener("picamera"))
    frames = iter_live(source, fps=50)
    next(frames)
    frames.close()
    assert asked == [opened]


def test_password_in_the_address_is_not_logged(monkeypatch, caplog, capfd):
    with pytest.raises(OSError) as e:
        video._OpenCVCamera("http://user:secret@127.0.0.1:9/stream")
    out = capfd.readouterr()  # also what OpenCV itself prints
    assert "secret" not in f"{e.value}{caplog.text}{out.out}{out.err}"


# the Pi camera, on a stand-in for its library --------------------------------

class FakePicamera2:
    """Follows picamera2 0.3.39: closing hangs if a read that timed out is still waiting."""

    in_use = False
    fail_to_start = False
    cable_loose = False

    def __init__(self):
        if FakePicamera2.in_use:
            raise RuntimeError("Camera __init__ sequence did not complete.")
        FakePicamera2.in_use = True
        self.jobs = 0

    def create_video_configuration(self, main):
        return main

    def configure(self, config):
        assert config == {"size": (1280, 720), "format": "RGB888"}

    def start(self):
        if FakePicamera2.fail_to_start:
            raise RuntimeError("failed to start")

    def capture_array(self, wait):
        time.sleep(0.005)
        if FakePicamera2.cable_loose:
            if wait is None:
                time.sleep(60)  # it would wait for ever
            self.jobs += 1
            raise TimeoutError
        return picture(9)

    def cancel_all_and_flush(self):
        self.jobs = 0

    def close(self):
        assert self.jobs == 0, "this would hang"
        FakePicamera2.in_use = False


@pytest.fixture
def picamera(monkeypatch):
    for name in ("in_use", "fail_to_start", "cable_loose"):
        monkeypatch.setattr(FakePicamera2, name, False)
    monkeypatch.setitem(sys.modules, "picamera2", SimpleNamespace(Picamera2=FakePicamera2))
    monkeypatch.setattr(video, "LOST_AFTER_S", 0.2)
    monkeypatch.setattr(video, "RECONNECT_AFTER_S", 0.05)
    return FakePicamera2


@pytest.mark.parametrize("problem", ["cable_loose", "fail_to_start"])
def test_pi_camera_recovers(picamera, problem):
    if problem == "fail_to_start":
        picamera.fail_to_start = True
    frames = iter_live("picam", fps=50)
    if problem == "cable_loose":
        watch(frames, want_picture=True)
        picamera.cable_loose = True
    watch(frames, want_picture=False)
    setattr(picamera, problem, False)
    watch(frames, want_picture=True)
    frames.close()
    assert not picamera.in_use


# a real network stream -------------------------------------------------------

class Stream:
    """A small network camera (MJPEG over HTTP) that can be switched off, or freeze."""

    def __init__(self):
        self.port = 0
        self.frozen = False
        self.on = False

    def start(self):
        stream = self
        ok, jpeg = cv2.imencode(".jpg", picture(200))
        assert ok

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                hangs = False  # once frozen, this connection never comes back. Only a new one works
                try:
                    while stream.on:
                        hangs = hangs or stream.frozen
                        if not hangs:
                            self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n"
                                             % len(jpeg) + jpeg.tobytes() + b"\r\n")
                        time.sleep(0.02)
                except OSError:
                    pass

            def log_message(self, *args):
                pass

        self.on = True
        self.server = ThreadingHTTPServer(("127.0.0.1", self.port), Handler)
        self.server.daemon_threads = True
        self.port = self.server.server_port
        threading.Thread(target=self.server.serve_forever, args=(0.02,), daemon=True).start()

    def stop(self):
        self.on = False
        self.server.shutdown()
        self.server.server_close()


@pytest.mark.parametrize("trouble", ["switched off", "frozen"])
def test_real_network_stream_is_lost_and_comes_back(monkeypatch, trouble):
    for name in ("no_proxy", "NO_PROXY"):
        monkeypatch.setenv(name, "127.0.0.1")
    monkeypatch.setattr(video, "LOST_AFTER_S", 0.5)
    monkeypatch.setattr(video, "RECONNECT_AFTER_S", 0.2)
    monkeypatch.setattr(video, "READ_TIMEOUT_S", 1.0)
    stream = Stream()
    stream.start()
    frames = iter_live(f"http://127.0.0.1:{stream.port}/stream", fps=20)
    try:
        assert watch(frames, want_picture=True, seconds=20).mean() == pytest.approx(200, abs=3)
        if trouble == "frozen":
            stream.frozen = True
        else:
            stream.stop()
        watch(frames, want_picture=False, seconds=20)
        if trouble == "frozen":
            stream.frozen = False
        else:
            stream.start()
        watch(frames, want_picture=True, seconds=20)
    finally:
        frames.close()
        stream.stop()
