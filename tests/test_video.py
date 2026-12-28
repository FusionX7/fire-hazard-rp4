"""Frames must come at the right times, and a live camera must never show the past."""

import itertools
import threading
import time

import cv2
import numpy as np
import pytest

from fire_hazard_cnn import video
from fire_hazard_cnn.video import is_file_source, iter_live, iter_video_file, video_duration_s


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

@pytest.fixture
def camera(monkeypatch):
    """A camera that numbers its pictures. ``every_s`` is the time between them."""
    class Camera:
        every_s = 0.005
        count = 0

        def open(self):
            return self.read

        def read(self):
            time.sleep(self.every_s)
            self.count += 1
            return picture(self.count % 256)

    camera = Camera()
    monkeypatch.setattr(video, "_opencv_open", lambda source: camera.open)
    return camera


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


def test_reader_tries_again_when_the_camera_is_not_there_yet():
    tries = []

    def open_camera():
        tries.append(1)
        if len(tries) < 3:
            raise OSError("no camera")
        return lambda: (time.sleep(0.005), picture(7))[1]

    reader = video._LatestFrameReader(open_camera, reconnect_delay_s=0.01)
    end = time.monotonic() + 5
    while reader.latest()[1] is None and time.monotonic() < end:
        time.sleep(0.01)
    reader.stop()
    assert len(tries) == 3
    assert reader.latest()[1][0, 0, 0] == 7


def test_stopping_ends_the_background_thread(camera):
    before = set(threading.enumerate())
    frames = iter_live("0", fps=50)
    next(frames)
    [reader] = set(threading.enumerate()) - before
    frames.close()
    reader.join(5)
    assert not reader.is_alive()


@pytest.mark.parametrize("source, opened", [
    ("0", ("opencv", 0)), ("rtsp://camera/stream", ("opencv", "rtsp://camera/stream")), ("picam", ("picamera", None))])
def test_each_kind_of_source_opens_the_right_way(monkeypatch, source, opened):
    asked = []

    def opener(kind):
        def make(what=None):
            asked.append((kind, what))
            return lambda: lambda: (time.sleep(0.005), picture(1))[1]
        return make

    monkeypatch.setattr(video, "_opencv_open", opener("opencv"))
    monkeypatch.setattr(video, "_picamera_open", opener("picamera"))
    frames = iter_live(source, fps=50)
    next(frames)
    frames.close()
    assert asked == [opened]
