"""The whole detector: pictures go in, and the right shared files come out."""

import importlib.util
import re
import signal
import subprocess
import sys
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from fire_hazard_cnn import detector as module
from fire_hazard_cnn.alarm import Detection
from fire_hazard_cnn.contract import SharedFiles
from fire_hazard_cnn.detector import Detector, Model, ModelError, draw, in_real_time, to_jpeg
from fire_hazard_cnn.settings import PROJECT_DIR, load_settings
from fire_hazard_cnn.state import AlarmTracker

FPS = 5
DARK = np.full((360, 640, 3), 40, np.uint8)
BURNING = np.full((360, 640, 3), 200, np.uint8)
BOX = (0.25, 0.25, 0.5, 0.75)


def find(frame):
    """Stands in for the model: a bright picture is a fire."""
    return [Detection("fire", 0.9, BOX)] if frame.mean() > 100 else []


class World:
    def __init__(self, folder):
        self.now = 1000.0
        self.temp = 55.0
        self.shared = SharedFiles(folder / "data", folder / "live", clock=self.clock, monotonic=lambda: self.now)
        self.detector = Detector(self.shared, find, AlarmTracker("Kitchen", {"fire": 0.3, "smoke": 0.3}, self.clock),
                                 lambda: self.temp, monotonic=lambda: self.now)

    def clock(self):
        return 1_800_000_000.0 + self.now

    def show(self, frame, seconds):
        states = []
        for _ in range(round(seconds * FPS)):
            self.detector.step(self.now, frame)
            states.append(self.shared.read_state())
            self.now += 1 / FPS
        return states


@pytest.fixture
def world(tmp_path):
    return World(tmp_path)


# the files -------------------------------------------------------------------

def test_a_fire_from_start_to_end(world):
    assert not any(state.alarm_on for state in world.show(DARK, 5.4))  # so the alarm falls between two reports
    burning = world.show(BURNING, 20)
    over = world.show(DARK, 40)

    assert [state.alarm_on for state in burning].index(True) == 5  # in the very frame that starts it
    assert all(state.alarm_on for state in burning[5:])
    assert not over[-1].alarm_on
    [alarm_id] = world.shared.list_alarm_ids()
    assert burning[-1].alarm_id == alarm_id
    alarm = world.shared.read_alarm(alarm_id)
    assert (alarm.camera, alarm.kind, alarm.confidence) == ("Kitchen", "fire", 0.9)
    assert burning[-1].cpu_temp_c == 55.0


def test_the_alarm_photo_has_the_box_and_latest_does_not(world):
    world.show(BURNING, 3)
    [alarm_id] = world.shared.list_alarm_ids()
    photo = cv2.imread(str(world.shared.snapshot_path(alarm_id))).astype(int)
    latest = cv2.imdecode(np.frombuffer(world.shared.read_latest(), np.uint8), cv2.IMREAD_COLOR).astype(int)

    edge = (slice(120, 240), 160)  # the left side of the box
    assert np.abs(photo[edge] - 200).max() > 80
    assert np.abs(latest - 200).max() < 10
    assert (BURNING == 200).all()  # the picture itself wasn't drawn on


def test_alarm_file_is_there_before_the_state_names_it(world, monkeypatch):
    write_state = world.shared.write_state

    def check(state):
        if state.alarm_id:
            assert world.shared.read_alarm(state.alarm_id).snapshot
        write_state(state)

    monkeypatch.setattr(world.shared, "write_state", check)
    world.show(BURNING, 3)
    assert world.shared.read_state().alarm_on


def test_files_are_written_once_a_second_when_nothing_happens(world, monkeypatch):
    counts = {"write_state": 0, "write_latest": 0}

    def count(name, write):
        def counted(value):
            counts[name] += 1
            write(value)
        return counted

    for name in counts:
        monkeypatch.setattr(world.shared, name, count(name, getattr(world.shared, name)))
    world.show(DARK, 60)
    assert counts == {"write_state": pytest.approx(60, abs=1), "write_latest": pytest.approx(60, abs=1)}


def test_state_stays_fresh_all_the_time(world):
    for _ in range(100):
        world.show(DARK, 0.2)
        assert world.shared.is_fresh(world.shared.read_state(), max_age_s=1.2)


def test_lost_camera_is_reported_and_keeps_the_alarm(world):
    world.show(BURNING, 3)
    latest = world.shared.read_latest()
    for _ in range(100):  # iter_live gives None once a second
        world.detector.step(world.now, None)
        world.now += 1
    state = world.shared.read_state()
    assert world.shared.is_fresh(state, max_age_s=2)
    assert (state.camera_ok, state.alarm_on) == (False, True)
    assert world.shared.read_latest() == latest

    assert world.show(DARK, 1)[0].camera_ok  # at once, not after a second
    assert not world.show(DARK, 40)[-1].alarm_on


def test_a_mac_without_a_temperature(world, monkeypatch, tmp_path):
    world.temp = None
    assert world.show(DARK, 1)[-1].cpu_temp_c is None
    monkeypatch.setattr(module, "TEMPERATURE_FILE", tmp_path / "temp")
    assert module.cpu_temperature() is None
    (tmp_path / "temp").write_text("61234\n")
    assert module.cpu_temperature() == 61.234


# when things break -----------------------------------------------------------

def full(*args):
    raise OSError("No space left on device")


def test_full_disk_does_not_hide_the_alarm(world, monkeypatch, caplog):
    monkeypatch.setattr(world.shared, "write_alarm", full)
    states = world.show(BURNING, 3)
    assert states[-1].alarm_on  # the notifier sends it from this, without its photo
    assert "couldn't save an alarm" in caplog.text


def test_failing_to_write_the_picture_or_state_does_not_stop_the_watching(world, monkeypatch):
    monkeypatch.setattr(world.shared, "write_latest", full)
    monkeypatch.setattr(world.shared, "write_state", full)
    world.show(BURNING, 3)
    assert len(world.shared.list_alarm_ids()) == 1


def test_a_model_that_fails_stops_the_program_instead_of_going_blind(world):
    def broken(frame):
        raise ValueError("bad model")

    world.detector._find = broken
    with pytest.raises(ValueError, match="bad model"):
        world.show(DARK, 1)
    assert world.shared.read_state() is None


# drawing ---------------------------------------------------------------------

@pytest.mark.parametrize("shape", [(48, 64), (720, 1280), (2160, 3840)])
def test_drawing_works_at_any_size_and_at_the_edges(shape):
    frame = np.zeros((*shape, 3), np.uint8)
    image = draw(frame, [Detection("fire", 1.0, (0, 0, 1, 1)), Detection("smoke", 0.3, (0.9, 0.0, 1.0, 0.01))])
    assert image.shape == frame.shape
    assert not frame.any()
    assert to_jpeg(image)[:2] == b"\xff\xd8"


def test_label_of_a_box_at_the_top_is_inside_the_picture():
    image = draw(np.zeros((720, 1280, 3), np.uint8), [Detection("fire", 0.9, (0.25, 0.0, 0.75, 0.5))])
    assert image[6:24, 330:450].any()  # below the edge of the box, where its name should be


# the model -------------------------------------------------------------------

def fake_ultralytics(monkeypatch, names, boxes=()):
    """Stands in for the Ultralytics package."""
    asked = []

    def as_tensor(values):
        return SimpleNamespace(cpu=lambda: SimpleNamespace(numpy=lambda: np.array(values)))

    class Boxes(SimpleNamespace):
        def __len__(self):
            return len(boxes)

    class YOLO:
        def __init__(self, path, task):
            assert task == "detect"
            self.names = names

        def predict(self, frame, conf, verbose):
            asked.append(conf)
            found = Boxes(xyxyn=as_tensor([BOX for _ in boxes]), conf=as_tensor([c for _, c in boxes]),
                          cls=as_tensor([float(n) for n, _ in boxes]))
            return [SimpleNamespace(boxes=found, names=names)]

    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(YOLO=YOLO))
    return asked


def test_each_kind_has_its_own_threshold(monkeypatch, tmp_path):
    path = tmp_path / "model.tflite"
    path.touch()
    asked = fake_ultralytics(monkeypatch, {0: "smoke", 1: "fire"}, [(0, 0.35), (0, 0.45), (1, 0.27), (1, 0.2)])
    model = Model(path, {"fire": 0.25, "smoke": 0.4})
    assert [(d.cls_name, d.conf) for d in model(DARK)] == [("smoke", 0.45), ("fire", 0.27)]
    assert set(asked) == {0.25}


def test_wrong_or_missing_model_is_explained(monkeypatch, tmp_path):
    with pytest.raises(ModelError, match="no model at"):
        Model(tmp_path / "nothing.tflite", {"fire": 0.3, "smoke": 0.3})
    path = tmp_path / "yolo26n.tflite"
    path.touch()
    fake_ultralytics(monkeypatch, {0: "person", 1: "fire"})
    with pytest.raises(ModelError, match="can't find smoke"):
        Model(path, {"fire": 0.3, "smoke": 0.3})


DFIRE = PROJECT_DIR / "data/d-fire/data/test"
has_model = load_settings().model_path.exists() and DFIRE.exists() and importlib.util.find_spec("ai_edge_litert")


@pytest.mark.skipif(not has_model, reason="needs the trained model, the D-Fire pictures and ai-edge-litert")
def test_the_real_model_on_real_pictures():
    model = Model(load_settings().model_path, {"fire": 0.3, "smoke": 0.3})

    def kinds(name):
        return {d.cls_name for d in model(cv2.imread(str(DFIRE / "images" / f"{name}.jpg")))}

    assert kinds("AoF07722") == {"fire", "smoke"}
    assert kinds("AoF07776") == {"fire"}
    assert kinds("AoF07830") == {"smoke"}
    assert kinds("AoF06723") == set()


# the whole program -----------------------------------------------------------

def test_video_is_played_at_its_own_speed():
    times = []
    for _ in in_real_time((n / 10, DARK) for n in range(20, 26)):  # also if it doesn't start at 0
        times.append(time.monotonic())
    assert times[-1] - times[0] == pytest.approx(0.5, abs=0.1)


@pytest.fixture
def clip(tmp_path):
    """Two dark seconds, then three of fire."""
    path = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (640, 360))
    for number in range(50):
        writer.write(DARK if number < 20 else BURNING)
    writer.release()
    return path


PROGRAM = """
import sys
from pathlib import Path
from fire_hazard_cnn import detector as d
from fire_hazard_cnn.alarm import Detection
d.FAKE_DATA_DIR, d.FAKE_LIVE_DIR = Path({folder!r}) / "data", Path({folder!r}) / "live"
d.Model = lambda path, confidence: (
    lambda frame: [Detection("fire", 0.9, (0.2, 0.2, 0.5, 0.5))] if frame.mean() > 100 else [])
sys.argv = ["detector", "--source", {source!r}]
d.main()
"""


def start(folder, source):
    return subprocess.Popen([sys.executable, "-c", PROGRAM.format(folder=str(folder), source=str(source))],
                            stderr=subprocess.PIPE, text=True)


def test_the_program_on_a_video(tmp_path, clip):
    began = time.monotonic()
    program = start(tmp_path, clip)
    _, err = program.communicate(timeout=60)

    assert program.returncode == 0, err
    assert time.monotonic() - began > 4.5  # in real time
    assert 4.5 < float(re.search(r"([0-9.]+) frames a second", err)[1]) < 5.5, err
    shared = SharedFiles(tmp_path / "data", tmp_path / "live")
    [alarm_id] = shared.list_alarm_ids()
    assert shared.read_alarm(alarm_id).camera == "TEST video"
    assert shared.snapshot_path(alarm_id).exists()
    assert shared.read_state().alarm_id == alarm_id
    assert shared.read_latest()


def test_stopping_the_service_is_a_clean_exit(tmp_path, clip):
    program = start(tmp_path, clip)
    state = tmp_path / "live/state.json"
    while not state.exists():
        assert program.poll() is None
        time.sleep(0.05)
    program.send_signal(signal.SIGTERM)
    assert program.wait(10) == 0
    assert "Traceback" not in program.stderr.read()


def test_two_detectors_can_not_run_together(tmp_path, clip):
    first = start(tmp_path, clip)
    while not (tmp_path / "live/state.json").exists():
        time.sleep(0.05)
    second = start(tmp_path, clip)
    _, err = second.communicate(timeout=30)
    first.kill()
    assert second.returncode == 1
    assert "Another detector" in err
