"""One fire must be one alarm: on once, on for as long as it burns, and off after it."""

import random

import pytest

from fire_hazard_cnn.alarm import Detection
from fire_hazard_cnn.contract import SharedFiles
from fire_hazard_cnn.state import AlarmTracker

FPS = 5
FIRE = Detection("fire", 0.9, (0.1, 0.1, 0.4, 0.4))
SMOKE = Detection("smoke", 0.5, (0.2, 0.2, 0.6, 0.6))
WEAK_FIRE = Detection("fire", 0.29, (0.1, 0.1, 0.4, 0.4))


class Scene:
    """Shows frames to the tracker, 5 a second, and writes down what it says after each one."""

    def __init__(self):
        self.t = 100.0
        self.alarms = []
        self.tracker = AlarmTracker("Kitchen", {"fire": 0.30, "smoke": 0.30}, clock=lambda: 1_800_000_000 + self.t)

    @property
    def state(self):
        return self.tracker.state(camera_ok=True, cpu_temp_c=50.0)

    def show(self, *detections, seconds=None, frames=None):
        """Returns whether the alarm was on, after each frame."""
        return self.show_frames([detections] * (frames or round(seconds * FPS)))

    def show_frames(self, frames):
        on = []
        for detections in frames:
            alarm = self.tracker.update(self.t, detections)
            if alarm:
                self.alarms.append(alarm)
            self.t += 1 / FPS
            on.append(self.state.alarm_on)
        return on


@pytest.fixture
def scene():
    return Scene()


# the three rules of this task ------------------------------------------------

def test_turns_on_once_and_stays_on_during_the_fire(scene):
    assert not any(scene.show(seconds=60))
    on = scene.show(FIRE, seconds=600)
    assert on.index(True) == 5  # at the sixth frame, so after about a second
    assert all(on[5:])
    assert len(scene.alarms) == 1
    assert scene.state.alarm_id == scene.alarms[0].id


def test_clears_after_30_seconds_without_detections(scene):
    scene.show(FIRE, seconds=10)
    on = scene.show(seconds=40)
    # The last frames with fire still count for a moment, so it is 30 s from the last good sighting.
    assert on.index(False) / FPS == pytest.approx(30, abs=1.5)
    assert not any(on[on.index(False):])
    assert (scene.state.alarm_id, scene.state.kinds, scene.state.alarm_started_at) == (None, (), None)


def test_a_fire_that_comes_back_before_30_seconds_is_the_same_alarm(scene):
    scene.show(FIRE, seconds=10)
    for _ in range(5):
        assert all(scene.show(seconds=25))
        assert all(scene.show(FIRE, seconds=3))
    assert len(scene.alarms) == 1


def test_a_fire_after_the_all_clear_is_a_new_alarm(scene):
    scene.show(FIRE, seconds=10)
    scene.show(seconds=40)
    scene.show(FIRE, seconds=10)
    assert len({alarm.id for alarm in scene.alarms}) == 2


# weak and wrong detections ---------------------------------------------------

def test_too_few_frames_start_nothing(scene):
    scene.show(FIRE, frames=5)
    scene.show(seconds=60)
    scene.show_frames([[FIRE], []] * 100)  # every other frame is 5 of 10
    assert scene.alarms == []


def test_a_flame_missed_in_most_frames_keeps_the_alarm_on(scene):
    scene.show(FIRE, seconds=5)
    assert all(scene.show_frames([[FIRE], [], []] * 300))


def test_a_wrong_box_now_and_then_does_not_keep_the_alarm_on(scene):
    scene.show(FIRE, seconds=5)
    scene.show_frames(([[FIRE]] + [[]] * 9) * 20)  # one frame in ten, for 40 seconds
    assert not scene.state.alarm_on


def test_scattered_wrong_boxes_start_nothing_in_a_day(scene):
    chance = random.Random(1)
    scene.show_frames([[FIRE] if chance.random() < 0.02 else [] for _ in range(24 * 3600 * FPS)])
    assert scene.alarms == []


def test_boxes_below_the_threshold_do_not_count(scene):
    scene.show(WEAK_FIRE, seconds=60)
    assert scene.alarms == []
    scene.show(FIRE, seconds=5)
    scene.show(WEAK_FIRE, seconds=40)
    assert not scene.state.alarm_on


@pytest.mark.parametrize("kind", ["fire", "smoke"])
def test_the_given_threshold_is_the_one_used(kind):
    box = Detection(kind, 0.31, (0.1, 0.1, 0.4, 0.4))
    for lowest, alarms in ((0.30, 1), (0.32, 0)):
        scene = Scene()
        scene.tracker = AlarmTracker("Kitchen", {"fire": 0.99, "smoke": 0.99, kind: lowest})
        scene.show(box, seconds=5)
        assert len(scene.alarms) == alarms


# fire and smoke --------------------------------------------------------------

def test_smoke_that_turns_into_fire_is_one_alarm(scene):
    scene.show(SMOKE, seconds=20)
    assert scene.state.kinds == ("smoke",)
    scene.show(SMOKE, FIRE, seconds=20)
    assert scene.state.kinds == ("fire", "smoke")
    scene.show(FIRE, seconds=40)
    assert scene.state.kinds == ("fire",)
    assert [alarm.kind for alarm in scene.alarms] == ["smoke"]
    scene.show(seconds=40)
    assert not scene.state.alarm_on


def test_a_few_wrong_fire_boxes_do_not_turn_smoke_into_fire(scene):
    """That would tell everyone FIRE, so it needs as much proof as a new alarm."""
    scene.show(SMOKE, seconds=5)
    scene.show_frames([[SMOKE, FIRE], [SMOKE], [SMOKE]] * 50)
    assert scene.state.kinds == ("smoke",)


def test_fire_is_named_first_when_both_start_at_once(scene):
    scene.show(SMOKE, FIRE, seconds=2)
    [alarm] = scene.alarms
    assert (alarm.kind, alarm.confidence) == ("fire", 0.9)
    assert scene.state.kinds == ("fire", "smoke")


# the camera ------------------------------------------------------------------

def test_time_without_a_camera_does_not_end_the_alarm(scene):
    scene.show(FIRE, seconds=5)
    scene.show(seconds=20)
    scene.t += 3600  # an hour without frames
    on = scene.show(seconds=20)
    assert on.index(False) / FPS == pytest.approx(10, abs=1.5)  # 20 seconds were already watched


def test_hits_from_before_and_after_an_outage_are_not_added_up(scene):
    scene.show(FIRE, frames=5)
    scene.t += 60
    scene.show(FIRE, frames=5)
    assert scene.alarms == []
    scene.show(FIRE, frames=1)
    assert len(scene.alarms) == 1


def test_a_slow_camera_still_clears(scene):
    scene.show(FIRE, seconds=5)
    for _ in range(40):  # one frame a second, as when the Pi is hot
        scene.tracker.update(scene.t, [])
        scene.t += 1
    assert not scene.state.alarm_on


def test_a_very_slow_pi_still_raises_the_alarm(scene):
    for _ in range(6):
        scene.tracker.update(scene.t, [FIRE])
        scene.t += 4
    assert scene.state.alarm_on


# what the other programs get -------------------------------------------------

def test_alarm_and_state_agree_and_fit_the_shared_files(scene, tmp_path):
    shared = SharedFiles(tmp_path / "data", tmp_path / "live")
    scene.show(seconds=3)
    scene.show(FIRE, seconds=3)
    [alarm] = scene.alarms
    shared.write_alarm(alarm, b"jpeg")
    shared.write_state(scene.tracker.state(camera_ok=False, cpu_temp_c=None))

    state = shared.read_state()
    assert (state.alarm_id, state.kinds, state.camera_ok, state.cpu_temp_c) == (alarm.id, ("fire",), False, None)
    assert state.alarm_started_at == alarm.started_at == pytest.approx(1_800_000_104)
    assert shared.read_alarm(alarm.id).camera == "Kitchen"
