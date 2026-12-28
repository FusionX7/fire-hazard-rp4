"""Each scripted case must leave the same files that the real detector would."""

import os
import signal
import subprocess
import sys
from dataclasses import dataclass

import cv2
import numpy as np
import pytest

from fire_hazard_cnn import fake_detector
from fire_hazard_cnn.contract import SharedFiles
from fire_hazard_cnn.fake_detector import CASES, FakeDetector, another_detector_runs


@dataclass
class Moment:
    """What another program would see at one second."""

    state: object
    fresh: bool
    latest: bytes
    alarm_ids: list


class Player:
    """Plays a case on a pretend clock and looks at the files every second."""

    def __init__(self, folder):
        self.now = 1000.0
        self.moments = []
        self.shared = SharedFiles(folder / "data", folder / "live", clock=self.clock, monotonic=lambda: self.now)
        self.detector = FakeDetector(self.shared, clock=self.clock, monotonic=lambda: self.now,
                                     sleep=self.sleep, say=lambda text: None)

    def clock(self):
        return 1_800_000_000.0 + self.now

    def sleep(self, seconds):
        state = self.shared.read_state()
        self.moments.append(Moment(state, self.shared.is_fresh(state), self.shared.read_latest(),
                                   self.shared.list_alarm_ids()))
        self.now += seconds

    def play(self, name):
        self.detector.play(CASES[name])
        return self.moments


@pytest.fixture
def player(tmp_path):
    return Player(tmp_path)


def test_alarm_goes_on_once_then_clears(player):
    seen = player.play("alarm")

    assert [m.state.alarm_on for m in seen] == [False] * 5 + [True] * 20 + [False] * 5
    assert {m.state.alarm_id for m in seen if m.state.alarm_on} == set(player.shared.list_alarm_ids())
    assert len(player.shared.list_alarm_ids()) == 1
    assert all(m.state.camera_ok and m.fresh for m in seen)


def test_alarm_file_exists_as_soon_as_the_state_names_it(player, monkeypatch):
    write_state = player.shared.write_state

    def check_then_write(state):
        if state.alarm_id:
            assert player.shared.read_alarm(state.alarm_id).snapshot
        write_state(state)

    monkeypatch.setattr(player.shared, "write_state", check_then_write)
    player.play("alarm")


def test_alarm_file_matches_the_state_and_is_marked_as_a_test(player):
    first = next(m.state for m in player.play("alarm") if m.state.alarm_on)
    alarm = player.shared.read_alarm(first.alarm_id)

    assert (alarm.kind, alarm.started_at) == ("fire", first.alarm_started_at)
    assert "TEST" in alarm.camera


def test_long_fire_is_one_alarm_that_outlasts_two_updates(player):
    seen = [m.state for m in player.play("long-fire") if m.state.alarm_on]

    assert len(seen) == 150  # updates go out every 60 s, so this gives two
    assert len({s.alarm_id for s in seen}) == 1
    assert len({s.alarm_started_at for s in seen}) == 1
    assert (seen[0].kinds, seen[-1].kinds) == (("smoke",), ("fire", "smoke"))
    assert not player.moments[-1].state.alarm_on


def test_lost_camera_freezes_the_picture_but_not_the_state(player):
    seen = player.play("camera-lost")
    lost = [m for m in seen if not m.state.camera_ok]

    assert [m.state.camera_ok for m in seen] == [True] * 5 + [False] * 20 + [True] * 5
    assert len({m.latest for m in lost}) == 1
    assert all(m.fresh for m in lost)  # the detector itself still works
    assert seen[-1].latest != lost[-1].latest
    assert player.shared.list_alarm_ids() == []


def test_hot_case_goes_over_the_limit_and_back(player):
    temps = [m.state.cpu_temp_c for m in player.play("hot")]
    assert temps == [55.0] * 5 + [84.0] * 20 + [55.0] * 5


def test_two_cases_in_a_row_give_two_alarms(player):
    player.play("alarm")
    player.play("alarm")

    assert len(player.shared.list_alarm_ids()) == 2


def test_photo_has_the_box_and_is_a_real_jpeg(player):
    player.play("alarm")
    [alarm_id] = player.shared.list_alarm_ids()
    photo = cv2.imread(str(player.shared.snapshot_path(alarm_id)))
    left, top, right, _ = fake_detector.BOXES["fire"]

    assert photo.shape == (360, 640, 3)
    assert np.all(photo[top, left + 10:right - 10] > 200)  # the white top edge of the box


def test_killed_really_dies_and_leaves_the_alarm_on(tmp_path):
    code = (
        "import sys, time\n"
        "from fire_hazard_cnn import fake_detector as f\n"
        "f.TICK_S = 0.01\n"
        f"sys.argv = ['x', 'killed', '--data-dir', {str(tmp_path / 'data')!r}, '--live-dir', {str(tmp_path / 'live')!r}]\n"
        "f.main()\n"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60, check=False)
    assert done.returncode == -signal.SIGKILL, done.stderr

    shared = SharedFiles(tmp_path / "data", tmp_path / "live")
    state = shared.read_state()
    assert state.alarm_on
    assert shared.list_alarm_ids() == [state.alarm_id]

    later = SharedFiles(tmp_path / "data", tmp_path / "live", monotonic=lambda: state.updated_mono + 11)
    assert not later.is_fresh(later.read_state())
    assert not [p for p in os.listdir(tmp_path / "live") if p.endswith(".tmp")]


def test_refuses_to_run_beside_another_detector(player):
    assert not another_detector_runs(player.shared, sleep=lambda s: None)  # nothing there yet
    player.play("alarm")

    def other_one_writes(seconds):
        player.now += seconds
        player.shared.write_state(player.moments[-1].state)

    assert another_detector_runs(player.shared, sleep=other_one_writes)
    assert not another_detector_runs(player.shared, sleep=lambda s: None)  # only left from our last run
