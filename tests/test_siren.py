"""The siren must sound for every new fire, and stay quiet once someone has silenced this one."""

import subprocess
import sys
import time
from dataclasses import replace

import pytest

from fire_hazard_cnn.contract import DetectorState, SharedFiles
from fire_hazard_cnn.fake_detector import CASES, FakeDetector
from fire_hazard_cnn.gpio import SimulatedOutput
from fire_hazard_cnn.siren import STEP_S, Siren

FINE = DetectorState()


def alarm(number=1, *kinds):
    return DetectorState(alarm_id=f"alarm-{number}", kinds=kinds or ("fire",), alarm_started_at=1.0)


class World:
    """The siren on a pretend clock, with the detector writing its state every second."""

    def __init__(self, folder):
        self.now = 1000.0
        self.state = FINE  # what the detector reports. None when it isn't running
        self.heard = []  # what the output did
        self.shared = SharedFiles(folder / "data", folder / "live", clock=lambda: 1.8e9 + self.now,
                                  monotonic=lambda: self.now)
        self.start()

    def start(self):
        self.output = SimulatedOutput("siren", say=self.heard.append)
        self.siren = Siren(self.shared, self.output, monotonic=lambda: self.now)

    def run(self, seconds):
        """Returns whether it sounded at the end, and checks that the shared file says the same."""
        for step in range(round(seconds / STEP_S)):
            if self.state and step % 4 == 0:
                self.shared.write_state(self.state)
            self.siren.step()
            self.now += STEP_S
        status = self.shared.read_siren()
        assert self.shared.is_fresh(status, max_age_s=1.5)
        assert status.sounding == self.output.is_on
        self.reason = status.reason
        return self.output.is_on

    def switch(self, on):
        self.shared.send_request("siren", on=on, by="Ann")


@pytest.fixture
def world(tmp_path):
    return World(tmp_path)


# the rules of this task ------------------------------------------------------

@pytest.mark.parametrize("kind", ["fire", "smoke"])
def test_sounds_on_an_alarm_and_stops_at_the_all_clear(world, kind):
    assert not world.run(10)
    assert world.reason is None
    world.state = alarm(1, kind)
    assert world.run(1)
    assert world.reason == "alarm"
    assert world.run(600)
    world.state = FINE
    assert not world.run(7)
    assert world.reason is None
    assert len(world.heard) == 2  # on once, off once


def test_silencing_stops_it_at_once_and_for_the_rest_of_this_alarm(world):
    world.state = alarm(1)
    world.run(10.25)  # so not in the same moment as a report
    world.switch(on=False)
    assert not world.run(0.25)
    assert world.reason == "silenced"
    assert not world.run(600)


def test_says_who_silenced_it(world):
    world.state = alarm(1, "smoke")
    world.run(5)
    assert world.shared.read_siren().silenced_by is None
    world.switch(on=False)
    world.run(1)
    world.shared.send_request("siren", on=False, by="Bob")  # too late, it is silent already
    world.run(2)
    assert world.shared.read_siren().silenced_by == "Ann"
    world.state = alarm(1, "fire", "smoke")
    world.run(2)
    assert world.shared.read_siren().silenced_by is None  # it sounds again
    world.shared.send_request("siren", on=False, by="Bob")
    world.run(2)
    assert world.shared.read_siren().silenced_by == "Bob"


def test_the_next_alarm_sounds_again(world):
    world.state = alarm(1)
    world.run(10)
    world.switch(on=False)
    world.run(10)
    world.state = FINE
    world.run(10)
    assert world.reason is None
    world.state = alarm(2)
    assert world.run(1)


@pytest.mark.parametrize("kind", ["fire", "smoke"])
def test_a_new_alarm_right_after_a_silenced_one_sounds(world, kind):
    """The detector restarts and sees the fire again, without an all-clear in between."""
    world.state = alarm(1, kind)
    world.run(10)
    world.switch(on=False)
    world.run(10)
    world.state = alarm(2, kind)
    assert world.run(1)


# when in doubt, it sounds ----------------------------------------------------

def test_fire_after_silenced_smoke_sounds_again_but_only_once(world):
    world.state = alarm(1, "smoke")
    world.run(10)
    world.switch(on=False)
    assert not world.run(10)
    world.state = alarm(1, "fire", "smoke")
    assert world.run(1)
    world.switch(on=False)
    assert not world.run(10)
    for kinds in (("smoke",), ("fire", "smoke"), ("fire",)):  # the fire was already known
        world.state = alarm(1, *kinds)
        assert not world.run(10)


def test_smoke_after_silenced_fire_stays_silent(world):
    world.state = alarm(1, "fire")
    world.run(10)
    world.switch(on=False)
    world.state = alarm(1, "fire", "smoke")
    assert not world.run(10)


def test_goes_on_when_the_detector_dies_and_can_still_be_silenced(world):
    world.state = alarm(1)
    world.run(5)
    world.state = None
    assert world.run(300)
    world.switch(on=False)
    assert not world.run(300)


def test_ends_when_the_detector_is_back_and_sees_nothing(world):
    world.state = alarm(1)
    world.run(5)
    world.state = None
    world.run(60)
    world.state = FINE
    assert world.run(4)
    assert not world.run(3)


def test_a_moment_without_an_alarm_or_a_lost_camera_is_no_all_clear(world):
    world.state = alarm(1)
    world.run(5)
    world.state = FINE
    assert world.run(4)
    world.state = alarm(1)
    assert world.run(4)
    world.state = FINE
    assert world.run(4)  # the two gaps don't add up
    world.state = replace(FINE, camera_ok=False)
    assert world.run(300)
    assert len(world.heard) == 1


def test_stale_alarm_from_before_a_restart_does_not_start_it(world):
    world.shared.write_state(alarm(1))
    world.state = None
    world.now += 60
    assert not world.run(30)


def test_after_a_restart_an_alarm_going_on_sounds_again(world):
    world.state = alarm(1)
    world.run(5)
    world.switch(on=False)
    world.run(5)
    world.start()
    assert world.run(1)


# by hand ---------------------------------------------------------------------

def test_by_hand_it_sounds_until_switched_off(world):
    world.switch(on=True)
    assert world.run(300)
    assert world.reason == "switch"
    world.switch(on=False)
    assert not world.run(1)
    assert world.reason is None


def test_switching_a_silenced_alarm_back_on_ends_with_the_alarm(world):
    world.state = alarm(1)
    world.run(5)
    world.switch(on=False)
    world.run(5)
    world.switch(on=True)
    assert world.run(5)
    assert world.reason == "alarm"
    world.state = FINE
    assert not world.run(10)


def test_sounded_by_hand_it_goes_on_after_the_all_clear(world):
    world.switch(on=True)
    world.run(5)
    world.state = alarm(1)
    world.run(5)
    assert world.reason == "alarm"
    world.state = FINE
    assert world.run(10)
    assert world.reason == "switch"


def test_one_off_stops_both_the_alarm_and_the_hand(world):
    world.switch(on=True)
    world.state = alarm(1)
    world.run(5)
    world.switch(on=False)
    assert not world.run(10)


def test_switching_off_when_silent_does_not_silence_the_next_alarm(world):
    world.switch(on=False)
    world.run(2)
    assert world.reason is None
    world.state = alarm(1)
    assert world.run(1)


def test_old_requests_and_requests_for_the_water_are_left_alone(world):
    world.switch(on=True)
    world.now += 6
    world.shared.send_request("water", on=True, by="Ann")
    assert not world.run(2)
    assert len(world.shared.take_requests("water")) == 1


# when things break -----------------------------------------------------------

def test_broken_output_is_tried_again_and_never_reported_as_sounding(world, monkeypatch, caplog):
    works = world.output.set

    def broken(on):
        raise OSError("no such device")

    monkeypatch.setattr(world.output, "set", broken)
    world.state = alarm(1)
    world.run(30)
    status = world.shared.read_siren()
    assert (status.sounding, status.reason) == (False, "alarm")
    assert len([r for r in caplog.records if r.levelname == "ERROR"]) == 1
    monkeypatch.setattr(world.output, "set", works)
    assert world.run(1)


def test_full_disk_does_not_silence_it(world, monkeypatch):
    def full(status):
        raise OSError("No space left on device")

    world.run(1)
    monkeypatch.setattr(world.shared, "write_siren", full)
    world.state = alarm(1)
    for _ in range(8):
        world.shared.write_state(world.state)
        world.siren.step()
        world.now += STEP_S
    assert world.output.is_on


# with the fake detector ------------------------------------------------------

@pytest.mark.parametrize("case, sounded_s", [("alarm", 25), ("long-fire", 155), ("camera-lost", 0), ("hot", 0)])
def test_follows_the_fake_detector(world, case, sounded_s):
    world.state = None  # the fake detector writes it
    sounding = []

    def one_second(_):
        for _ in range(4):
            world.siren.step()
            world.now += STEP_S
        sounding.append(world.output.is_on)

    fake = FakeDetector(world.shared, clock=lambda: 1.8e9 + world.now, monotonic=lambda: world.now,
                        sleep=one_second, say=lambda text: None)
    fake.play(CASES[case])
    fake.play(CASES["alarm"][:1])
    assert sum(sounding) == pytest.approx(sounded_s, abs=1)  # the alarm, and 5 s to be sure that it is over


# the whole program -----------------------------------------------------------

PROGRAM = """
import sys
from pathlib import Path
from fire_hazard_cnn import siren as s
from fire_hazard_cnn.settings import Pins
s.load_pins = lambda: Pins(siren=None, water=None)  # not the ones of this computer
s.FAKE_DATA_DIR, s.FAKE_LIVE_DIR = Path({folder!r}) / "data", Path({folder!r}) / "live"
sys.argv = ["siren", "--fake", *{args!r}]
s.main()
"""


def start(folder, *args):
    return subprocess.Popen([sys.executable, "-c", PROGRAM.format(folder=str(folder), args=args)],
                            stderr=subprocess.PIPE, text=True)


def test_the_program_sounds_can_be_silenced_and_stops_the_siren_when_it_ends(tmp_path):
    shared = SharedFiles(tmp_path / "data", tmp_path / "live")

    def wait_for(sounding, reason):
        end = time.monotonic() + 15
        while (status := shared.read_siren()) is None or (status.sounding, status.reason) != (sounding, reason):
            assert time.monotonic() < end, status
            shared.write_state(alarm(1))
            time.sleep(0.1)

    assert start(tmp_path, "--send", "off").wait(15) == 1  # nothing to switch yet
    program = start(tmp_path)
    try:
        wait_for(True, "alarm")
        second = start(tmp_path)
        assert "already running" in second.communicate(timeout=15)[1]
        assert start(tmp_path, "--send", "off").wait(15) == 0
        wait_for(False, "silenced")
        assert start(tmp_path, "--send", "on").wait(15) == 0
        wait_for(True, "alarm")
        program.terminate()
        _, err = program.communicate(timeout=15)
    finally:
        program.kill()
    assert program.returncode == 0
    assert err.count("siren ON") == 2
    assert err.rstrip().endswith("siren off (simulated)")
