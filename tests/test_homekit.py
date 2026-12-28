"""Home must show an alarm, and must never show "all fine" when nobody is watching."""

import asyncio
import json
import socket
import subprocess
import sys
import time
from dataclasses import replace

import pytest

from fire_hazard_cnn import homekit
from fire_hazard_cnn.contract import DetectorState, SharedFiles
from fire_hazard_cnn.homekit import SENSOR_AID, make_bridge

FINE = DetectorState(cpu_temp_c=55.0)
BURNING = DetectorState(alarm_id="alarm-1", kinds=("fire",), alarm_started_at=1.0)
SMOKE_ONLY = DetectorState(alarm_id="alarm-1", kinds=("smoke",), alarm_started_at=1.0)


class World:
    """The bridge without a network, on a pretend clock."""

    def __init__(self, folder):
        self.now = 1000.0
        self.shared = SharedFiles(folder / "data", folder / "live", monotonic=lambda: self.now)
        self.loop = asyncio.new_event_loop()
        self.driver = homekit.AccessoryDriver(address="127.0.0.1", port=0, persist_file=str(folder / "homekit.state"),
                                              loop=self.loop, advertise=False)
        self.told = []  # every change that is sent to Home
        self.driver.publish = lambda data, *args, **kwargs: self.told.append(data)
        self.start()

    def start(self):
        self.bridge = make_bridge(self.driver, self.shared)
        self.sensor = self.bridge.accessories[SENSOR_AID]

    def report(self, state, seconds=1):
        """The detector writes this every second. None when it isn't running."""
        for _ in range(seconds):
            if state:
                self.shared.write_state(state)
            self.sensor.refresh()
            self.now += 1
        return self.shown()

    def shown(self):
        """What an iPhone gets when it asks."""
        service = self.sensor.get_service("SmokeSensor")
        smoke, fault, active = (service.get_characteristic(name).value
                                for name in ("SmokeDetected", "StatusFault", "StatusActive"))
        assert active == (not fault)
        return {"smoke": bool(smoke), "fault": bool(fault)}


@pytest.fixture
def world(tmp_path):
    w = World(tmp_path)
    yield w
    w.loop.close()


# the three rules of this task ------------------------------------------------

@pytest.mark.parametrize("burning", [BURNING, SMOKE_ONLY])
def test_smoke_on_during_an_alarm_and_off_after_it(world, burning):
    assert world.report(FINE) == {"smoke": False, "fault": False}
    assert world.report(burning) == {"smoke": True, "fault": False}
    assert world.report(burning, seconds=100) == {"smoke": True, "fault": False}
    assert world.report(FINE) == {"smoke": False, "fault": False}


def test_fault_when_the_heartbeat_is_over_ten_seconds_old(world):
    world.report(FINE)
    assert world.report(None, seconds=10) == {"smoke": False, "fault": False}
    assert world.report(None, seconds=2) == {"smoke": False, "fault": True}
    assert world.report(FINE) == {"smoke": False, "fault": False}


# when things go wrong --------------------------------------------------------

def test_fault_before_the_detector_ever_ran(world):
    assert world.shown() == {"smoke": False, "fault": True}  # even before the first refresh


def test_lost_camera_is_a_fault_and_keeps_the_alarm(world):
    assert world.report(replace(FINE, camera_ok=False)) == {"smoke": False, "fault": True}
    assert world.report(replace(BURNING, camera_ok=False)) == {"smoke": True, "fault": True}


def test_alarm_stays_on_when_the_detector_dies_and_ends_when_it_is_back(world):
    world.report(BURNING)
    assert world.report(None, seconds=500) == {"smoke": True, "fault": True}
    assert world.report(FINE) == {"smoke": False, "fault": False}


def test_old_state_from_before_a_restart_is_not_an_alarm(world):
    world.shared.write_state(BURNING)
    world.now += 60
    world.start()
    assert world.shown() == {"smoke": False, "fault": True}


def test_error_while_reading_is_a_fault_and_does_not_stop_the_refreshing(world, monkeypatch, caplog):
    def broken():
        raise PermissionError("no")

    world.report(BURNING)
    monkeypatch.setattr(world.shared, "read_state", broken)
    assert world.report(None, seconds=100) == {"smoke": True, "fault": True}
    assert len([r for r in caplog.records if r.levelname == "ERROR"]) == 0
    monkeypatch.undo()
    assert world.report(FINE) == {"smoke": False, "fault": False}


# what Home is told -----------------------------------------------------------

def test_home_is_told_about_changes_only(world):
    world.report(FINE, seconds=50)
    world.told.clear()
    world.report(FINE, seconds=50)
    assert world.told == []
    world.report(BURNING, seconds=50)
    assert [(change["aid"], change["value"]) for change in world.told] == [(SENSOR_AID, 1)]


def test_numbers_that_home_remembers_stay_the_same(world):
    """If one of these changes, Home forgets the sensor's room and automations."""
    seen = {(a["aid"], s["type"], c["type"]): c["iid"] for a in world.bridge.to_HAP() for s in a["services"]
            for c in s["characteristics"] if s["type"] == "87"}
    assert seen == {(2, "87", "76"): 9, (2, "87", "75"): 10, (2, "87", "77"): 11}


def test_everything_home_asks_for_is_filled_in(world):
    for accessory in world.bridge.to_HAP():
        [info] = [s for s in accessory["services"] if s["type"] == "3E"]
        assert all(c["value"] for c in info["characteristics"] if "pr" in c["perms"]), accessory["aid"]


def test_label_marks_both_names(world):
    bridge = make_bridge(world.driver, world.shared, "TEST ")
    assert [bridge.display_name, bridge.accessories[SENSOR_AID].display_name] == ["TEST Fire detector",
                                                                                 "TEST Fire sensor"]


# the whole program -----------------------------------------------------------

PROGRAM = """
import sys
from pathlib import Path
from fire_hazard_cnn import homekit as h
folder = Path({folder!r})
h.FAKE_DATA_DIR, h.FAKE_LIVE_DIR, h.FAKE_PORT = folder / "data", folder / "live", {port}
real = h.AccessoryDriver
h.AccessoryDriver = lambda **kwargs: real(address="127.0.0.1", advertise=False, **kwargs)
sys.argv = ["homekit", "--fake"]
h.main()
"""


def test_the_program_keeps_its_identity_and_follows_the_detector(tmp_path):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    shared = SharedFiles(tmp_path / "data", tmp_path / "live")
    log_path = tmp_path / "log"
    identities = []
    for _ in range(2):
        shared.write_state(FINE)
        with log_path.open("w") as log:
            program = subprocess.Popen([sys.executable, "-c", PROGRAM.format(folder=str(tmp_path), port=port)],
                                       stdout=log, stderr=log)
        try:
            wait_for(lambda: "Home shows: no smoke" in log_path.read_text() and "enter this code" in log_path.read_text())
            shared.write_state(BURNING)
            wait_for(lambda: "Home shows: SMOKE" in log_path.read_text())
            socket.create_connection(("127.0.0.1", port), timeout=5).close()
            program.terminate()
            assert program.wait(15) == 0
        finally:
            program.kill()
        saved = json.loads((tmp_path / "data/homekit.state").read_text())
        identities.append((saved["mac"], saved["private_key"]))
    assert identities[0] == identities[1]  # or Home would lose the pairing at every restart
    assert (tmp_path / "data/homekit.state").stat().st_mode & 0o077 == 0  # it holds the bridge's private key


def wait_for(check, seconds=20):
    end = time.monotonic() + seconds
    while not check():
        assert time.monotonic() < end, "took too long"
        time.sleep(0.05)
