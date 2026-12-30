"""Home must show an alarm, and must never show "all fine" when nobody is watching."""

import asyncio
import json
import socket
import subprocess
import sys
import time
from dataclasses import replace
from unittest.mock import MagicMock

import pytest

from fire_hazard_cnn import homekit
from fire_hazard_cnn.contract import DetectorState, SharedFiles, SirenStatus, WaterStatus
from fire_hazard_cnn.gpio import SimulatedOutput
from fire_hazard_cnn.homekit import SENSOR_AID, SIREN_AID, WATER_AID, make_bridge
from fire_hazard_cnn.settings import Pin, Pins
from fire_hazard_cnn.siren import Siren
from fire_hazard_cnn.water import Water

FINE = DetectorState(cpu_temp_c=55.0)
BURNING = DetectorState(alarm_id="alarm-1", kinds=("fire",), alarm_started_at=1.0)
SMOKE_ONLY = DetectorState(alarm_id="alarm-1", kinds=("smoke",), alarm_started_at=1.0)
PIN = Pin(17, active_high=True)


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
        self.driver.add_accessory(self.bridge)

    def start(self):
        self.bridge = make_bridge(self.driver, self.shared, siren=True, water=True)
        for aid in (SIREN_AID, WATER_AID):
            self.bridge.accessories[aid]._monotonic = lambda: self.now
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
            for c in s["characteristics"] if s["type"] in ("87", "49")}
    assert seen == {(2, "87", "76"): 9, (2, "87", "75"): 10, (2, "87", "77"): 11,
                    (3, "49", "25"): 9, (4, "49", "25"): 9}


def test_everything_home_asks_for_is_filled_in(world):
    for accessory in world.bridge.to_HAP():
        [info] = [s for s in accessory["services"] if s["type"] == "3E"]
        assert all(c["value"] for c in info["characteristics"] if "pr" in c["perms"]), accessory["aid"]


def test_label_marks_every_name(world):
    bridge = make_bridge(world.driver, world.shared, "TEST ", siren=True, water=True)
    assert [a.display_name for a in (bridge, *bridge.accessories.values())] == [
        "TEST Fire detector", "TEST Fire sensor", "TEST Fire siren", "TEST Fire water"]


@pytest.mark.parametrize("siren, water, numbers", [(False, False, {2}), (True, False, {2, 3}), (False, True, {2, 4})])
def test_only_connected_devices_are_shown(world, siren, water, numbers):
    assert set(make_bridge(world.driver, world.shared, siren=siren, water=water).accessories) == numbers


# the switches ----------------------------------------------------------------

@pytest.mark.parametrize(("fake", "siren", "water", "numbers"), [
    (False, None, None, {SENSOR_AID}),
    (False, PIN, None, {SENSOR_AID, SIREN_AID}),
    (False, None, PIN, {SENSOR_AID, WATER_AID}),
    (True, None, None, {SENSOR_AID, SIREN_AID, WATER_AID}),
])
def test_the_program_shows_what_has_a_pin_and_everything_when_fake(world, monkeypatch, tmp_path,
                                                                   fake, siren, water, numbers):
    driver = MagicMock(wraps=world.driver)
    driver.start = driver.add_accessory = MagicMock()
    monkeypatch.setattr(homekit, "make_driver", lambda *args: driver)
    monkeypatch.setattr(homekit, "load_pins", lambda: Pins(siren=siren, water=water))
    monkeypatch.setattr(homekit, "FAKE_DATA_DIR", tmp_path)
    monkeypatch.setattr(homekit, "FAKE_LIVE_DIR", tmp_path)
    monkeypatch.setattr(homekit.signal, "signal", lambda *args: None)
    monkeypatch.setattr(sys, "argv", ["homekit", "--fake"] if fake else ["homekit"])
    homekit.main()
    bridge = driver.add_accessory.call_args_list[0].args[0]
    assert set(bridge.accessories) == numbers


class Device:
    """One switch in Home, together with the real program behind it and a pretend siren or valve."""

    def __init__(self, world, name):
        self.world, self.name = world, name
        self.switch = world.bridge.accessories[SIREN_AID if name == "siren" else WATER_AID]
        self.output = SimulatedOutput(name, say=lambda text: None)
        program = {"siren": Siren, "water": Water}[name]
        self.program = program(world.shared, self.output, monotonic=lambda: world.now)
        self.state = FINE

    def run(self, seconds):
        """Time passes. Returns what the switch showed each second."""
        shown = []
        for _ in range(seconds):
            self.world.shared.write_state(self.state)
            for _ in range(4):
                if self.program:
                    self.program.step()
                self.world.now += 0.25
            self.switch.refresh()
            shown.append(self.shown)
        return shown

    @property
    def shown(self):
        return self.char.value

    @property
    def char(self):
        return self.switch.get_service("Switch").get_characteristic("On")

    def tap(self, on):
        """Like the Home app does it. Returns whether Home was told that it worked."""
        aid = self.switch.aid
        answer = self.world.loop.run_until_complete(self.world.driver.async_set_characteristics(
            {"characteristics": [{"aid": aid, "iid": 9, "value": on}]}, ("iphone", 1)))
        return answer is None or answer["characteristics"][0]["status"] == 0

    def ask(self):
        """What Home gets when it asks for the state. None is "No Response"."""
        answer = self.world.loop.run_until_complete(self.world.driver.async_get_characteristics(
            [f"{self.switch.aid}.9"]))["characteristics"][0]
        assert answer.get("status", 0) in (0, -70402)
        return answer.get("value") if answer.get("status", 0) == 0 else None


@pytest.fixture(params=["siren", "water"])
def device(world, request):
    device = Device(world, request.param)
    device.run(1)
    return device


@pytest.fixture
def siren(world):
    siren = Device(world, "siren")
    siren.run(1)
    return siren


@pytest.fixture
def water(world):
    water = Device(world, "water")
    water.run(1)
    return water


def test_switch_works_both_ways_without_jumping(device):
    assert device.ask() is False
    assert device.tap(True)
    assert all(device.run(20))
    assert device.output.is_on
    assert device.ask() is True
    assert device.tap(False)
    assert not any(device.run(60))
    assert not device.output.is_on


def test_siren_switch_follows_an_alarm_and_silences_it(siren):
    siren.state = BURNING
    assert all(siren.run(20))
    siren.tap(False)
    assert not any(siren.run(60))
    assert not siren.output.is_on
    siren.state = replace(BURNING, alarm_id="alarm-2")
    assert all(siren.run(5)[1:])  # the next alarm sounds again


def test_water_switch_turns_itself_off_when_the_water_closes(water, caplog):
    water.tap(True)
    shown = water.run(60)
    assert shown.count(True) == pytest.approx(30, abs=1)
    assert shown[0] and not shown[-1]
    assert "didn't switch" not in caplog.text


def test_a_fire_does_not_move_the_water_switch(water):
    water.state = BURNING
    assert not any(water.run(60))


def test_home_is_told_when_a_switch_moves_by_itself(world, water):
    water.tap(True)
    water.run(5)
    world.told.clear()
    water.run(60)
    assert [(change["aid"], change["value"]) for change in world.told] == [(WATER_AID, False)]


def test_each_switch_asks_only_its_own_program(world, device):
    device.program = None
    device.tap(True)
    other = "water" if device.name == "siren" else "siren"
    assert world.shared.take_requests(other) == []
    [request] = world.shared.take_requests(device.name)
    assert (request.on, request.by) == (True, "Home")


def test_switch_goes_back_when_nothing_happens(world, device, caplog):
    """The program runs, but doesn't do what was asked, such as with a valve that is stuck."""
    device.program = None
    status = SirenStatus(sounding=False) if device.name == "siren" else WaterStatus(is_open=False, fault="stuck")
    write = world.shared.write_siren if device.name == "siren" else world.shared.write_water
    device.tap(True)
    shown = []
    for _ in range(10):
        write(status)
        world.now += 1
        device.switch.refresh()
        shown.append(device.shown)
    assert shown == [True] * 2 + [False] * 8
    assert f"the {device.name} didn't switch on" in caplog.text


def test_no_response_when_the_program_stops_and_back_when_it_runs_again(device):
    assert device.ask() is not None
    program, device.program = device.program, None
    device.run(12)
    assert device.ask() is None
    device.program = program
    device.run(1)
    assert device.ask() is False


def test_switching_on_without_a_program_is_an_error_and_asks_nothing(world, device):
    device.program = None
    device.run(12)
    assert not device.tap(True)
    assert not device.shown  # it went back
    assert world.shared.take_requests(device.name) == []


def test_closing_the_water_is_asked_even_without_a_program(world, water):
    water.program = None
    water.run(12)
    assert not water.tap(False)
    world.now += 3600
    [request] = world.shared.take_requests("water")
    assert not request.on


def test_a_program_that_stopped_does_not_change_what_the_switch_showed(water):
    water.tap(True)
    water.run(5)
    water.program = None
    assert all(water.run(60))  # nobody knows whether it closed, and Home shows No Response


def test_error_while_reading_does_not_stop_a_switch(world, device, monkeypatch):
    def broken():
        raise PermissionError("no")

    with monkeypatch.context() as m:
        m.setattr(world.shared, f"read_{device.name}", broken)
        device.run(2)
        assert device.ask() is None
    device.run(1)
    assert device.ask() is False


def test_request_that_can_not_be_saved_is_an_error_in_home(world, device, monkeypatch):
    def full(*args, **kwargs):
        raise OSError("No space left on device")

    monkeypatch.setattr(world.shared, "send_request", full)
    assert not device.tap(True)
    assert not any(device.run(5))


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


def test_without_a_network_it_says_so_and_stops(monkeypatch, tmp_path):
    def unreachable():
        raise OSError(101, "Network is unreachable")

    monkeypatch.setattr("pyhap.util.get_local_address", unreachable)
    monkeypatch.setattr(homekit, "FAKE_DATA_DIR", tmp_path)
    monkeypatch.setattr(sys, "argv", ["homekit", "--fake"])
    with pytest.raises(SystemExit, match="Network is unreachable. Is there a network"):
        homekit.main()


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
