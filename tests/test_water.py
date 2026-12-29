"""The water may only run when a person asked for it, and must always stop."""

import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from fire_hazard_cnn.contract import DetectorState, SharedFiles
from fire_hazard_cnn.gpio import SimulatedOutput
from fire_hazard_cnn.water import STEP_S, Water


class World:
    def __init__(self, folder):
        self.now = 1000.0
        self.shared = SharedFiles(folder / "data", folder / "live", clock=lambda: 1.8e9 + self.now,
                                  monotonic=lambda: self.now)
        self.start()

    def start(self):
        self.did = []  # what the valve did
        self.valve = SimulatedOutput("water", say=self.did.append)
        self.water = Water(self.shared, self.valve, monotonic=lambda: self.now)

    def ask(self, on, by="Ann"):
        self.shared.send_request("water", on=on, by=by)

    def run(self, seconds):
        """Returns how many seconds the water ran. Checks that the shared file is fresh and says the same."""
        ran = 0
        for _ in range(round(seconds / STEP_S)):
            self.water.step()
            ran += self.valve.is_on
            self.now += STEP_S
        self.status = self.shared.read_water()
        assert self.shared.is_fresh(self.status, max_age_s=1.5)
        if not self.status.fault:
            assert self.status.is_open == self.valve.is_on
        return ran * STEP_S


@pytest.fixture
def world(tmp_path):
    return World(tmp_path)


# the rules of this task ------------------------------------------------------

def test_closes_by_itself_after_30_seconds(world):
    assert world.run(10) == 0
    world.ask(on=True)
    world.run(1)
    assert (world.status.is_open, world.status.opened_by, world.status.seconds_left) == (True, "Ann", 30)
    assert world.run(300) == pytest.approx(29, abs=0.3)
    assert (world.status.is_open, world.status.opened_by, world.status.seconds_left) == (False, None, None)
    assert world.did == ["water ON (simulated)", "water off (simulated)"]


def test_ignores_requests_to_open_that_are_over_5_seconds_old(world):
    world.ask(on=True)
    world.now += 5.1
    assert world.run(60) == 0
    world.ask(on=True)
    world.now += 4.9
    assert world.run(60) == pytest.approx(30, abs=0.3)


@pytest.mark.parametrize("age", [0, 60, 3600])
def test_a_request_to_close_works_at_once_however_old_it_is(world, age):
    world.ask(on=False)
    world.now += age
    world.water._close_at = world.now + 30  # open, with a request to close that got stuck
    world.valve.set(True)
    assert world.run(60) == 0


def test_closes_within_a_moment_when_asked(world):
    world.ask(on=True)
    world.run(5)
    world.ask(on=False, by="Bob")
    assert world.run(60) == 0


# only a person, and never longer ---------------------------------------------

def test_a_fire_alone_never_opens_it(world):
    for number in range(100):
        world.shared.write_state(DetectorState(alarm_id=f"alarm-{number}", kinds=("fire", "smoke"),
                                               alarm_started_at=1.0))
        assert world.run(1) == 0


def test_asking_again_and_again_does_not_add_time(world):
    ran = 0
    world.ask(on=True)
    for _ in range(29):
        ran += world.run(1)
        world.ask(on=True, by="Bob")
    ran += world.run(1)
    assert world.status.opened_by in ("Ann", None)
    assert ran + world.run(0.5) <= 30.5


def test_it_can_be_opened_again_after_it_closed(world):
    for _ in range(3):
        world.ask(on=True)
        assert world.run(40) == pytest.approx(30, abs=0.3)


def test_the_last_of_several_requests_counts(world):
    for wishes, runs in (((True, False), False), ((False, True), True)):
        for on in wishes:
            world.ask(on)
            world.now += 0.01
        assert (world.run(1) > 0) == runs
        world.ask(on=False)
        world.run(1)


def test_requests_for_the_siren_are_left_alone(world):
    world.shared.send_request("siren", on=True, by="Ann")
    assert world.run(1) == 0
    assert len(world.shared.take_requests("siren")) == 1


def test_after_a_restart_it_is_closed_and_stays_so(world):
    world.ask(on=True)
    world.run(5)
    world.start()
    assert world.run(60) == 0


# when things break -----------------------------------------------------------

def broken(*args):
    raise OSError("GPIO 27 doesn't work")


def test_a_valve_that_does_not_open_is_reported_and_not_tried_again(world, monkeypatch):
    tries = []
    works = world.valve.set

    def refuses_to_open(on):
        if on:
            tries.append(world.now)
            broken()
        works(on)

    monkeypatch.setattr(world.valve, "set", refuses_to_open)
    world.ask(on=True)
    world.run(60)
    assert len(tries) == 1
    assert not world.status.is_open
    assert "didn't open" in world.status.fault

    monkeypatch.setattr(world.valve, "set", works)
    assert world.run(60) == 0  # a person has to ask again
    world.ask(on=True)
    assert world.run(1) > 0
    assert world.status.fault is None


def test_a_valve_that_does_not_close_is_reported_as_open_and_tried_until_it_does(world, monkeypatch, caplog):
    works = world.valve.set
    world.ask(on=True)
    world.run(5)
    monkeypatch.setattr(world.valve, "set", broken)
    world.ask(on=False)
    world.run(60)
    assert world.status.is_open
    assert "Close the tap by hand" in world.status.fault
    assert len([r for r in caplog.records if r.levelname == "ERROR"]) <= 2

    monkeypatch.setattr(world.valve, "set", works)
    assert world.run(5) == 0
    assert (world.status.is_open, world.status.fault) == (False, None)


def test_closes_when_nobody_could_stop_it_any_more(world, monkeypatch):
    world.ask(on=True)
    world.run(5)
    monkeypatch.setattr(world.shared, "take_requests", broken)
    assert world.run(60) == 0


def test_closes_on_time_even_if_the_status_can_not_be_saved(world, monkeypatch):
    world.ask(on=True)
    world.run(1)
    monkeypatch.setattr(world.shared, "write_water", broken)
    ran = 0
    for _ in range(600):
        world.water.step()
        ran += world.valve.is_on
        world.now += STEP_S
    assert ran * STEP_S == pytest.approx(29, abs=0.3)


def test_changes_are_reported_at_once(world):
    world.run(0.3)
    world.ask(on=True)
    world.water.step()
    assert world.shared.read_water().is_open
    world.now += STEP_S
    world.ask(on=False)
    world.water.step()
    assert not world.shared.read_water().is_open


# the whole program -----------------------------------------------------------

PROGRAM = """
import sys
from pathlib import Path
from fire_hazard_cnn import water as w
from fire_hazard_cnn.settings import Pin, Pins
folder = Path({folder!r})


class Valve:
    '''Keeps its position in a file, so that it stays open when the program is killed, as a real one might.'''
    def set(self, on):
        (folder / "valve").write_text("open" if on else "closed")
        if (folder / "crash").exists() and on:
            raise KeyError("a bug")  # not one of the errors that are expected

    def close(self):
        self.set(False)


def open_output(name, pin):
    assert pin is None, "--fake must not use the real valve"
    valve = Valve()
    valve.set(False)  # as the real one does
    return valve


w.load_pins = lambda: Pins(siren=None, water=Pin(27, active_high=True))
w.open_output = open_output
w.FAKE_DATA_DIR, w.FAKE_LIVE_DIR = folder / "data", folder / "live"
w.MAX_OPEN_S = {max_open_s}
{extra}
sys.argv = ["water", "--fake", *{args!r}]
w.main()
"""


class Program:
    def __init__(self, folder):
        self.folder = folder
        self.shared = SharedFiles(folder / "data", folder / "live")
        self.running = []

    def start(self, *args, max_open_s=30.0, extra=""):
        code = PROGRAM.format(folder=str(self.folder), args=args, max_open_s=max_open_s, extra=extra)
        program = subprocess.Popen([sys.executable, "-c", code], stderr=subprocess.PIPE, text=True)
        self.running.append(program)
        if not args:
            self.wait_until(lambda: self.shared.is_fresh(self.shared.read_water(), max_age_s=0.5))
        return program

    @property
    def valve(self):
        return (self.folder / "valve").read_text()

    def open(self):
        assert self.start("--send", "open").wait(15) == 0
        self.wait_until(lambda: self.valve == "open")

    @staticmethod
    def wait_until(check, seconds=15):
        end = time.monotonic() + seconds
        while not check():
            assert time.monotonic() < end, "took too long"
            time.sleep(0.02)


@pytest.fixture
def program(tmp_path):
    p = Program(tmp_path)
    yield p
    for process in p.running:
        process.kill()
        process.communicate()


def test_program_opens_closes_and_keeps_to_the_time_limit(program):
    assert program.start("--send", "open").wait(15) == 1  # nobody is there to close it again
    program.start(max_open_s=2.0)
    program.open()
    assert program.start("--send", "close").wait(15) == 0
    program.wait_until(lambda: program.valve == "closed", seconds=1)
    program.open()
    opened = time.monotonic()
    program.wait_until(lambda: program.valve == "closed", seconds=5)
    assert 1.5 < time.monotonic() - opened < 2.5


@pytest.mark.parametrize("sign", [signal.SIGTERM, signal.SIGINT])
def test_closes_when_the_program_is_stopped(program, sign):
    water = program.start()
    program.open()
    water.send_signal(sign)
    assert water.wait(15) == 0
    assert program.valve == "closed"


def test_closes_when_the_program_crashes(program):
    """A bug outside the parts that expect errors."""
    water = program.start(extra="""
report = w.Water._report
def crash(self):
    if self._is_open:
        raise KeyError("a bug")
    report(self)
w.Water._report = crash
""")
    assert program.start("--send", "open").wait(15) == 0
    assert water.wait(15) == 1
    assert program.valve == "closed"


def test_an_unexpected_error_while_opening_closes_it(program):
    program.start()
    (program.folder / "crash").touch()
    assert program.start("--send", "open").wait(15) == 0
    program.wait_until(lambda: (program.shared.read_water().fault or "").startswith("The water didn't open"))
    assert program.valve == "closed"


def test_starting_closes_a_valve_that_a_killed_program_left_open(program):
    """Nothing runs after a kill, so the service starts the program again a second later."""
    water = program.start()
    program.open()
    water.kill()
    water.wait()
    assert program.valve == "open"
    program.start()
    program.wait_until(lambda: program.valve == "closed")
    time.sleep(0.5)
    assert program.valve == "closed"


def test_the_service_restarts_it_quickly_and_when_it_hangs():
    unit = (Path(__file__).parents[1] / "deploy/fire-water.service").read_text().splitlines()
    assert {"Restart=always", "RestartSec=1", "Type=notify", "WatchdogSec=3", "StartLimitIntervalSec=0"} <= set(unit)
