"""A pin must do what it is told, and must never only pretend when a real device is connected."""

import sys
from types import ModuleType

import pytest

from fire_hazard_cnn import gpio
from fire_hazard_cnn.gpio import GpioOutput, SimulatedOutput, open_output
from fire_hazard_cnn.settings import Pin


class GPIOZeroError(Exception):
    pass


class FakePins:
    """Stands in for the gpiozero package: remembers the level of each pin."""

    def __init__(self):
        self.level = {}
        self.stuck = False
        self.error = None
        pins = self

        class OutputDevice:
            def __init__(self, number, *, active_high, initial_value):
                if number in pins.level:
                    raise GPIOZeroError(f"pin {number} is already in use")
                self.number, self.active_high = number, active_high
                pins.level[number] = None
                self.value = initial_value

            @property
            def value(self):
                return int(pins.level[self.number] == self.active_high)

            @value.setter
            def value(self, on):
                if pins.error:
                    raise pins.error
                if not pins.stuck:
                    pins.level[self.number] = bool(on) == self.active_high

            def close(self):
                pins.level[self.number] = "let go"

        self.package = ModuleType("gpiozero")
        self.package.OutputDevice = OutputDevice
        self.exc = ModuleType("gpiozero.exc")
        self.exc.GPIOZeroError = GPIOZeroError


@pytest.fixture
def pins(monkeypatch, tmp_path):
    """A pretend Raspberry Pi."""
    fake = FakePins()
    monkeypatch.setitem(sys.modules, "gpiozero", fake.package)
    monkeypatch.setitem(sys.modules, "gpiozero.exc", fake.exc)
    model = tmp_path / "model"
    model.write_text("Raspberry Pi 4 Model B Rev 1.4\0")
    monkeypatch.setattr(gpio, "MODEL_FILE", model)
    return fake


@pytest.mark.parametrize("active_high", [True, False])
def test_switches_the_pin(pins, active_high):
    output = open_output("siren", Pin(17, active_high))
    off, on = not active_high, active_high
    assert pins.level == {17: off}  # switched off from the first moment
    for wanted, level in ((True, on), (True, on), (False, off), (True, on)):
        output.set(wanted)
        assert pins.level[17] == level


def test_closing_switches_it_off_first(pins, monkeypatch):
    output = open_output("siren", Pin(17, active_high=True))
    output.set(True)
    levels = []
    close = output._device.close
    monkeypatch.setattr(output._device, "close", lambda: (levels.append(pins.level[17]), close()))
    output.close()
    assert levels == [False]
    assert pins.level[17] == "let go"


def test_a_pin_that_does_not_follow_is_an_error(pins):
    output = open_output("siren", Pin(17, active_high=True))
    pins.stuck = True
    with pytest.raises(OSError, match="GPIO 17 stays off"):
        output.set(True)


@pytest.mark.parametrize("error", [GPIOZeroError("oops"), RuntimeError("oops")])
def test_errors_of_the_driver_become_one_kind_and_the_pin_is_still_let_go(pins, error):
    output = open_output("siren", Pin(17, active_high=True))
    pins.error = error
    with pytest.raises(OSError, match="GPIO 17 doesn't work"):
        output.set(True)
    with pytest.raises(OSError):
        output.close()
    assert pins.level[17] == "let go"


def test_a_pin_in_use_is_explained(pins):
    open_output("siren", Pin(17, active_high=True))
    with pytest.raises(OSError, match="can't use GPIO 17 for the water"):
        open_output("water", Pin(17, active_high=True))


def test_on_a_pi_missing_software_is_an_error_and_not_a_pretend_siren(pins, monkeypatch):
    monkeypatch.setitem(sys.modules, "gpiozero", None)
    with pytest.raises(OSError, match="apt install"):
        open_output("siren", Pin(17, active_high=True))


def test_only_pretends_without_a_pin_or_a_pi(pins, monkeypatch, tmp_path, caplog):
    assert isinstance(open_output("siren", None), SimulatedOutput)
    assert "no GPIO pin in .env" in caplog.text
    monkeypatch.setattr(gpio, "MODEL_FILE", tmp_path / "not there")
    assert isinstance(open_output("siren", Pin(17, active_high=True)), SimulatedOutput)
    assert "isn't a Raspberry Pi" in caplog.text
    assert pins.level == {}


def test_pretending_says_each_change_once():
    said = []
    output = SimulatedOutput("water", say=said.append)
    for on in (False, True, True, False):
        output.set(on)
    output.set(True)
    output.close()
    assert said == ["water ON (simulated)", "water off (simulated)"] * 2


def test_real_output_is_used_on_a_pi(pins):
    assert isinstance(open_output("siren", Pin(17, active_high=True)), GpioOutput)
