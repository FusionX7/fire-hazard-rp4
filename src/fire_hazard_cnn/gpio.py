"""Switches one GPIO pin of the Pi, for the siren and the water.

    output = open_output("siren", load_pins().siren)
    output.set(True)

Where there is no pin to switch, it only writes what it would do: when .env names
no pin, or on a computer that isn't a Raspberry Pi. On a Pi with a pin in .env,
anything that goes wrong is an error, because pretending would hide it.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path
from typing import Protocol

from fire_hazard_cnn.settings import Pin

log = logging.getLogger(__name__)

MODEL_FILE = Path("/proc/device-tree/model")  # says "Raspberry Pi 4 Model B ..." on one


class Output(Protocol):
    def set(self, on: bool) -> None:
        """Switch it on or off. Raises OSError if that didn't work.

        It may be called again and again with the same value, to be sure.
        """

    def close(self) -> None:
        """Switch it off, and let go of the pin."""


class SimulatedOutput:
    def __init__(self, name: str, say: Callable[[str], None] = log.warning) -> None:
        self.is_on = False
        self._name = name
        self._say = say

    def set(self, on: bool) -> None:
        if on != self.is_on:
            self.is_on = on
            self._say(f"{self._name} {'ON' if on else 'off'} (simulated)")

    def close(self) -> None:
        self.set(False)


class GpioOutput:
    def __init__(self, name: str, pin: Pin) -> None:
        # Comes with Raspberry Pi OS. It isn't in the project's packages, because
        # it needs a part that only installs on a Pi.
        try:
            from gpiozero import OutputDevice
            from gpiozero.exc import GPIOZeroError
        except ImportError as e:
            raise OSError(f"can't use GPIO pins ({e}). Run: sudo apt install -y python3-gpiozero python3-lgpio") from None
        self._errors = (GPIOZeroError, RuntimeError)  # the drivers below it use other kinds
        self._name = name
        self._pin = pin
        try:
            # Starts switched off, also if an earlier run crashed while it was on.
            self._device = OutputDevice(pin.number, active_high=pin.active_high, initial_value=False)
        except Exception as e:  # the drivers have many kinds of errors, and each means the same here
            raise OSError(f"can't use GPIO {pin.number} for the {name}: {type(e).__name__}: {e}") from e
        log.info("%s: GPIO %d, on at %s", name, pin.number, "high" if pin.active_high else "low")

    def set(self, on: bool) -> None:
        try:
            self._device.value = on
            is_on = bool(self._device.value)  # read back from the pin itself
        except self._errors as e:
            raise OSError(f"GPIO {self._pin.number} doesn't work: {type(e).__name__}: {e}") from e
        if is_on != on:
            raise OSError(f"GPIO {self._pin.number} stays {'on' if is_on else 'off'}. Is it short-circuited?")

    def close(self) -> None:
        try:
            self.set(False)
        finally:
            self._device.close()


def is_raspberry_pi() -> bool:
    try:
        return "Raspberry Pi" in MODEL_FILE.read_text(errors="replace")
    except OSError:
        return False


def open_output(name: str, pin: Pin | None) -> Output:
    if pin is None:
        log.warning("%s: no GPIO pin in .env, so this only pretends", name)
        return SimulatedOutput(name)
    if not is_raspberry_pi():
        log.warning("%s: this isn't a Raspberry Pi, so this only pretends to switch GPIO %d", name, pin.number)
        return SimulatedOutput(name)
    return GpioOutput(name, pin)
