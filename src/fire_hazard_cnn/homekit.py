"""Shows the fire alarm in Apple Home: a smoke sensor, and switches for the siren and the water.

    uv run python -m fire_hazard_cnn.homekit          # the real detector
    uv run python -m fire_hazard_cnn.homekit --fake   # the fake one, called TEST in Home

The first time, it prints a code to add it in the Home app. The pairing is kept
in homekit.state in the data folder. Without that file you must pair again.

In Home this is a bridge: one item that holds the sensor and the switches, so
one can be added without pairing again. An accessory must keep its number in the
bridge (SENSOR_AID and so on), or Home takes it for a new one and forgets its
room and automations.

What the sensor shows:
    smoke detected   while an alarm is on, for fire as well as smoke. HomeKit has no fire sensor
    a fault          when the detector has stopped, or its camera is lost. Then "no smoke"
                     means nothing. If an alarm was on, it stays on until the detector
                     works again and sees that it is over

What the switches do. Each is only there once .env names a pin for its device:
    siren   shows whether it sounds. Off silences this alarm, on sounds it by hand
    water   shows whether it runs. On opens it, and it turns itself off when the
            water closes, after 30 seconds at most

They only ask the siren and water programs, and show what those report. When a
program doesn't run, its switch shows "No Response".
"""

from __future__ import annotations

import argparse
import logging
import signal
import time
from collections.abc import Callable
from pathlib import Path

from pyhap.accessory import Accessory, Bridge
from pyhap.accessory_driver import AccessoryDriver
from pyhap.const import CATEGORY_SENSOR, CATEGORY_SWITCH, HAP_SERVER_STATUS
from pyhap.context import CharReadContext, CharWriteContext
from pyhap.delegates import CharacteristicDelegate
from pyhap.errors import HapStatusError

from fire_hazard_cnn.contract import SharedFiles
from fire_hazard_cnn.settings import FAKE_DATA_DIR, FAKE_LIVE_DIR, SettingsError, load_pins, load_settings

log = logging.getLogger(__name__)

REFRESH_EVERY_S = 1.0
ANSWER_WITHIN_S = 3.0  # how long a switch shows what was asked, before it shows what really happened
SENSOR_AID, SIREN_AID, WATER_AID = 2, 3, 4  # never change these, and give new accessories other numbers
VERSION = "1.0.0"  # Home asks for one
PORT, FAKE_PORT = 51826, 51827  # different, so that both can run on one computer


class FireSensor(Accessory):
    category = CATEGORY_SENSOR

    def __init__(self, driver: AccessoryDriver, name: str, shared: SharedFiles) -> None:
        super().__init__(driver, name, aid=SENSOR_AID)
        self._shared = shared
        self.set_info_service(manufacturer="Home-made", model="Camera fire detector", serial_number="fire-sensor",
                              firmware_revision=VERSION)
        service = self.add_preload_service("SmokeSensor", chars=["StatusActive", "StatusFault"])
        self._smoke = service.get_characteristic("SmokeDetected")
        self._active = service.get_characteristic("StatusActive")
        self._fault = service.get_characteristic("StatusFault")
        self._shown: tuple[bool, str] | None = None
        self.refresh()  # so that Home never sees "all fine" before we have looked

    @Accessory.run_at_interval(REFRESH_EVERY_S)
    async def run(self) -> None:
        self.refresh()

    def refresh(self) -> None:
        """Read what the detector says and show it. Home is only told about changes."""
        smoke, problem = bool(self._smoke.value), ""
        try:
            state = self._shared.read_state()
            if not self._shared.is_fresh(state):
                problem = "the detector isn't running"
            else:
                smoke = state.alarm_on
                if not state.camera_ok:
                    problem = "the camera is lost"
        except Exception as e:  # an error here would end the refreshing, and Home would show the last state for ever
            problem = f"can't read the state ({type(e).__name__}: {e})"

        self._smoke.set_value(int(smoke))
        self._fault.set_value(int(bool(problem)))
        self._active.set_value(not problem)
        if (smoke, problem) != self._shown:
            self._shown = smoke, problem
            log.info("Home shows: %s%s", "SMOKE" if smoke else "no smoke", f", with a fault: {problem}" if problem else "")


class Touch(CharacteristicDelegate):
    """Passes on what someone does with a switch in Home."""

    def __init__(self, switch: DeviceSwitch) -> None:
        self._switch = switch

    async def on_set(self, value: bool, context: CharWriteContext) -> None:
        # After an error, Home puts the switch back and says that it didn't work.
        self._switch.ask(bool(value))

    async def on_get(self, context: CharReadContext) -> bool:
        return context.characteristic.value  # not asked for while the switch isn't available


class DeviceSwitch(Accessory):
    """Asks another program to switch its device, and shows what that program reports."""

    category = CATEGORY_SWITCH

    def __init__(self, driver: AccessoryDriver, name: str, aid: int, device: str, shared: SharedFiles,
                 monotonic: Callable[[], float] = time.monotonic) -> None:
        super().__init__(driver, name, aid=aid)
        self._device = device  # "siren" or "water"
        self._shared = shared
        self._monotonic = monotonic
        self._works = False
        self._asked: bool | None = None  # what was asked, until it has happened
        self._answer_by = 0.0
        self.set_info_service(manufacturer="Home-made", model=f"Fire {device}", serial_number=f"fire-{device}",
                              firmware_revision=VERSION)
        self._on = self.add_preload_service("Switch").configure_char("On", delegate=Touch(self))
        self.refresh()

    @property
    def available(self) -> bool:
        """Home shows "No Response" when this is false."""
        return self._works

    @Accessory.run_at_interval(REFRESH_EVERY_S)
    async def run(self) -> None:
        self.refresh()

    def ask(self, on: bool) -> None:
        """Someone tapped the switch. Raises an error if nothing will come of it."""
        if on and not self._works:
            raise HapStatusError(HAP_SERVER_STATUS.SERVICE_COMMUNICATION_FAILURE)
        # Always ask to switch off: that counts even if the program is only just starting.
        self._shared.send_request(self._device, on=on, by="Home")
        log.info("Home asks: %s %s", self._device, "on" if on else "off")
        self._asked, self._answer_by = on, self._monotonic() + ANSWER_WITHIN_S
        if not self._works:
            raise HapStatusError(HAP_SERVER_STATUS.SERVICE_COMMUNICATION_FAILURE)

    def _read(self) -> bool | None:
        """Whether the device is on. None if its program isn't running."""
        try:
            status = self._shared.read_siren() if self._device == "siren" else self._shared.read_water()
            if not self._shared.is_fresh(status):
                return None
            return status.sounding if self._device == "siren" else status.is_open
        except Exception:  # an error here would end the refreshing
            log.exception("can't read the state of the %s", self._device)
            return None

    def refresh(self) -> None:
        is_on = self._read()
        if (is_on is not None) != self._works:
            self._works = is_on is not None
            log.info("the %s program %s", self._device, "is running" if self._works else "isn't running")
        if is_on is None:
            return
        if self._asked is not None:
            if is_on != self._asked and self._monotonic() < self._answer_by:
                return  # give it a moment, or the switch would jump back and forth
            if is_on != self._asked:
                log.warning("the %s didn't switch %s", self._device, "on" if self._asked else "off")
            self._asked = None
        self._on.set_value(is_on)


def make_bridge(driver: AccessoryDriver, shared: SharedFiles, label: str = "", *, siren: bool, water: bool) -> Bridge:
    bridge = Bridge(driver, f"{label}Fire detector")
    bridge.set_info_service(manufacturer="Home-made", model="Raspberry Pi", serial_number="fire-bridge",
                            firmware_revision=VERSION)
    bridge.add_accessory(FireSensor(driver, f"{label}Fire sensor", shared))
    if siren:
        bridge.add_accessory(DeviceSwitch(driver, f"{label}Fire siren", SIREN_AID, "siren", shared))
    if water:
        bridge.add_accessory(DeviceSwitch(driver, f"{label}Fire water", WATER_AID, "water", shared))
    return bridge


def make_driver(data_dir: Path, port: int) -> AccessoryDriver:
    data_dir.mkdir(parents=True, exist_ok=True)
    return AccessoryDriver(port=port, persist_file=str(data_dir / "homekit.state"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Show the fire alarm in Apple Home.")
    parser.add_argument("--fake", action="store_true", help="follow the fake detector, as a separate TEST accessory")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("pyhap").setLevel(logging.WARNING)

    try:
        settings, pins = load_settings(), load_pins()
    except SettingsError as e:
        raise SystemExit(str(e)) from None
    shared, data_dir, port, label = settings.shared_files(), settings.data_dir, PORT, ""
    if args.fake:
        shared, data_dir, port, label = SharedFiles(FAKE_DATA_DIR, FAKE_LIVE_DIR), FAKE_DATA_DIR, FAKE_PORT, "TEST "

    try:
        driver = make_driver(data_dir, port)
    except OSError as e:  # such as at boot, before the Wi-Fi is up. The service then tries again
        raise SystemExit(f"Can't start HomeKit: {e}. Is there a network?") from None
    driver.add_accessory(make_bridge(driver, shared, label, siren=args.fake or pins.siren is not None,
                                     water=args.fake or pins.water is not None))
    signal.signal(signal.SIGTERM, lambda *_: driver.stop())  # Ctrl-C is handled by start()
    log.info("following %s. Paired with Home: %s", shared.state_path, "yes" if driver.state.paired else "no")
    driver.start()


if __name__ == "__main__":
    main()
