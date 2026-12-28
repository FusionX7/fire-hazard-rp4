"""Shows the fire alarm in Apple Home, as a smoke sensor.

    uv run python -m fire_hazard_cnn.homekit          # the real detector
    uv run python -m fire_hazard_cnn.homekit --fake   # the fake one, called TEST in Home

The first time, it prints a code to add it in the Home app. The pairing is kept
in homekit.state in the data folder. Without that file you must pair again.

In Home this is a bridge: one item that holds the sensor, and later the siren
and water switches too. So those can be added without pairing again. An
accessory must keep its number in the bridge (SENSOR_AID), or Home takes it for
a new one and forgets its room and automations.

What the sensor shows:
    smoke detected   while an alarm is on, for fire as well as smoke. HomeKit has no fire sensor
    a fault          when the detector has stopped, or its camera is lost. Then "no smoke"
                     means nothing. If an alarm was on, it stays on until the detector
                     works again and sees that it is over
"""

from __future__ import annotations

import argparse
import logging
import signal
from pathlib import Path

from pyhap.accessory import Accessory, Bridge
from pyhap.accessory_driver import AccessoryDriver
from pyhap.const import CATEGORY_SENSOR

from fire_hazard_cnn.contract import SharedFiles
from fire_hazard_cnn.settings import FAKE_DATA_DIR, FAKE_LIVE_DIR, SettingsError, load_settings

log = logging.getLogger(__name__)

REFRESH_EVERY_S = 1.0
SENSOR_AID = 2  # never change this, and give new accessories other numbers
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


def make_bridge(driver: AccessoryDriver, shared: SharedFiles, label: str = "") -> Bridge:
    bridge = Bridge(driver, f"{label}Fire detector")
    bridge.set_info_service(manufacturer="Home-made", model="Raspberry Pi", serial_number="fire-bridge",
                            firmware_revision=VERSION)
    bridge.add_accessory(FireSensor(driver, f"{label}Fire sensor", shared))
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
        settings = load_settings()
    except SettingsError as e:
        raise SystemExit(str(e)) from None
    shared, data_dir, port, label = settings.shared_files(), settings.data_dir, PORT, ""
    if args.fake:
        shared, data_dir, port, label = SharedFiles(FAKE_DATA_DIR, FAKE_LIVE_DIR), FAKE_DATA_DIR, FAKE_PORT, "TEST "

    driver = make_driver(data_dir, port)
    driver.add_accessory(make_bridge(driver, shared, label))
    signal.signal(signal.SIGTERM, lambda *_: driver.stop())  # Ctrl-C is handled by start()
    log.info("following %s. Paired with Home: %s", shared.state_path, "yes" if driver.state.paired else "no")
    driver.start()


if __name__ == "__main__":
    main()
