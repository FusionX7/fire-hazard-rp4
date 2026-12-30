"""Checks that everything works on this computer. deploy/install.sh ends with this.

    .venv/bin/python -m fire_hazard_cnn.check_setup            # every part. Stop the detector first
    .venv/bin/python -m fire_hazard_cnn.check_setup --running  # is the detector watching?
    .venv/bin/python -m fire_hazard_cnn.check_setup --devices  # which devices have a pin in .env?

It takes one picture with the camera and asks Telegram for the bot's name, but
sends no messages and raises no alarm.
"""

from __future__ import annotations

import argparse
import importlib.util
import statistics
import tempfile
import time
from collections.abc import Callable
from contextlib import closing

import cv2

from fire_hazard_cnn.contract import DEVICES
from fire_hazard_cnn.detector import Model, cpu_temperature
from fire_hazard_cnn.settings import PROJECT_DIR, SettingsError, load_pins, load_secrets, load_settings
from fire_hazard_cnn.telegram import Telegram
from fire_hazard_cnn.video import iter_live

PICTURES = PROJECT_DIR / "data/d-fire/data/test/images"
# What the model finds in them on the Mac, at a confidence of 0.30.
EXPECTED = {
    "AoF07722": {"fire", "smoke"},
    "AoF07776": {"fire"},
    "AoF07830": {"smoke"},
    "AoF06723": set(),
}
CAMERA_WAIT_S = 20.0
START_WAIT_S = 120.0  # a Pi needs a while to load the model


class CheckFailed(Exception):
    pass


def check_settings() -> str:
    settings, secrets = load_settings(), load_secrets()
    return f"camera {settings.camera_name!r}, {len(secrets.allowed_user_ids)} Telegram user(s)"


def check_pins() -> str:
    """Doesn't switch anything, or this would sound the siren and open the water."""
    pins = load_pins()
    if (pins.siren or pins.water) and importlib.util.find_spec("gpiozero") is None:
        raise CheckFailed("the GPIO software is missing. Run: sudo apt install -y python3-gpiozero python3-lgpio")
    return ", ".join(f"{name} on GPIO {pin.number}" if pin else f"{name} has no pin, so it stays off"
                     for name, pin in (("siren", pins.siren), ("water", pins.water)))


def check_folders() -> str:
    settings = load_settings()
    for folder in (settings.data_dir, settings.live_dir):
        folder.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryFile(dir=folder) as f:
            f.write(b"test")
    return f"{settings.data_dir} and {settings.live_dir}"


def check_model() -> str:
    model = Model(load_settings().model_path, {"fire": 0.30, "smoke": 0.30})
    took_ms = []
    for name, expected in EXPECTED.items():
        picture = cv2.imread(str(PICTURES / f"{name}.jpg"))
        if picture is None:
            raise CheckFailed(f"the test picture {name}.jpg is missing. Copy the project with deploy/to_pi.sh")
        for _ in range(5):
            started = time.perf_counter()
            found = {d.cls_name for d in model(picture)}
            took_ms.append(1000 * (time.perf_counter() - started))
        if found != expected:
            raise CheckFailed(f"found {found or 'nothing'} in {name}.jpg, but on the Mac {expected or 'nothing'}")
    return f"finds the same as on the Mac, {statistics.median(took_ms):.0f} ms a picture"


def check_camera() -> str:
    source = load_settings().camera_source
    give_up_at = time.monotonic() + CAMERA_WAIT_S
    with closing(iter_live(source, fps=5)) as frames:
        for _, frame in frames:
            if frame is not None:
                return f"{source}, {frame.shape[1]}x{frame.shape[0]}"
            if time.monotonic() > give_up_at:
                raise CheckFailed(f"no picture from {source}. Is another program using it, or is the cable loose?")
    raise CheckFailed(f"{source} stopped")


def check_telegram() -> str:
    return f"@{Telegram(load_secrets().bot_token).get_name()}"


CHECKS: dict[str, Callable[[], str]] = {
    "settings": check_settings,
    "pins": check_pins,
    "folders": check_folders,
    "model": check_model,
    "camera": check_camera,
    "telegram": check_telegram,
}


def check_running() -> str:
    shared = load_settings().shared_files()
    started = time.monotonic()
    while True:
        # Not just whether the state is fresh: it could be from just before a restart.
        writing = shared.detector_is_running()
        state = shared.read_state()
        if writing and state is not None and state.camera_ok:
            temp = f", CPU {state.cpu_temp_c:.0f} °C" if state.cpu_temp_c else ""
            return f"the detector is watching{temp}"
        if time.monotonic() - started > START_WAIT_S:
            raise CheckFailed("the detector runs, but the camera is lost" if writing else
                              "the detector isn't watching. See why: journalctl -n 50 --user-unit fire-detector")
        time.sleep(1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Check that everything works on this computer.")
    parser.add_argument("--running", action="store_true", help="only check that the detector is watching")
    parser.add_argument("--devices", action="store_true", help="only say which devices have a pin in .env")
    args = parser.parse_args()
    if args.devices:
        try:
            pins = load_pins()
        except SettingsError as e:
            raise SystemExit(str(e)) from None
        print(" ".join(device for device in DEVICES if getattr(pins, device)))
        return
    if args.running:
        try:
            print(f"\nOK      running: {check_running()}")
        except CheckFailed as e:
            raise SystemExit(f"\nNOT OK  running: {e}") from None
        return

    failed = []
    results = []
    for name, check in CHECKS.items():
        try:
            results.append(f"OK      {name}: {check()}")
        except Exception as e:  # one broken part shouldn't hide the state of the others
            failed.append(name)
            results.append(f"NOT OK  {name}: {e or type(e).__name__}")
    temp = cpu_temperature()

    # At the end, because the model and the camera print lines of their own.
    print("\n" + "\n".join(results))
    print(f"        clock: {time.strftime('%H:%M, %d %b %Y, %Z')}" + (f"\n        CPU: {temp:.0f} °C" if temp else ""))
    print(f"\n{'Not ready: ' + ', '.join(failed) if failed else 'Everything works.'}")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
