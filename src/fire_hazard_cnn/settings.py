"""Loads settings.toml (in git), secrets.toml (never in git) and .env (the GPIO pins, not in git).

    settings = load_settings()
    settings.fire_confidence

    secrets = load_secrets()   # only the notifier needs this
    pins = load_pins()         # only the siren and the water need this

The files are in the project folder. Check them with:

    uv run python -m fire_hazard_cnn.settings
"""

from __future__ import annotations

import logging
import os
import re
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fire_hazard_cnn.contract import SharedFiles

log = logging.getLogger(__name__)

PROJECT_DIR = Path(__file__).resolve().parents[2]
SETTINGS_PATH = PROJECT_DIR / "settings.toml"
SECRETS_PATH = PROJECT_DIR / "secrets.toml"
ENV_PATH = PROJECT_DIR / ".env"

# Where the fake detector writes, far from the real one.
FAKE_DATA_DIR = PROJECT_DIR / "runs/fake/data"
FAKE_LIVE_DIR = PROJECT_DIR / "runs/fake/live"

MEMORY_DIR = Path("/dev/shm")  # a folder kept in memory. Linux has it, macOS doesn't

# While a Pi starts, before any program runs, it holds each GPIO pin high or low. A
# device must be off then, so which pins it can use depends on how it switches on.
# GPIO 0 and 1 are for add-on boards, and 14 and 15 for the serial port.
PINS_ON_AT_HIGH = frozenset(range(9, 28)) - {14, 15}
PINS_ON_AT_LOW = frozenset(range(2, 9))

_TOKEN = re.compile(r"[0-9]+:[A-Za-z0-9_-]{30,}")


class SettingsError(ValueError):
    """A settings file is missing or wrong. The message says what to fix, and never shows a secret."""


@dataclass(frozen=True)
class Settings:
    camera_name: str
    camera_source: str
    model_path: Path
    fire_confidence: float
    smoke_confidence: float
    frames_per_second: float
    data_dir: Path
    live_dir: Path

    def shared_files(self) -> SharedFiles:
        return SharedFiles(self.data_dir, self.live_dir)


@dataclass(frozen=True)
class Secrets:
    bot_token: str = field(repr=False)  # so that printing or logging this object can't leak it
    allowed_user_ids: tuple[int, ...]


@dataclass(frozen=True)
class Pin:
    number: int  # GPIO number (BCM), not the position on the header
    active_high: bool  # whether the device switches on at high, or at low


@dataclass(frozen=True)
class Pins:
    """None for a device that isn't connected."""

    siren: Pin | None
    water: Pin | None


# --------------------------------------------------------------------------- reading and checking

class _Table:
    """One [section] of a file. Remembers what was read, so that typing mistakes are reported."""

    def __init__(self, file: Path, name: str, values: Any) -> None:
        if not isinstance(values, dict):
            raise SettingsError(f"{file.name}: [{name}] is missing")
        self._file, self._name, self._values = file, name, dict(values)

    def error(self, key: str, problem: str) -> SettingsError:
        return SettingsError(f"{self._file.name}: {key} in [{self._name}] {problem}")

    def take(self, key: str, default: Any = None) -> Any:
        if key not in self._values and default is None:
            raise self.error(key, "is missing")
        return self._values.pop(key, default)

    def text(self, key: str) -> str:
        value = self.take(key)
        if not isinstance(value, str) or not value.strip():
            raise self.error(key, "must be text in quotes, and not empty")
        return value

    def confidence(self, key: str) -> float:
        value = self.take(key)
        if not isinstance(value, int | float) or not 0 < value < 1:
            raise self.error(key, f"must be a number between 0 and 1, got {value!r}")
        return float(value)

    def frame_rate(self, key: str) -> float:
        value = self.take(key)
        if isinstance(value, bool) or not isinstance(value, int | float) or not 1 <= value <= 30:
            raise self.error(key, f"must be a number from 1 to 30, got {value!r}")
        return float(value)

    def folder(self, key: str, default: Path | None = None) -> Path:
        if default is not None and key not in self._values:
            return default
        return self._file.parent / Path(self.text(key)).expanduser()  # a full path replaces the parent

    def done(self) -> None:
        if self._values:
            raise self.error(", ".join(self._values), "is not a setting. Is it a typing mistake?")


def _read(path: Path, sections: tuple[str, ...], if_missing: str) -> list[_Table]:
    try:
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise SettingsError(f"{path} doesn't exist. {if_missing}") from None
    except ValueError as e:  # not TOML, or not text. Gives the line, not what is on it
        raise SettingsError(f"{path.name}: {e}") from None
    unknown = set(raw) - set(sections)
    if unknown:
        raise SettingsError(f"{path.name}: {', '.join(sorted(unknown))} doesn't belong in this file")
    return [_Table(path, name, raw.get(name)) for name in sections]


def load_settings(path: Path = SETTINGS_PATH) -> Settings:
    path = Path(path).resolve()
    camera, detector, paths = tables = _read(path, ("camera", "detector", "paths"),
                                             "It is part of the project, so get it back from git.")
    in_memory = MEMORY_DIR / "fire-hazard"
    settings = Settings(
        camera_name=camera.text("name"),
        camera_source=camera.text("source"),
        model_path=detector.folder("model"),
        fire_confidence=detector.confidence("fire_confidence"),
        smoke_confidence=detector.confidence("smoke_confidence"),
        frames_per_second=detector.frame_rate("frames_per_second"),
        data_dir=paths.folder("data_dir"),
        live_dir=paths.folder("live_dir", in_memory if MEMORY_DIR.is_dir() else path.parent / "runs/detector/live"),
    )
    for table in tables:
        table.done()
    return settings


def load_secrets(path: Path = SECRETS_PATH) -> Secrets:
    path = Path(path).resolve()
    [telegram] = _read(path, ("telegram",), "Copy secrets.example.toml to secrets.toml and fill it in.")
    token = telegram.take("bot_token")
    if not isinstance(token, str) or not _TOKEN.fullmatch(token):
        raise telegram.error("bot_token", "is empty or incomplete. Copy the whole token from @BotFather")
    ids = telegram.take("allowed_user_ids")
    if not isinstance(ids, list) or not ids or any(type(i) is not int or i <= 0 for i in ids):
        raise telegram.error("allowed_user_ids", "must be a list of Telegram user IDs without quotes, "
                                                 "such as [123456789]")
    if int(token.split(":")[0]) in ids:  # an easy mix-up, and then no alarm would ever arrive
        raise telegram.error("allowed_user_ids", "has the bot's own ID. Put yours there: "
                                                 "message @userinfobot in Telegram to see it")
    telegram.done()
    if path.stat().st_mode & 0o077:
        # Only a warning: a fire alarm shouldn't stay silent because of this.
        log.warning("other users of this computer can read %s. Fix it with: chmod 600 %s", path.name, path.name)
    return Secrets(bot_token=token, allowed_user_ids=tuple(ids))


def _read_env(path: Path) -> dict[str, str]:
    """The NAME=value lines of a .env file. No file is the same as an empty one."""
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return {}
    values = {}
    for number, line in enumerate(lines, 1):
        line = line.split("#")[0].strip().removeprefix("export ")
        if not line:
            continue
        name, equals, value = line.partition("=")
        if not equals:
            raise SettingsError(f"{path.name}: line {number} isn't NAME=value")
        values[name.strip()] = value.strip().strip("\"'")
    return values


def _pin(values: Mapping[str, str], device: str) -> Pin | None:
    name = f"{device}_GPIO_PIN"
    number, active = values.get(name, ""), values.get(f"{device}_GPIO_ACTIVE", "") or "high"
    if active.lower() not in ("high", "low"):
        raise SettingsError(f".env: {device}_GPIO_ACTIVE must be high or low, got {active!r}")
    if not number:
        return None
    active_high = active.lower() == "high"
    allowed = PINS_ON_AT_HIGH if active_high else PINS_ON_AT_LOW
    if not number.isascii() or not number.isdigit() or int(number) not in allowed:
        raise SettingsError(f".env: {name} is {number!r}, but a device that switches on at {active.lower()} needs one "
                            f"of {', '.join(map(str, sorted(allowed)))}. With any other pin it could switch on while "
                            "the Pi starts")
    return Pin(int(number), active_high)


def load_pins(path: Path = ENV_PATH, environ: Mapping[str, str] = os.environ) -> Pins:
    """From .env, unless the program was started with the same names set, which then win."""
    known = {f"{device}_GPIO_{part}" for device in ("SIREN", "WATER") for part in ("PIN", "ACTIVE")}
    values = _read_env(path)
    # Without this, a typing mistake would quietly give a siren that only pretends.
    unknown = [name for name in values if name.startswith(("SIREN", "WATER")) and name not in known]
    if unknown:
        raise SettingsError(f".env: {', '.join(unknown)} is not a setting. Is it a typing mistake?")
    values |= {name: environ[name] for name in known if name in environ}
    pins = Pins(siren=_pin(values, "SIREN"), water=_pin(values, "WATER"))
    if pins.siren and pins.water and pins.siren.number == pins.water.number:
        raise SettingsError(f".env: the siren and the water are both on GPIO {pins.siren.number}")
    return pins


# --------------------------------------------------------------------------- checking by hand

def main() -> None:
    logging.basicConfig(format="warning: %(message)s")
    failed = False
    try:
        settings = load_settings()
    except SettingsError as e:
        failed = True
        print(f"settings.toml  NOT OK: {e}")
    else:
        print("settings.toml  OK")
        print(f"  camera name       {settings.camera_name}")
        print(f"  camera source     {settings.camera_source}")
        print(f"  model             {settings.model_path}{'' if settings.model_path.exists() else '  (NOT FOUND)'}")
        print(f"  fire confidence   {settings.fire_confidence}")
        print(f"  smoke confidence  {settings.smoke_confidence}")
        print(f"  frames a second   {settings.frames_per_second:g}")
        print(f"  data folder       {settings.data_dir}")
        print(f"  live folder       {settings.live_dir}")
    try:
        secrets = load_secrets()
    except SettingsError as e:
        failed = True
        print(f"secrets.toml   NOT OK: {e}")
    else:
        print("secrets.toml   OK")
        print("  bot token         set (not shown)")
        print(f"  allowed user IDs  {len(secrets.allowed_user_ids)}")
    try:
        pins = load_pins()
    except SettingsError as e:
        failed = True
        print(f".env           NOT OK: {e}")
    else:
        print(f".env           {'OK' if ENV_PATH.exists() else 'not there, so the siren and the water only pretend'}")
        for name, pin in (("siren", pins.siren), ("water", pins.water)):
            where = f"GPIO {pin.number}, on at {'high' if pin.active_high else 'low'}" if pin else "no pin, only pretends"
            print(f"  {name:16}  {where}")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
