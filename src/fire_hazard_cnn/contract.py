"""The files that the detector, notifier, HomeKit, siren and water programs share.

Each program runs on its own, and they talk only through these files. Use
``SharedFiles`` for every read and write, so the format lives in one place.

    live_dir (in memory: small files rewritten all the time)
        state.json            detector -> everyone
        latest.jpg            detector -> HomeKit
        siren.json            siren    -> HomeKit, notifier
        water.json            water    -> HomeKit, notifier
        requests/<id>.json    HomeKit, notifier -> siren, water

    data_dir (on disk: must survive a restart)
        alarms/<id>.json      detector -> notifier
        alarms/<id>.jpg       detector -> notifier
        labels.jsonl          notifier -> trial review, retraining

Rules:
  * A file is written under a temporary name and then renamed, so a reader
    never sees half a file.
  * Ages use the monotonic clock. A Raspberry Pi 4 has no battery-backed clock,
    so its date can jump after boot, which would make fresh files look old.
  * This module needs only the standard library, so the small programs don't
    have to load the camera or AI packages.
"""

from __future__ import annotations

import json
import logging
import os
import re
import secrets
import tempfile
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, fields, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TypeVar

log = logging.getLogger(__name__)

VERSION = 1  # raise this when a change would break programs that use the old format

STATUS_MAX_AGE_S = 10.0  # a status older than this means its program has failed
REQUEST_MAX_AGE_S = 5.0  # a request older than this is ignored (except "stop the water")

KINDS = ("fire", "smoke")
DEVICES = ("siren", "water")
LABELS = ("false_alarm", "real_fire")
SIREN_REASONS = ("alarm", "switch", "silenced")

_ID = re.compile(r"[0-9A-Za-z-]{1,40}")


class ContractError(ValueError):
    """A shared file, or a value meant for one, breaks the agreed format."""


# --------------------------------------------------------------------------- checks

def _require(ok: bool, message: str) -> None:
    if not ok:
        raise ContractError(message)


def _check_id(value: Any) -> None:
    # Ids become file names and come back from Telegram buttons, so anything
    # that could point to another folder (such as "../") must be refused.
    _require(isinstance(value, str) and _ID.fullmatch(value) is not None, f"bad id: {value!r}")


def _check_bool(name: str, value: Any) -> None:
    # Strict on purpose: the text "false" counts as true in Python, and a
    # request like that would open the valve.
    _require(isinstance(value, bool), f"{name} must be true or false, got {value!r}")


# --------------------------------------------------------------------------- what the files hold

@dataclass(frozen=True, kw_only=True)
class _Status:
    """Fields shared by the status files. Both are filled in when it is written."""

    updated_at: float = 0.0    # date and time, for people (seconds since 1970)
    updated_mono: float = 0.0  # monotonic clock, for working out the age


@dataclass(frozen=True, kw_only=True)
class DetectorState(_Status):
    """state.json"""

    alarm_id: str | None = None        # the alarm going on now, or None
    kinds: tuple[str, ...] = ()        # what is being seen: "fire", "smoke" or both
    alarm_started_at: float | None = None
    camera_ok: bool = True
    cpu_temp_c: float | None = None

    @property
    def alarm_on(self) -> bool:
        return self.alarm_id is not None

    def __post_init__(self) -> None:
        object.__setattr__(self, "kinds", tuple(self.kinds))  # JSON gives a list
        _check_bool("camera_ok", self.camera_ok)
        _require(set(self.kinds) <= set(KINDS), f"bad kinds: {self.kinds}")
        if self.alarm_id is not None:
            _check_id(self.alarm_id)
            _require(bool(self.kinds), "an alarm needs at least one kind")


@dataclass(frozen=True, kw_only=True)
class SirenStatus(_Status):
    """siren.json"""

    sounding: bool
    reason: str | None = None  # "alarm", "switch" or "silenced"
    silenced_by: str | None = None

    def __post_init__(self) -> None:
        _check_bool("sounding", self.sounding)
        _require(self.reason is None or self.reason in SIREN_REASONS, f"bad reason: {self.reason!r}")


@dataclass(frozen=True, kw_only=True)
class WaterStatus(_Status):
    """water.json"""

    is_open: bool
    opened_by: str | None = None
    seconds_left: float | None = None
    fault: str | None = None  # what went wrong, in words, or None

    def __post_init__(self) -> None:
        _check_bool("is_open", self.is_open)


@dataclass(frozen=True, kw_only=True)
class Alarm:
    """alarms/<id>.json. Written once and never changed."""

    id: str
    camera: str
    kind: str
    confidence: float
    started_at: float
    snapshot: str | None = None  # file name of the photo. None if it could not be saved

    def __post_init__(self) -> None:
        _check_id(self.id)
        _require(self.kind in KINDS, f"bad kind: {self.kind!r}")
        _require(self.snapshot in (None, f"{self.id}.jpg"), f"bad snapshot name: {self.snapshot!r}")


@dataclass(frozen=True, kw_only=True)
class Request:
    """requests/<id>.json. Asks for the siren or the water to go on or off."""

    device: str
    on: bool
    by: str  # who asked, for the messages: "Home app", or a Telegram name
    id: str = field(default_factory=lambda: secrets.token_hex(6))
    created_at: float = 0.0
    created_mono: float = 0.0

    def __post_init__(self) -> None:
        _check_id(self.id)
        _check_bool("on", self.on)
        _require(self.device in DEVICES, f"bad device: {self.device!r}")

    @property
    def stops_water(self) -> bool:
        return self.device == "water" and not self.on


@dataclass(frozen=True, kw_only=True)
class Label:
    """One line of labels.jsonl."""

    alarm_id: str
    label: str
    by: str
    at: float

    def __post_init__(self) -> None:
        _check_id(self.alarm_id)
        _require(self.label in LABELS, f"bad label: {self.label!r}")


T = TypeVar("T")
S = TypeVar("S", bound=_Status)


def new_alarm_id(now: float | None = None) -> str:
    """Such as '20261224-091500-3f9a1c' (UTC): sorts by time and stays unique if the clock jumps."""
    stamp = datetime.fromtimestamp(time.time() if now is None else now, UTC)
    return f"{stamp:%Y%m%d-%H%M%S}-{secrets.token_hex(3)}"


# --------------------------------------------------------------------------- turning them into text and back

def _encode(item: Any) -> str:
    try:
        return json.dumps({"version": VERSION, **asdict(item)}, allow_nan=False)
    except (TypeError, ValueError) as e:
        raise ContractError(f"cannot write {type(item).__name__}: {e}") from e


def _decode(cls: type[T], text: str | bytes) -> T:
    try:
        raw = json.loads(text)
    except ValueError as e:
        raise ContractError(f"not valid JSON: {e}") from e
    _require(isinstance(raw, dict), "expected a JSON object")
    _require(raw.get("version") == VERSION, f"version {raw.get('version')!r}, expected {VERSION}")
    known = {f.name for f in fields(cls)}  # fields added later are ignored
    try:
        return cls(**{k: v for k, v in raw.items() if k in known})
    except TypeError as e:  # a field is missing or has the wrong type
        raise ContractError(f"bad {cls.__name__}: {e}") from e


def _write_file(path: Path, data: bytes, durable: bool) -> None:
    """Write under a temporary name, then rename. ``durable`` also survives a power cut."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            if durable:
                f.flush()
                os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    if durable:
        folder = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(folder)
        finally:
            os.close(folder)


# --------------------------------------------------------------------------- reading and writing

class SharedFiles:
    """Reads and writes every shared file. Each program makes one of these."""

    def __init__(
        self,
        data_dir: str | Path,
        live_dir: str | Path,
        clock: Callable[[], float] = time.time,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self.alarms_dir = Path(data_dir) / "alarms"
        self.labels_path = Path(data_dir) / "labels.jsonl"
        self.state_path = Path(live_dir) / "state.json"
        self.latest_path = Path(live_dir) / "latest.jpg"
        self.siren_path = Path(live_dir) / "siren.json"
        self.water_path = Path(live_dir) / "water.json"
        self.requests_dir = Path(live_dir) / "requests"
        self._clock = clock
        self._monotonic = monotonic

    # status files ----------------------------------------------------------

    def write_state(self, state: DetectorState) -> None:
        self._write_status(self.state_path, state)

    def read_state(self) -> DetectorState | None:
        return self._read_status(self.state_path, DetectorState)

    def write_siren(self, status: SirenStatus) -> None:
        self._write_status(self.siren_path, status)

    def read_siren(self) -> SirenStatus | None:
        return self._read_status(self.siren_path, SirenStatus)

    def write_water(self, status: WaterStatus) -> None:
        self._write_status(self.water_path, status)

    def read_water(self) -> WaterStatus | None:
        return self._read_status(self.water_path, WaterStatus)

    def is_fresh(self, status: _Status | None, max_age_s: float = STATUS_MAX_AGE_S) -> bool:
        """False if the program that writes this status has stopped, or never started."""
        return status is not None and self._is_recent(status.updated_mono, max_age_s)

    def detector_is_running(self, sleep: Callable[[float], None] = time.sleep) -> bool:
        """True if something keeps writing state.json. Two detectors would overwrite each other.

        A state that is only recent isn't enough: it may be left from the last run.
        """
        before = self.read_state()
        if not self.is_fresh(before):
            return False
        sleep(2.5)  # it is written every second
        after = self.read_state()
        return after is not None and after.updated_mono != before.updated_mono

    def _write_status(self, path: Path, status: _Status) -> None:
        stamped = replace(status, updated_at=self._clock(), updated_mono=self._monotonic())
        _write_file(path, _encode(stamped).encode(), durable=False)

    def _read_status(self, path: Path, cls: type[S]) -> S | None:
        """None if the file is missing or unreadable: both mean the program isn't working."""
        try:
            return _decode(cls, path.read_bytes())
        except FileNotFoundError:
            return None
        except ContractError as e:
            log.warning("ignoring %s: %s", path, e)
            return None

    def _is_recent(self, mono: float, max_age_s: float) -> bool:
        # A negative age means the file was left over from before a restart.
        return 0 <= self._monotonic() - mono <= max_age_s

    # newest camera frame ---------------------------------------------------

    def write_latest(self, jpeg: bytes) -> None:
        _write_file(self.latest_path, jpeg, durable=False)

    def read_latest(self) -> bytes | None:
        try:
            return self.latest_path.read_bytes()
        except FileNotFoundError:
            return None

    # alarms ----------------------------------------------------------------

    def write_alarm(self, alarm: Alarm, jpeg: bytes | None = None) -> Alarm:
        """Save an alarm and its photo. The alarm is still saved if the photo can't be."""
        path = self.alarms_dir / f"{alarm.id}.json"
        if path.exists():
            raise FileExistsError(f"alarm {alarm.id} is already written")
        snapshot = None
        if jpeg is not None:
            # The photo goes first, so whoever finds the alarm also finds its photo.
            try:
                _write_file(self.snapshot_path(alarm.id), jpeg, durable=True)
                snapshot = f"{alarm.id}.jpg"
            except OSError:
                log.exception("could not save the photo for alarm %s", alarm.id)
        saved = replace(alarm, snapshot=snapshot)
        _write_file(path, _encode(saved).encode(), durable=True)
        return saved

    def list_alarm_ids(self) -> list[str]:
        """Oldest first."""
        return sorted(p.stem for p in self.alarms_dir.glob("*.json") if _ID.fullmatch(p.stem))

    def read_alarm(self, alarm_id: str) -> Alarm:
        _check_id(alarm_id)
        return _decode(Alarm, (self.alarms_dir / f"{alarm_id}.json").read_bytes())

    def snapshot_path(self, alarm_id: str) -> Path:
        _check_id(alarm_id)
        return self.alarms_dir / f"{alarm_id}.jpg"

    # requests --------------------------------------------------------------

    def send_request(self, device: str, on: bool, by: str) -> Request:
        request = Request(device=device, on=on, by=by,
                          created_at=self._clock(), created_mono=self._monotonic())
        _write_file(self.requests_dir / f"{request.id}.json", _encode(request).encode(), durable=False)
        return request

    def take_requests(self, device: str) -> list[Request]:
        """Requests to act on now, oldest first. Each one is returned only once.

        Only the program that owns ``device`` may call this. Old requests are
        dropped, so a delayed "open the water" can't act later. "Stop the
        water" always counts, however old it is.
        """
        _require(device in DEVICES, f"bad device: {device!r}")
        taken = []
        for path in self.requests_dir.glob("*.json"):
            try:
                request = _decode(Request, path.read_bytes())
            except FileNotFoundError:
                continue  # the other program just took one of its own
            except ContractError as e:
                log.warning("dropping request %s: %s", path.name, e)
                path.unlink(missing_ok=True)
                continue
            if request.device != device:
                continue
            path.unlink(missing_ok=True)
            if request.stops_water or self._is_recent(request.created_mono, REQUEST_MAX_AGE_S):
                taken.append(request)
            else:
                log.warning("dropping an old request: %s", request)
        return sorted(taken, key=lambda r: (r.created_mono, not r.on))  # at the same moment, off comes last and wins

    # labels ----------------------------------------------------------------

    def add_label(self, alarm_id: str, label: str, by: str) -> Label:
        item = Label(alarm_id=alarm_id, label=label, by=by, at=self._clock())
        self.labels_path.parent.mkdir(parents=True, exist_ok=True)
        with self.labels_path.open("a+b") as f:
            # After a power cut the last line can be cut short. Start a new line
            # so that this label isn't joined onto it.
            if f.tell() > 0:
                f.seek(-1, os.SEEK_END)
                if f.read(1) != b"\n":
                    f.write(b"\n")
            f.write(_encode(item).encode() + b"\n")
            f.flush()
            os.fsync(f.fileno())
        return item

    def read_labels(self) -> dict[str, Label]:
        """The latest label for each alarm, so changing your mind works."""
        try:
            lines = self.labels_path.read_bytes().splitlines()
        except FileNotFoundError:
            return {}
        latest = {}
        for number, line in enumerate(lines, 1):
            try:
                item = _decode(Label, line)
            except ContractError as e:
                log.warning("skipping line %d of %s: %s", number, self.labels_path, e)
                continue
            latest[item.alarm_id] = item
        return latest
