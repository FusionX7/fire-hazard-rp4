"""Tests for the shared files. Every file on the tracker's Shared files tab is written and read here."""

import subprocess
import sys
import threading

import pytest

from fire_hazard_cnn import contract
from fire_hazard_cnn.contract import (
    Alarm,
    ContractError,
    DetectorState,
    SharedFiles,
    SirenStatus,
    WaterStatus,
    new_alarm_id,
)


class Clock:
    """A clock that the test moves by hand."""

    def __init__(self, now: float):
        self.now = now

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def mono():
    return Clock(1000.0)


@pytest.fixture
def shared(tmp_path, mono):
    return SharedFiles(tmp_path / "data", tmp_path / "live", clock=Clock(1_800_000_000.0), monotonic=mono)


def make_alarm(**changes):
    values = {"camera": "kitchen", "kind": "fire", "confidence": 0.61, "started_at": 1_800_000_000.0}
    return Alarm(**{"id": new_alarm_id(), **values, **changes})


# --- every shared file: write it, then read it back -------------------------------


def test_state(shared):
    shared.write_state(DetectorState(alarm_id="a1", kinds=("fire", "smoke"), alarm_started_at=5.0, cpu_temp_c=61.5))
    state = shared.read_state()
    assert state.alarm_on and state.alarm_id == "a1" and state.kinds == ("fire", "smoke")
    assert state.camera_ok and state.cpu_temp_c == 61.5 and state.alarm_started_at == 5.0
    assert (state.updated_at, state.updated_mono) == (1_800_000_000.0, 1000.0)


def test_latest_frame(shared):
    assert shared.read_latest() is None
    shared.write_latest(b"jpeg one")
    shared.write_latest(b"jpeg two")
    assert shared.read_latest() == b"jpeg two"


def test_alarm_and_photo(shared):
    saved = shared.write_alarm(make_alarm(), b"photo")
    assert shared.list_alarm_ids() == [saved.id]
    assert shared.read_alarm(saved.id) == saved
    assert saved.snapshot == f"{saved.id}.jpg"
    assert shared.snapshot_path(saved.id).read_bytes() == b"photo"


def test_requests(shared):
    shared.send_request("siren", on=False, by="Home app")
    assert shared.take_requests("water") == []  # not for the water program, and left in place
    [request] = shared.take_requests("siren")
    assert (request.device, request.on, request.by) == ("siren", False, "Home app")
    assert shared.take_requests("siren") == []  # only acted on once


def test_siren(shared):
    shared.write_siren(SirenStatus(sounding=True, reason="alarm"))
    status = shared.read_siren()
    assert status.sounding and status.reason == "alarm"


def test_water(shared):
    shared.write_water(WaterStatus(is_open=True, opened_by="Nhu", seconds_left=12.5))
    status = shared.read_water()
    assert status.is_open and status.opened_by == "Nhu" and status.seconds_left == 12.5 and status.fault is None


def test_labels_keep_the_latest_answer(shared):
    assert shared.read_labels() == {}
    shared.add_label("a1", "real_fire", "Nhu")
    shared.add_label("a2", "real_fire", "Nhu")
    shared.add_label("a1", "false_alarm", "Nhu")
    assert {k: v.label for k, v in shared.read_labels().items()} == {"a1": "false_alarm", "a2": "real_fire"}
    assert len(shared.labels_path.read_text().splitlines()) == 3  # nothing is overwritten


# --- knowing when a program has failed --------------------------------------------


def test_status_goes_stale_after_ten_seconds(shared, mono):
    assert not shared.is_fresh(shared.read_state())  # never started
    shared.write_state(DetectorState())
    mono.now += 10
    assert shared.is_fresh(shared.read_state())
    mono.now += 0.1
    assert not shared.is_fresh(shared.read_state())


def test_status_from_before_a_restart_is_stale(shared, mono):
    shared.write_state(DetectorState())
    mono.now = 3.0  # the monotonic clock starts again at boot
    assert not shared.is_fresh(shared.read_state())


def test_a_jump_in_the_date_does_not_matter(tmp_path):
    clock = Clock(0.0)  # a Pi that has just booted and thinks it is 1970
    shared = SharedFiles(tmp_path, tmp_path, clock=clock)
    shared.write_state(DetectorState())
    clock.now = 1_800_000_000.0
    assert shared.is_fresh(shared.read_state())


def test_the_age_is_right_between_two_programs(tmp_path):
    code = (
        "import sys; from fire_hazard_cnn.contract import *; "
        "SharedFiles(sys.argv[1], sys.argv[1]).write_state(DetectorState())"
    )
    subprocess.run([sys.executable, "-c", code, str(tmp_path)], check=True)
    shared = SharedFiles(tmp_path, tmp_path)
    assert shared.is_fresh(shared.read_state())


@pytest.mark.parametrize("text", ["", "{", "[]", "{}", '{"version": 2}', '{"version": 1, "camera_ok": "false"}'])
def test_an_unreadable_status_counts_as_failed(shared, text):
    shared.write_state(DetectorState())
    shared.state_path.write_text(text)
    assert shared.read_state() is None


def test_fields_added_later_are_ignored(shared):
    shared.siren_path.parent.mkdir(parents=True)
    shared.siren_path.write_text('{"version": 1, "sounding": false, "volume": 7}')
    assert shared.read_siren().sounding is False


# --- requests: the safety rules ---------------------------------------------------


def test_an_old_request_to_open_the_water_is_dropped(shared, mono):
    shared.send_request("water", on=True, by="Nhu")
    mono.now += 5.1
    assert shared.take_requests("water") == []
    mono.now -= 5.1
    assert shared.take_requests("water") == []  # gone for good, not waiting


def test_an_old_request_to_stop_the_water_still_counts(shared, mono):
    shared.send_request("water", on=False, by="Nhu")
    mono.now += 3600
    assert [r.on for r in shared.take_requests("water")] == [False]


def test_requests_come_oldest_first(shared, mono):
    for on in (True, False, True, False):
        shared.send_request("water", on=on, by="Nhu")
        mono.now += 0.5
    assert [r.on for r in shared.take_requests("water")] == [True, False, True, False]


def test_off_wins_when_requests_come_at_the_same_moment(shared):
    for _ in range(10):  # the files have random names, so their order says nothing
        shared.send_request("water", on=False, by="Bob")
        shared.send_request("water", on=True, by="Nhu")
        assert [r.on for r in shared.take_requests("water")] == [True, False]


def test_a_broken_request_is_dropped_without_blocking_others(shared):
    shared.send_request("water", on=False, by="Nhu")
    bad = shared.requests_dir / "bad.json"
    bad.write_text('{"version": 1, "id": "bad", "device": "water", "on": "false", "by": "x", "created_mono": 1000.0}')
    assert [r.on for r in shared.take_requests("water")] == [False]
    assert not bad.exists()


# --- alarms and labels: nothing gets lost -----------------------------------------


def test_an_alarm_is_never_overwritten(shared):
    alarm = shared.write_alarm(make_alarm(), b"first")
    with pytest.raises(FileExistsError):
        shared.write_alarm(alarm, b"second")
    assert shared.snapshot_path(alarm.id).read_bytes() == b"first"


def test_an_alarm_is_saved_even_if_its_photo_fails(shared, monkeypatch):
    real = contract._write_file

    def fail_on_photos(path, data, durable):
        if path.suffix == ".jpg":
            raise OSError("disk full")
        real(path, data, durable)

    monkeypatch.setattr(contract, "_write_file", fail_on_photos)
    saved = shared.write_alarm(make_alarm(), b"photo")
    assert saved.snapshot is None
    assert shared.read_alarm(saved.id) == saved


def test_alarm_ids_sort_by_time():
    ids = [new_alarm_id(1_800_000_000 + n) for n in range(5)]
    assert ids == sorted(ids) and len({new_alarm_id(0) for _ in range(100)}) == 100


def test_a_label_line_cut_short_by_a_power_cut(shared):
    shared.add_label("a1", "real_fire", "Nhu")
    with shared.labels_path.open("a") as f:
        f.write('{"version": 1, "alarm_')
    shared.add_label("a2", "false_alarm", "Nhu")
    assert set(shared.read_labels()) == {"a1", "a2"}


# --- bad values are refused -------------------------------------------------------


@pytest.mark.parametrize("bad", ["../secrets", "a/b", "", ".", "a\n", "x" * 41, None])
def test_bad_ids_are_refused(shared, bad):
    with pytest.raises(ContractError):
        shared.read_alarm(bad)
    with pytest.raises(ContractError):
        shared.snapshot_path(bad)
    with pytest.raises(ContractError):
        shared.add_label(bad, "real_fire", "Nhu")


def test_bad_values_are_refused(shared):
    for wrong in (
        lambda: make_alarm(kind="steam"),
        lambda: make_alarm(snapshot="../other.jpg"),
        lambda: DetectorState(alarm_id="a1"),
        lambda: SirenStatus(sounding="false"),
        lambda: shared.send_request("door", on=True, by="Nhu"),
        lambda: shared.send_request("water", on="off", by="Nhu"),
        lambda: shared.add_label("a1", "maybe", "Nhu"),
        lambda: shared.write_state(DetectorState(cpu_temp_c=float("nan"))),
    ):
        with pytest.raises(ContractError):
            wrong()


# --- reading while another program writes -----------------------------------------


def test_a_reader_never_sees_half_a_file(shared):
    frames = [bytes([n]) * 200_000 for n in range(4)]
    stop = threading.Event()

    def write():
        while not stop.is_set():
            for frame in frames:
                shared.write_latest(frame)

    shared.write_latest(frames[0])
    writer = threading.Thread(target=write)
    writer.start()
    try:
        for _ in range(500):
            assert shared.read_latest() in frames
    finally:
        stop.set()
        writer.join()
    assert [p.name for p in shared.latest_path.parent.iterdir()] == ["latest.jpg"]  # no leftovers
