"""The scripts that put the project on the Pi, and the check they end with."""

import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from fire_hazard_cnn import check_setup
from fire_hazard_cnn.alarm import Detection
from fire_hazard_cnn.contract import DetectorState, SharedFiles
from fire_hazard_cnn.settings import PROJECT_DIR, Pin, Pins, SettingsError

PICTURE = np.zeros((720, 1280, 3), np.uint8)


# the check -------------------------------------------------------------------

@pytest.fixture
def working(monkeypatch):
    monkeypatch.setattr(sys, "argv", sys.argv)  # put back afterwards
    """Every part works. Tests then break one."""
    def model(path, confidence):
        found = iter([kinds for kinds in check_setup.EXPECTED.values() for _ in range(5)])
        return lambda picture: [Detection(kind, 0.9, (0, 0, 1, 1)) for kind in next(found)]

    monkeypatch.setattr(check_setup, "check_settings", lambda: "fine")
    monkeypatch.setitem(check_setup.CHECKS, "settings", lambda: "fine")
    monkeypatch.setitem(check_setup.CHECKS, "folders", lambda: "fine")
    monkeypatch.setitem(check_setup.CHECKS, "pins", lambda: "fine")
    monkeypatch.setitem(check_setup.CHECKS, "telegram", lambda: "@test_bot")
    monkeypatch.setattr(check_setup, "Model", model)
    monkeypatch.setattr(check_setup.cv2, "imread", lambda path: PICTURE)
    monkeypatch.setattr(check_setup, "iter_live", lambda source, fps: (frame for frame in [(0.0, None), (1.0, PICTURE)]))
    monkeypatch.setattr(check_setup, "CAMERA_WAIT_S", 5)


def run_check(capsys, *args):
    sys.argv = ["check_setup", *args]
    with pytest.raises(SystemExit) as e:
        check_setup.main()
    return e.value.code, capsys.readouterr().out


def test_all_is_well(working, capsys):
    code, out = run_check(capsys)
    assert code == 0, out
    assert "Everything works." in out
    assert "camera: picam, 1280x720" in out
    assert "NOT OK" not in out


def test_model_that_finds_something_else_is_not_ok(working, monkeypatch, capsys):
    monkeypatch.setattr(check_setup, "Model", lambda path, confidence: lambda picture: [])
    code, out = run_check(capsys)
    assert code == 1
    assert "NOT OK  model: found nothing in AoF07722.jpg" in out
    assert "OK      camera" in out  # the rest is still checked


@pytest.mark.parametrize("frames, words", [
    ([(0.0, None)] * 3, "no picture from picam"),
    ([], "picam stopped"),
])
def test_camera_without_pictures_is_not_ok(working, monkeypatch, capsys, frames, words):
    monkeypatch.setattr(check_setup, "CAMERA_WAIT_S", -1)
    monkeypatch.setattr(check_setup, "iter_live", lambda source, fps: (frame for frame in frames))
    code, out = run_check(capsys)
    assert code == 1
    assert words in out


def test_missing_picture_is_explained(working, monkeypatch, capsys):
    monkeypatch.setattr(check_setup.cv2, "imread", lambda path: None)
    assert "deploy/to_pi.sh" in run_check(capsys)[1]


@pytest.mark.parametrize("pin, installed, words", [
    (None, False, "siren has no pin, so it stays off, water has no pin, so it stays off"),
    (Pin(17, True), True, "siren on GPIO 17, water has no pin, so it stays off"),
    (Pin(17, True), False, None),
])
def test_pins_need_the_gpio_software(monkeypatch, pin, installed, words):
    monkeypatch.setattr(check_setup, "load_pins", lambda: Pins(siren=pin, water=None))
    monkeypatch.setattr(check_setup.importlib.util, "find_spec", lambda name: object() if installed else None)
    if words:
        assert check_setup.check_pins() == words
    else:
        with pytest.raises(check_setup.CheckFailed, match="apt install"):
            check_setup.check_pins()


@pytest.mark.parametrize("siren, water, words", [
    (None, None, ""), (Pin(17, True), None, "siren"), (None, Pin(27, True), "water"),
    (Pin(17, True), Pin(27, True), "siren water")])
def test_names_the_devices_that_have_a_pin(working, monkeypatch, capsys, siren, water, words):
    monkeypatch.setattr(check_setup, "load_pins", lambda: Pins(siren=siren, water=water))
    sys.argv = ["check_setup", "--devices"]
    check_setup.main()
    assert capsys.readouterr().out == f"{words}\n"


def test_mistake_in_the_pins_is_explained(working, monkeypatch):
    def broken():
        raise SettingsError(".env: SIREN_GPIO_PIN must be a number")

    monkeypatch.setattr(check_setup, "load_pins", broken)
    sys.argv = ["check_setup", "--devices"]
    with pytest.raises(SystemExit, match="must be a number"):
        check_setup.main()


class Running:
    """What check_running() sees: whether state.json is being written, and what it says."""

    def __init__(self, monkeypatch, tmp_path, writing, **state):
        shared = SharedFiles(tmp_path, tmp_path)
        shared.write_state(DetectorState(**state))
        monkeypatch.setattr(shared, "detector_is_running", lambda: writing)
        monkeypatch.setattr(check_setup, "load_settings", lambda: SimpleNamespace(shared_files=lambda: shared))
        monkeypatch.setattr(check_setup, "START_WAIT_S", 0)
        monkeypatch.setattr(check_setup.time, "sleep", lambda seconds: None)


def test_running_detector_is_ok(working, monkeypatch, tmp_path, capsys):
    Running(monkeypatch, tmp_path, writing=True, cpu_temp_c=52.4)
    sys.argv = ["check_setup", "--running"]
    check_setup.main()
    assert "OK      running: the detector is watching, CPU 52 °C" in capsys.readouterr().out


@pytest.mark.parametrize("writing, camera_ok, words", [
    (False, True, "isn't watching"),  # the state is fresh, but only left from before a restart
    (True, False, "camera is lost"),
])
def test_detector_that_does_not_watch_is_not_ok(working, monkeypatch, tmp_path, writing, camera_ok, words):
    Running(monkeypatch, tmp_path, writing=writing, camera_ok=camera_ok)
    sys.argv = ["check_setup", "--running"]
    with pytest.raises(SystemExit, match=words):
        check_setup.main()


# copying to the Pi -----------------------------------------------------------

@pytest.fixture
def mac(tmp_path):
    """A copy of the project with stand-ins for the big and secret files, and a pretend ssh."""
    project = tmp_path / "my project"  # with a space, like the real one
    project.mkdir()
    for name in ("deploy", "src"):
        shutil.copytree(PROJECT_DIR / name, project / name)
    (project / "deploy/install.sh").write_text("echo installed >> ran\n")
    for name in ("pyproject.toml", "uv.lock", ".python-version", "README.md", "settings.toml", "secrets.toml",
                 "runs/yolo26n_dfire_int8/weights/best_int8.tflite", "runs/yolo26n_dfire/weights/best.pt",
                 *(f"data/d-fire/data/test/images/{n}.jpg" for n in (*check_setup.EXPECTED, "AoF00001"))):
        path = project / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"stand-in for {name}")
    (project / "src/fire_hazard_cnn/__pycache__").mkdir(exist_ok=True)
    (project / "secrets.toml").chmod(0o600)

    pi = tmp_path / "pi"
    (pi / "fire-hazard/runs/detector/data").mkdir(parents=True)
    (pi / "fire-hazard/runs/detector/data/labels.jsonl").write_text("from the Pi")
    ssh = tmp_path / "bin/ssh"
    ssh.parent.mkdir()
    # Runs the command here, in the pretend Pi's home folder.
    ssh.write_text(f"#!/bin/bash\necho $1 >> '{pi}/asked'\nshift\ncd '{pi}'\nexec bash -c \"$*\"\n")
    ssh.chmod(0o755)

    def to_pi(*args):
        env = {**os.environ, "PATH": f"{ssh.parent}:{os.environ['PATH']}"}
        return subprocess.run([str(project / "deploy/to_pi.sh"), *args], env=env, capture_output=True, text=True,
                              timeout=60, check=False)

    return project, pi, to_pi


def test_copies_what_the_pi_needs_and_nothing_else(mac):
    _, pi, to_pi = mac
    done = to_pi("someone@pi")
    assert done.returncode == 0, done.stderr

    copied = {str(p.relative_to(pi / "fire-hazard")) for p in (pi / "fire-hazard").rglob("*") if p.is_file()}
    assert {"settings.toml", "secrets.toml", "uv.lock", ".python-version", "deploy/install.sh",
            "src/fire_hazard_cnn/detector.py", "runs/yolo26n_dfire_int8/weights/best_int8.tflite",
            *(f"data/d-fire/data/test/images/{name}.jpg" for name in check_setup.EXPECTED)} <= copied
    assert not [name for name in copied if "__pycache__" in name or name.endswith(".pt") or "AoF00001" in name]
    assert (pi / "fire-hazard/secrets.toml").stat().st_mode & 0o777 == 0o600
    assert (pi / "fire-hazard/runs/detector/data/labels.jsonl").read_text() == "from the Pi"
    assert (pi / "ran").read_text() == "installed\n"
    assert (pi / "asked").read_text() == "someone@pi\n"  # one connection, so one password


def test_copies_the_pins_when_there_are_any(mac):
    project, pi, to_pi = mac
    assert to_pi("someone@pi").returncode == 0
    assert not (pi / "fire-hazard/.env").exists()
    (project / ".env").write_text("SIREN_GPIO_PIN=17")
    assert to_pi("someone@pi").returncode == 0
    assert (pi / "fire-hazard/.env").read_text() == "SIREN_GPIO_PIN=17"


def test_says_what_is_missing_before_copying_anything(mac):
    project, pi, to_pi = mac
    (project / "secrets.toml").unlink()
    done = to_pi("someone@pi")
    assert done.returncode == 1
    assert "secrets.toml is missing" in done.stderr
    assert not (pi / "fire-hazard/src").exists()
    assert to_pi().returncode == 2


# installing on the Pi --------------------------------------------------------

@pytest.fixture
def pi(tmp_path):
    """Runs install.sh with stand-ins for the Pi's commands. They write down what they were asked."""
    project = tmp_path / "fire-hazard"
    shutil.copytree(PROJECT_DIR / "deploy", project / "deploy")
    (project / "secrets.toml").write_text("")
    log = tmp_path / "log"
    commands = {
        "uname": "[ $1 = -s ] && echo Linux || echo aarch64",
        "df": "echo Avail; echo 40000000",
        "uv": f"echo uv $1 >> '{log}'; [ ! -e fail-$1 ]",
        "loginctl": f"[ $1 = show-user ] && echo no || echo loginctl $1 >> '{log}'",
        "systemctl": f"""echo systemctl ${{@/--*/}} >> '{log}'
case "$*" in *is-enabled*) [ ! -e switched-off ] ;; *is-active*) [ ! -e keeps-stopping ] ;; esac""",
        "python": "exit 0",
    }
    for name, script in commands.items():
        path = tmp_path / "bin" / name
        path.parent.mkdir(exist_ok=True)
        path.write_text(f"#!/bin/bash\n{script}\n")
        path.chmod(0o755)
    venv_python = project / ".venv/bin/python"
    venv_python.parent.mkdir(parents=True)
    venv_python.write_text(f"#!/bin/bash\necho check $3 >> '{log}'\n"
                           "if [ \"$3\" = --devices ]; then cat devices; exit; fi\n[ ! -e fail-check ]\n")
    venv_python.chmod(0o755)
    (project / ".venv/pyvenv.cfg").write_text("include-system-site-packages = true\n")

    def install(*markers, devices=""):
        (project / "devices").unlink(missing_ok=True)
        if devices is not None:  # None means a mistake in .env
            (project / "devices").write_text(devices)
        for marker in ("fail-sync", "fail-check", "switched-off", "keeps-stopping"):
            (project / marker).unlink(missing_ok=True)
        for marker in markers:
            (project / marker).touch()
        log.write_text("")
        env = {"HOME": str(tmp_path), "PI_PYTHON": str(tmp_path / "bin/python"),
               "PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}"}
        done = subprocess.run(["bash", str(project / "deploy/install.sh")], env=env, capture_output=True, text=True,
                              timeout=60, check=False)
        return done, [" ".join(line.split()) for line in log.read_text().splitlines()]

    return SimpleNamespace(install=install, project=project, units=tmp_path / ".config/systemd/user", bin=tmp_path / "bin")


GROUP = "fire-hazard.target"
ALWAYS = "fire-detector fire-notifier fire-homekit"


def test_first_install_switches_the_programs_on(pi):
    done, log = pi.install()
    assert done.returncode == 0, done.stderr
    assert log == ["uv sync", "check --devices", "loginctl enable-linger", "systemctl daemon-reload",
                   f"systemctl reenable {ALWAYS}", f"systemctl enable {GROUP}", f"systemctl stop {GROUP} {ALWAYS}",
                   "check", f"systemctl is-enabled {GROUP}", f"systemctl start {GROUP}", "check --running",
                   *(f"systemctl is-active {name}" for name in ALWAYS.split())]
    assert (pi.units / GROUP).read_text() == (PROJECT_DIR / "deploy" / GROUP).read_text()


def test_every_program_has_a_service_in_the_group(pi):
    done, log = pi.install(devices="siren water")
    names = f"{ALWAYS} fire-siren fire-water".split()
    assert f"systemctl reenable {' '.join(names)}" in log
    assert "fire-water is running" in done.stdout
    assert sorted(p.stem for p in (PROJECT_DIR / "deploy").glob("*.service")) == sorted(names)
    for name in names:
        unit = (pi.units / f"{name}.service").read_text()
        assert f'ExecStart="{pi.project}/.venv/bin/python" -m fire_hazard_cnn.{name.removeprefix("fire-")}\n' in unit
        for line in ("Restart=always", "StartLimitIntervalSec=0", f"PartOf={GROUP}", f"WantedBy={GROUP}"):
            assert line in unit.splitlines()
        assert "@" not in unit


def test_device_that_loses_its_pin_is_switched_off(pi):
    pi.install(devices="siren water")
    _, log = pi.install(devices="siren")
    assert "systemctl disable fire-water" in " ".join(" ".join(log).replace("--now", "").split())
    assert not (pi.units / "fire-water.service").exists()
    assert (pi.units / "fire-siren.service").exists()
    assert f"systemctl reenable {ALWAYS} fire-siren" in log


def test_mistake_in_the_pins_leaves_the_running_alarm_alone(pi):
    pi.install(devices="siren water")
    done, log = pi.install(devices=None)
    assert done.returncode == 1
    assert log == ["uv sync", "check --devices"]
    assert (pi.units / "fire-water.service").exists()


def test_programs_you_switched_off_stay_off(pi):
    pi.install()
    done, log = pi.install("switched-off", devices="siren")  # also when one is added
    assert done.returncode == 0
    assert not [line for line in log if " enable " in line or " start " in line]
    assert "stay off" in done.stdout


def test_a_failed_check_still_starts_the_alarm(pi):
    done, log = pi.install("fail-check")
    assert done.returncode == 1
    assert f"systemctl start {GROUP}" in log


def test_a_program_that_keeps_stopping_is_not_ok(pi):
    done, _ = pi.install("keeps-stopping")
    assert done.returncode == 1
    assert "NOT OK  fire-notifier keeps stopping" in done.stdout


def test_a_failed_download_leaves_the_running_alarm_alone(pi):
    pi.install()
    done, log = pi.install("fail-sync")
    assert done.returncode != 0
    assert log == ["uv sync"]


def test_install_refuses_the_wrong_computer(pi):
    (pi.bin / "uname").write_text("#!/bin/sh\necho Darwin arm64\n")
    done, log = pi.install()
    assert done.returncode == 1
    assert "Raspberry Pi" in done.stderr
    assert log == []


def test_pi_and_mac_check_the_same_pictures():
    script = Path(PROJECT_DIR / "deploy/to_pi.sh").read_text()
    assert all(f"{name}.jpg" in script for name in check_setup.EXPECTED)
